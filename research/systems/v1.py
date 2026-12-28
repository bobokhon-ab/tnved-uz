"""v1 rebuild: the production 5-node LangGraph pipeline, run for evaluation.

The node functions are the production code in llm/nodes/node1..node5 (imported, not copied).
The production module llm/nodes/helpers.py cannot be imported here: at import time it needs
the bot .env, a Telegram token, a Qdrant server and the v1 xlsx files. So this module puts a
shim module under the name "llm.nodes.helpers" into sys.modules before the node modules load:
- the pure helpers (safe_str, cache builders, get_notes, get_explanations,
  split_header_and_positions) and the constants (n_node1=30, n_node5=50, n_node1_self_learn=5,
  CHAR_THRESHOLD=80_000, retry_wait_time=0.1) are taken from helpers.py source with `ast` and run unchanged;
- the prompts are the files in llm/prompts/ (unchanged);
- `llm`, `embeddings`, `qdrant` are adapters to research.common.llm (OpenRouter) and the
  local Qdrant index from scripts/build_index_v1.py;
- the notes / explanations caches are built by the v1 builders from processed/reference/
  (2022 package), mapped to the v1 xlsx layout (see _v1_reference_frames and V1_REBUILD.md).

Every deviation from production v1 is listed in research/systems/V1_REBUILD.md.
"""
from __future__ import annotations

import ast
import asyncio
import contextvars
import csv
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import threading
import time
import types
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

from research.common import v1_index as V
from research.common.paths import INDEXES, REFERENCE, ROOT
from research.common.schema import Prediction, Query, clean_codes
from research.systems import register

csv.field_size_limit(10**8)

LLM_DIR = ROOT / "llm"
HELPERS_PY = LLM_DIR / "nodes" / "helpers.py"
NODE_MODULES = {
    "node1": "llm.nodes.node1_expand_and_search",
    "node2": "llm.nodes.node2_analyze_notes_with_llm",
    "node3": "llm.nodes.node3_analyze_explanations_with_llm",
    "node4": "llm.nodes.node4_final_filter",
    "node5": "llm.nodes.node5_final_qdrant_search",
}
NODE_FUNCS = {
    "node1": "expand_and_search",
    "node2": "analyze_notes_with_llm",
    "node3": "analyze_explanations_with_llm",
    "node4": "final_filter",
    "node5": "final_qdrant_search",
}
# helpers.py variable -> prompt file (configs.py: *_PROMPT_PATH)
PROMPT_FILES = {
    "NODE1_QUERY_EXPANDER_IN_EXCEL_PROMPT": "node1_query_expander_in_excel.tmpl",
    "NODE1_QUERY_EXPANDER_PROMPT": "node1_query_expander.tmpl",
    "NODE2_TNVED_NOTES_ANALYZER_PROMPT": "node2_tnved_notes_analyzer.tmpl",
    "NODE3_TNVED_EXPLANATIONS_ANALYZER_WITH_QUERY_PROMPT": "node3_tnved_explanations_analyzer_with_query.tmpl",
    "NODE3_TNVED_EXPLANATIONS_ANALYZER_WITHOUT_QUERY_PROMPT": "node3_tnved_explanations_analyzer_without_query.tmpl",
    "NODE4_FINAL_FILTER_PROMPT": "node4_final_filter.tmpl",
    "NODE5_ANSWER_WRAPPER_PROMPT": "node5_answer_wrapper.tmpl",
    "NODE5_ANSWER_WRAPPER_WITH_SELF_LEARNED_CODES_PROMPT": "node5_answer_wrapper_with_self_learned_codes.tmpl",
}
HELPER_FUNCS = ("safe_str", "_build_notes_cache", "_build_explanations_cache", "get_notes",
                "get_explanations", "split_header_and_positions")
HELPER_CONSTS = ("n_node1", "n_node5", "n_node1_self_learn", "retry_wait_time", "CHAR_THRESHOLD")
IDENTITY = "__identity__"   # node model that returns the user text unchanged (A5: no query normalization)
PARSE_FALLBACK_MARKERS = ("⚠️ Ошибка парсинга.", "⚠️ Парсинг не удался.")  # v1 defaults after 5 failed parses
# The notes in processed/reference/notes.csv run on into the code table of the chapter.
# The table starts with the header "Доп.\nКод ..." (or "Код Доп." in chapter 55). Cut there.
NOTES_TABLE_RE = re.compile(r"(?m)^(?:Доп\.\s*\n\s*Код|Код\s+Доп\.)")


# =============================================================== run context

@dataclass
class _Run:
    model: str
    node_models: dict
    temperature: float | None
    provider: object
    embed_model: str
    store: "_Store"
    products: str
    correction: str | None
    calls: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    expanded: str | None = None
    node5_search_query: str | None = None
    backfill: list | None = None
    llm_errors: list = field(default_factory=list)
    n_embed: int = 0


_CTX: contextvars.ContextVar[_Run] = contextvars.ContextVar("v1_run")


class _Abort(BaseException):
    """Missing API key: must not be swallowed by v1's `except Exception` retry loops."""


def _llm_mod():
    return importlib.import_module("research.common.llm")


class _NodeLLM:
    """Stands in for langchain ChatOpenAI: `await llm.ainvoke([SystemMessage, HumanMessage])`."""

    def __init__(self, node: str):
        self.node = node

    async def ainvoke(self, messages):
        run = _CTX.get()
        model = run.node_models.get(self.node) or run.model
        t0 = time.perf_counter()
        if model == IDENTITY:
            text = next((m.content for m in reversed(messages) if m.type == "human"), "")
            meta = {"token_usage": {}, "cost_usd": 0.0}
        else:
            msgs = [{"role": "system" if m.type == "system" else "user", "content": m.content} for m in messages]
            mod = _llm_mod()
            try:
                res = mod.chat(msgs, model=model, temperature=run.temperature, provider=run.provider, seed=42)
            except Exception as e:  # noqa: BLE001
                missing = getattr(mod, "MissingKeyError", None)
                if missing is not None and isinstance(e, missing):
                    raise _Abort(str(e)) from e
                run.llm_errors.append(f"{self.node}: {type(e).__name__}: {str(e)[:300]}")
                raise
            text = res.text or ""
            meta = {"token_usage": {"prompt_tokens": res.tokens_in, "completion_tokens": res.tokens_out},
                    "cost_usd": res.cost_usd or 0.0}
            run.calls.append({"node": self.node, "model": model, "tokens_in": res.tokens_in,
                              "tokens_out": res.tokens_out, "cost_usd": res.cost_usd,
                              "latency_s": round(time.perf_counter() - t0, 3),
                              "cached": getattr(res, "cached", False)})
        if self.node == "node1":
            run.expanded = text
        return types.SimpleNamespace(content=text, response_metadata=meta)


async def _calculate_llm_cost(response_metadata: dict) -> float:
    """Replaces helpers.calculate_llm_cost (gpt-4o-mini price constants): cost from OpenRouter usage."""
    return float(response_metadata.get("cost_usd") or 0.0)


class _Embeddings:
    """Stands in for langchain OpenAIEmbeddings.embed_query (text-embedding-3-large, 3072 dims)."""

    def embed_query(self, text: str) -> list[float]:
        run = _CTX.get()
        mod = _llm_mod()
        try:
            res = mod.embed([text], model=run.embed_model)
        except Exception as e:  # noqa: BLE001
            missing = getattr(mod, "MissingKeyError", None)
            if missing is not None and isinstance(e, missing):
                raise _Abort(str(e)) from e
            raise
        run.n_embed += 1
        return [float(x) for x in res.vectors[0]]


class _Store:
    """One local Qdrant client, guarded by a lock (the embedded client is not thread-safe)."""

    def __init__(self, client):
        self.client = client
        self.lock = threading.Lock()

    def query(self, collection, vector, limit, query_filter=None):
        with self.lock:
            return self.client.query_points(collection_name=collection, query=vector, limit=limit,
                                            with_payload=True, query_filter=query_filter)

    def has(self, collection) -> bool:
        with self.lock:
            return self.client.collection_exists(collection)

    def count(self, collection) -> int:
        with self.lock:
            return self.client.count(collection).count


class _Qdrant:
    """Stands in for AsyncQdrantClient.query_points, routed to the collections of this run."""

    async def query_points(self, collection_name, query, limit=10, with_payload=True, query_filter=None, **kw):
        from qdrant_client.models import Filter

        run = _CTX.get()
        if collection_name == V.CORRECTION_COLLECTION:
            if not run.correction:   # correction_index="none": behaves like v1's empty collection
                return types.SimpleNamespace(points=[])
            return run.store.query(run.correction, query, limit)
        res = run.store.query(run.products, query, limit, query_filter)
        if query_filter is not None:  # Node 5 filtered re-retrieval
            # Free extra search with the same vector: forbidden codes removed, no permitted filter.
            # Used for fixed-k output (A6) when the dynamic-k set is short.
            bf = run.store.query(run.products, query, limit, Filter(must_not=list(query_filter.must_not or [])))
            run.backfill = [p.payload.get("ТН ВЭД") for p in bf.points]
        return res


_NODE_LLMS = {n: _NodeLLM(n) for n in NODE_MODULES}


async def _send_msg_stub(*a, **k):
    return None


class _NullTokenizer:
    """helpers.tokenizer is only used for a debug token count that v1 never prints."""

    def encode(self, text):
        return []


# =============================================================== reference (2022) in v1 layout

def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def clean_notes_text(text: str) -> str:
    m = NOTES_TABLE_RE.search(text or "")
    return (text[:m.start()] if m else (text or "")).strip()


def _v1_reference_frames(ref_dir: Path = REFERENCE):
    """Build DataFrames in the layout of v1's tnved_notes.xlsx / tnved_explanations.xlsx.

    notes (columns of data/Примечания к ТНВЭД.xlsx = v1 tnved_notes.xlsx):
      Раздел, Раздел Название, Группа, Группа Название, Тип примечания, Текст примечания
    explanations (the columns v1's builder reads): Номер, Раздел, name, Пояснения
      section row: Номер = "I"; chapter row: Номер = "Группа 01"; heading row: Номер = "0101".
    Empty texts become None (v1 read empty Excel cells as NaN, shown as "---").
    """
    import pandas as pd

    chapter_section = {}
    for r in _read_csv(ref_dir / "codes.csv"):
        chapter_section.setdefault(r["chapter"], r["section"])
    notes = _read_csv(ref_dir / "notes.csv")
    sec_title = {r["key"]: r["title"] for r in notes if r["level"] == "section"}

    n_rows = []
    for r in notes:
        text = clean_notes_text(r["text"])
        if not text:
            continue  # v1's file has no row when there is no note (e.g. chapters 50, 77, 81)
        if r["level"] == "section":
            n_rows.append({"Раздел": r["key"], "Раздел Название": r["title"], "Группа": None,
                           "Группа Название": None, "Тип примечания": "Примечания", "Текст примечания": text})
        else:
            sec = chapter_section.get(r["key"])
            n_rows.append({"Раздел": sec, "Раздел Название": sec_title.get(sec), "Группа": r["key"],
                           "Группа Название": r["title"], "Тип примечания": "Примечания",
                           "Текст примечания": text})
    notes_df = pd.DataFrame(n_rows, columns=["Раздел", "Раздел Название", "Группа", "Группа Название",
                                             "Тип примечания", "Текст примечания"])

    e_rows = []
    for r in _read_csv(ref_dir / "explanations.csv"):
        lvl, key = r["level"], r["key"]
        if lvl == "section":
            num, sec = key, key
        elif lvl == "chapter":
            num, sec = f"Группа {key}", chapter_section.get(key)
        else:
            num, sec = key, chapter_section.get(key[:2])
        e_rows.append({"Номер": num, "Раздел": sec, "name": r["name"] or None, "Пояснения": r["text"] or None})
    expl_df = pd.DataFrame(e_rows, columns=["Номер", "Раздел", "name", "Пояснения"])
    return notes_df, expl_df


# =============================================================== shim for llm.nodes.helpers

_RUNTIME: dict = {}
_RUNTIME_LOCK = threading.Lock()


def _extract_helpers_source() -> ast.Module:
    tree = ast.parse(HELPERS_PY.read_text(encoding="utf-8"), filename=str(HELPERS_PY))
    body, found = [], set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in HELPER_FUNCS:
            body.append(node)
            found.add(node.name)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name) and node.targets[0].id in HELPER_CONSTS):
            body.append(node)
            found.add(node.targets[0].id)
    missing = set(HELPER_FUNCS) | set(HELPER_CONSTS)
    missing -= found
    if missing:
        raise RuntimeError(f"v1 helpers.py changed: not found {sorted(missing)}")
    return ast.Module(body=body, type_ignores=[])


def _load_runtime() -> dict:
    """Install the helpers shim and import the 5 production node modules (once per process)."""
    with _RUNTIME_LOCK:
        if _RUNTIME:
            return _RUNTIME
        import pandas as pd
        from langchain_core.messages import HumanMessage, SystemMessage
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        from llm.graph.schemas import TNVEDState

        old = sys.modules.get("llm.nodes.helpers")
        if old is not None and not getattr(old, "__v1_rebuild_shim__", False):
            raise RuntimeError("the production llm.nodes.helpers is already imported in this process")

        mod = types.ModuleType("llm.nodes.helpers")
        mod.__file__ = str(HELPERS_PY)
        mod.__v1_rebuild_shim__ = True
        ns = mod.__dict__
        ns.update(pd=pd, Dict=Dict, Tuple=Tuple, asyncio=asyncio, json=json, re=re, Counter=Counter,
                  defaultdict=defaultdict, HumanMessage=HumanMessage, SystemMessage=SystemMessage,
                  FieldCondition=FieldCondition, Filter=Filter, MatchValue=MatchValue, TNVEDState=TNVEDState)
        exec(compile(_extract_helpers_source(), str(HELPERS_PY), "exec"), ns)  # noqa: S102 - v1 source
        for var, fname in PROMPT_FILES.items():
            with open(LLM_DIR / "prompts" / fname, "r", encoding="utf-8") as f:  # = configs.prompt_reader
                ns[var] = f.read()
        ns.update(TNVED_PRODUCTS_COLLECTION=V.PRODUCTS_COLLECTION,
                  TNVED_SELF_LEARN_PRODUCTS_COLLECTION=V.CORRECTION_COLLECTION,
                  calculate_llm_cost=_calculate_llm_cost, send_msg=_send_msg_stub, tokenizer=_NullTokenizer(),
                  llm=_NodeLLM("unknown"), embeddings=_Embeddings(), qdrant=_Qdrant())
        notes_df, expl_df = _v1_reference_frames()
        ns["tnved_notes_df"], ns["tnved_explanations_df"] = notes_df, expl_df
        ns["NOTES_BY_GROUP"] = ns["_build_notes_cache"](notes_df)
        ns["GROUP_EXPL"], ns["POS_EXPL"] = ns["_build_explanations_cache"](expl_df)
        sys.modules["llm.nodes.helpers"] = mod

        funcs = {}
        for node, modname in NODE_MODULES.items():
            m = importlib.import_module(modname)
            m.llm = _NODE_LLMS[node]          # per-node adapter (node_models)
            funcs[node] = getattr(m, NODE_FUNCS[node])
        _RUNTIME.update(helpers=mod, funcs=funcs, TNVEDState=TNVEDState)
        return _RUNTIME


def _sha(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# =============================================================== config parsing

def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(v)


def _as_opt_int(v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null")):
        return None
    return int(v)


def _as_opt_json(v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null")):
        return None
    if isinstance(v, str) and v.strip()[:1] in "{[":
        return json.loads(v)
    return v


def _parse_node_models(v) -> dict:
    v = _as_opt_json(v)
    if not v:
        return {}
    if isinstance(v, str):  # "node2=x/y,node3=z"
        v = dict(p.split("=", 1) for p in v.split(",") if p.strip())
    out = {str(k).strip(): str(m).strip() for k, m in dict(v).items()}
    bad = set(out) - set(NODE_MODULES)
    if bad:
        raise ValueError(f"node_models keys must be among {sorted(NODE_MODULES)}, got {sorted(bad)}")
    return out


# =============================================================== the system

async def _skip_notes(state):        # A1
    return {"notes_permitted_codes": [], "notes_forbidden_codes": [], "notes_explanation_text": ""}


async def _skip_explanations(state):  # A2 (no improved_query: Node 5 then uses the original query)
    return {"explanations_permitted_codes": [], "explanations_forbidden_codes": [], "explanations_text": ""}


async def _table3(state):            # A3: v1 paper Table 3 in code instead of the Node 4 LLM call
    np_ = set(state.get("notes_permitted_codes") or [])
    nf = set(state.get("notes_forbidden_codes") or [])
    ep = set(state.get("explanations_permitted_codes") or [])
    ef = set(state.get("explanations_forbidden_codes") or [])
    forbidden = nf | ef
    permitted = (np_ | ep) - forbidden
    text = "\n\n".join(t for t in (state.get("notes_explanation_text"), state.get("explanations_text")) if t)
    return {"final_permitted_codes": sorted(permitted), "final_forbidden_codes": sorted(forbidden),
            "final_explanation_text": text}


def _timed(name, fn):
    async def wrapped(state):
        run = _CTX.get()
        t0 = time.perf_counter()
        try:
            return await fn(state)
        finally:
            run.timings[name] = round(run.timings.get(name, 0.0) + time.perf_counter() - t0, 3)
    wrapped.__name__ = f"timed_{name}"
    return wrapped


@register("v1")
class V1System:
    name = "v1"
    paid = True   # the runner checks this before building the system

    def __init__(self, model="openai/gpt-4o", temperature=0, mode="excel", correction_index="none",
                 skip_node2=False, skip_node3=False, skip_node4=False, no_query_norm=False, fixed_k=None,
                 node_models=None, provider=None, embed_model=V.EMBED_MODEL, index_path=None,
                 client=None, products_collection=V.PRODUCTS_COLLECTION,
                 correction_collection=V.CORRECTION_COLLECTION):
        self.model = str(model)
        self.temperature = None if _as_opt_json(temperature) is None else float(temperature)
        self.mode = str(mode)
        if self.mode not in ("excel", "chat"):
            raise ValueError("mode must be 'excel' (batch path, used for the client run and B6) or 'chat'")
        self.correction_index = str(correction_index)
        if self.correction_index not in ("none", "correction_split"):
            raise ValueError("correction_index must be 'none' or 'correction_split'")
        self.skip_node2, self.skip_node3, self.skip_node4 = map(_as_bool, (skip_node2, skip_node3, skip_node4))
        self.no_query_norm = _as_bool(no_query_norm)
        self.fixed_k = _as_opt_int(fixed_k)
        if self.fixed_k is not None and self.fixed_k < 1:
            raise ValueError("fixed_k must be >= 1 or None")
        self.node_models = _parse_node_models(node_models)
        if self.no_query_norm:
            self.node_models["node1"] = IDENTITY
        self.provider = _as_opt_json(provider)
        self.embed_model = str(embed_model)
        self.index_path = Path(index_path) if index_path else V.INDEX_PATH
        self.products = str(products_collection)
        self.correction = str(correction_collection) if self.correction_index == "correction_split" else None

        self.index_meta = {}
        if client is None:
            self._check_index()
            client = V.open_client(self.index_path)
        self.store = _Store(client)
        if not self.store.has(self.products):
            raise FileNotFoundError(f"collection {self.products!r} missing: run scripts/build_index_v1.py")
        if self.correction and not self.store.has(self.correction):
            raise FileNotFoundError(f"collection {self.correction!r} missing: build_index_v1.py --correction")

        if os.environ.get("PYTHONHASHSEED") in (None, "random"):
            # helpers.get_explanations iterates a set of chapter strings: the order of the Node 3 calls
            # (and so the LLM inputs and outputs) changes with the hash seed of the process.
            logging.getLogger(__name__).warning(
                "PYTHONHASHSEED is not set: v1 results are not reproducible across processes "
                "(set order in helpers.get_explanations). Run with PYTHONHASHSEED=0.")
        rt = _load_runtime()
        self.helpers = rt["helpers"]
        self.graph = self._build_graph(rt)

    # -- setup
    def _check_index(self):
        meta_path = self.index_path / V.META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"no v1 index at {self.index_path}: run "
                                    "`uv run python scripts/build_index_v1.py --yes-spend` first")
        self.index_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.index_meta.get("embed_model") != self.embed_model:
            raise ValueError(f"index built with {self.index_meta.get('embed_model')}, query model {self.embed_model}")
        if self.correction:
            info = self.index_meta.get("collections", {}).get(self.correction, {})
            want = V.texts_hash(V.correction_records())
            if info.get("texts_hash") != want:
                raise ValueError("correction collection does not match processed/splits/correction.csv: rebuild it")

    def _build_graph(self, rt):
        from langgraph.graph import END, StateGraph

        f = rt["funcs"]
        v1_node5 = f["node5"]

        async def node5(state):
            # Always take the codes from the batch ("excel") branch of Node 5: the same codes the
            # chat answer lists, without the answer-formatting LLM call.
            st = dict(state)
            st["is_excel"] = True
            return await v1_node5(st)

        n1 = _timed("node1", f["node1"])
        n2 = _timed("node2", _skip_notes if self.skip_node2 else f["node2"])
        n3 = _timed("node3", _skip_explanations if self.skip_node3 else f["node3"])
        n4 = _timed("node4", _table3 if self.skip_node4 else f["node4"])
        n5 = _timed("node5", node5)
        # Same topology as llm/graph/graph_builder.py
        return (
            StateGraph(rt["TNVEDState"])
            .add_node("expand_and_search", n1)
            .add_node("analyze_notes", n2)
            .add_node("analyze_explanations", n3)
            .add_node("final_filter", n4)
            .add_node("final_search", n5)
            .set_entry_point("expand_and_search")
            .add_conditional_edges(
                "expand_and_search",
                lambda state: END if state.get("invalid_query") else "analyze_notes",
                {END: END, "analyze_notes": "analyze_notes"},
            )
            .add_edge("analyze_notes", "analyze_explanations")
            .add_edge("analyze_explanations", "final_filter")
            .add_edge("final_filter", "final_search")
            .add_edge("final_search", END)
            .compile()
        )

    def config(self) -> dict:
        h = self.helpers
        node_models = {n: self.node_models.get(n, self.model) for n in NODE_MODULES}
        node_models["node5"] = None  # no LLM call in Node 5 (the answer-formatting call is not run)
        return {
            "system": self.name, "paid": True,
            "model": self.model, "node_models": node_models, "temperature": self.temperature, "seed": 42,
            "params_not_sent": self._params_not_sent(node_models),
            "provider": self.provider, "embed_model": self.embed_model, "mode": self.mode,
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "correction_index": self.correction_index,
            "skip_node2": self.skip_node2, "skip_node3": self.skip_node3, "skip_node4": self.skip_node4,
            "no_query_norm": self.no_query_norm, "fixed_k": self.fixed_k,
            "k_node1": h.n_node1, "k_node5": h.n_node5, "k_self_learn": h.n_node1_self_learn,
            "self_learn_min_score": 0.65, "char_threshold": h.CHAR_THRESHOLD, "max_retries": 5,
            "retry_wait_s": h.retry_wait_time,
            "index_path": str(self.index_path), "products_collection": self.products,
            "correction_collection": self.correction, "index_meta": self.index_meta,
            "prompts_sha": _sha((LLM_DIR / "prompts").glob("*.tmpl")),
            "v1_code_sha": _sha(list((LLM_DIR / "nodes").glob("*.py")) + [LLM_DIR / "graph" / "graph_builder.py"]),
            "rebuild_sha": _sha([Path(__file__), Path(V.__file__)]),
            "reference_sha": _sha([REFERENCE / "notes.csv", REFERENCE / "explanations.csv"]),
        }

    def _params_not_sent(self, node_models: dict) -> dict:
        """Per node: set params the LLM client drops for that node's model (e.g. on Claude 5.x)."""
        known = getattr(_llm_mod(), "unsupported_params", lambda m: ())
        given = {"temperature": self.temperature, "seed": 42}
        return {n: sorted(k for k in known(m) if given.get(k) is not None)
                for n, m in node_models.items() if m and m != IDENTITY}

    def _init_state(self, text: str) -> dict:
        # graph_runner.run_graph: original_query, response, user_id, is_excel (+ username/full_name, not in schema)
        return {"original_query": text, "response": None, "user_id": 0,
                "is_excel": self.mode == "excel", "total_cost_per_query": 0.0}

    # -- predict
    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        pred = Prediction(pair_id=q.pair_id, system=self.name, ranked_codes=[])
        run = _Run(model=self.model, node_models=self.node_models, temperature=self.temperature,
                   provider=self.provider, embed_model=self.embed_model, store=self.store,
                   products=self.products, correction=self.correction)
        token = _CTX.set(run)
        result, error = None, None
        try:
            mod = _llm_mod()
            with mod.usage_scope() as u:
                try:
                    result = asyncio.run(self.graph.ainvoke(self._init_state(q.text)))
                except _Abort as e:
                    error = f"MissingKeyError: {e}"
                except Exception as e:  # noqa: BLE001
                    error = f"{type(e).__name__}: {str(e)[:500]}"
            pred.cost_usd = float(u.cost_usd)
            pred.tokens_in, pred.tokens_out, pred.n_llm_calls = int(u.tokens_in), int(u.tokens_out), int(u.n_calls)
            pred.extras["usage"] = u.as_dict() if hasattr(u, "as_dict") else {}
        except Exception as e:  # noqa: BLE001 - e.g. research.common.llm missing
            error = error or f"{type(e).__name__}: {str(e)[:500]}"
        finally:
            _CTX.reset(token)

        try:
            if result is not None:
                self._fill(pred, result, run)
                if error is None and str(result.get("response") or "").startswith("❌ Ошибка при поиске в Qdrant"):
                    error = "node5 qdrant error: " + str(result["response"])[:500]
        except Exception as e:  # noqa: BLE001
            error = error or f"fill: {type(e).__name__}: {e}"
        pred.error = error
        pred.extras.update(node_latency_s=run.timings, llm_calls=run.calls, n_chat_calls=len(run.calls),
                           n_embed_calls=run.n_embed, llm_errors=run.llm_errors)
        pred.latency_s = time.perf_counter() - t0
        return pred

    def _fill(self, pred: Prediction, r: dict, run: _Run) -> None:
        dyn = clean_codes(r.get("codes_for_excel") or [])
        final_permitted = list(r.get("final_permitted_codes") or [])
        fallback = "node5" in run.timings and not set(final_permitted)  # v1 Node 5: no `must` filter
        ex = pred.extras
        ex.update(
            mode=self.mode,
            invalid_query=bool(r.get("invalid_query")),
            expanded_query=run.expanded,
            candidates=[d["code"] for d in r.get("codes_data") or []],
            candidate_scores=[d["score"] for d in r.get("codes_data") or []],
            self_learn_codes=[{"code": d.get("code"), "score": d.get("score")} for d in r.get("self_learn_codes") or []],
            notes_permitted=list(r.get("notes_permitted_codes") or []),
            notes_forbidden=list(r.get("notes_forbidden_codes") or []),
            explanations_permitted=list(r.get("explanations_permitted_codes") or []),
            explanations_forbidden=list(r.get("explanations_forbidden_codes") or []),
            final_permitted=final_permitted,
            final_forbidden=list(r.get("final_forbidden_codes") or []),
            improved_query_node3=r.get("improved_query") if not self.skip_node3 else None,
            node5_query=r.get("improved_query") or r.get("original_query"),
            fallback_unfiltered=fallback,
            permitted_invalid=[c for c in final_permitted if not re.fullmatch(r"\d{10}", str(c))],
            permitted_matched_nothing=bool(final_permitted) and not (set(dyn) - {d.get("code") for d in r.get("self_learn_codes") or []}),
            dynamic_codes=dyn,
            backfill_codes=[c for c in clean_codes(run.backfill or []) if c not in set(dyn)],
            parse_fallbacks={
                "node2": sum((r.get("notes_explanation_text") or "").count(m) for m in PARSE_FALLBACK_MARKERS),
                "node3": sum((r.get("explanations_text") or "").count(m) for m in PARSE_FALLBACK_MARKERS),
                "node4": sum((r.get("final_explanation_text") or "").count(m) for m in PARSE_FALLBACK_MARKERS),
            },
            notes_text=r.get("notes_explanation_text"),
            explanations_text=r.get("explanations_text"),
            final_explanation=r.get("final_explanation_text"),
        )
        if self.fixed_k is None:
            pred.ranked_codes = dyn
            pred.selected_codes = None
        else:  # A6: the dynamic set in v1 order, cut or padded with the backfill to exactly k
            padded = dyn + ex["backfill_codes"]
            pred.ranked_codes = padded
            pred.selected_codes = padded[: self.fixed_k]
