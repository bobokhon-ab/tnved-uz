"""Offline tests of the v1 rebuild: fake LLM + fake embeddings + in-memory Qdrant. No network."""
from __future__ import annotations

import contextlib
import json
import re
import sys
import types
import zlib
from dataclasses import dataclass

import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from research.common.paths import REFERENCE as _REF

pytestmark = pytest.mark.skipif(not (_REF / "explanations.csv").exists(),
                                reason="needs processed/reference/explanations.csv (explanation texts are not released)")

from research.common import v1_index as V
from research.common.schema import Query

DIM = 64
PREFIXES = ("8517", "8471", "6109", "3926")
CODE_LINE = re.compile(r"^(\d{10}) — ", re.M)


def fake_vec(text: str) -> list[float]:
    v = np.full(DIM, 1e-3)
    for w in re.findall(r"\w+", text.lower()):
        v[zlib.crc32(w.encode()) % DIM] += 1.0
    return list(v / np.linalg.norm(v))


# ------------------------------------------------------------------ fake research.common.llm

class FakeMissingKeyError(RuntimeError):
    pass


@dataclass
class FakeChat:
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    cached: bool = False


@dataclass
class FakeEmbed:
    vectors: list
    tokens: int
    cost_usd: float


class FakeUsage:
    def __init__(self):
        self.cost_usd = 0.0
        self.tokens_in = self.tokens_out = self.n_calls = 0

    def as_dict(self):
        return dict(cost_usd=self.cost_usd, tokens_in=self.tokens_in, tokens_out=self.tokens_out,
                    n_calls=self.n_calls)


class FakeLLM(types.ModuleType):
    """Answers by the system prompt of each v1 node."""

    def __init__(self):
        super().__init__("research.common.llm")
        self.MissingKeyError = FakeMissingKeyError
        self.calls: list[tuple[str, str]] = []   # (node, model)
        self.node4_permitted = None             # None = first 8517 code of the candidate list
        self.no_key = False
        self._scopes: list[FakeUsage] = []

    @contextlib.contextmanager
    def usage_scope(self):
        u = FakeUsage()
        self._scopes.append(u)
        try:
            yield u
        finally:
            self._scopes.remove(u)

    def _add(self, tin, tout, cost):
        for u in self._scopes:
            u.n_calls += 1
            u.tokens_in += tin
            u.tokens_out += tout
            u.cost_usd += cost

    def chat(self, messages, model="openai/gpt-4o", temperature=0, provider=None, seed=42, **kw):
        if self.no_key:
            raise FakeMissingKeyError("OPENROUTER_API_KEY is not set")
        system, user = messages[0]["content"], messages[-1]["content"]
        codes = CODE_LINE.findall(user)
        if "Ты эксперт по внешнеэкономической деятельности" in system:
            node, out = "node1", "смартфон аппараты телефонные для сотовых сетей"
        elif "Примечания ТН ВЭД" in system:
            node = "node2"
            out = json.dumps({"permitted": [c for c in codes if c.startswith("8517")],
                              "forbidden": [c for c in codes if c.startswith("8471")],
                              "explanation": "notes ok"}, ensure_ascii=False)
        elif "Пояснения ТН ВЭД" in system:
            node = "node3"
            out = json.dumps({"permitted": [c for c in codes if c.startswith("8517")], "forbidden": [],
                              "improved_query": "смартфон для сотовых сетей", "explanation": "expl ok"},
                             ensure_ascii=False)
        elif "окончательно определить" in system:
            node = "node4"
            perm = self.node4_permitted
            if perm is None:
                perm = [c for c in codes if c.startswith("8517")][:1]
            out = json.dumps({"permitted": perm, "forbidden": [], "explanation": "final ok"}, ensure_ascii=False)
        else:
            raise AssertionError("unexpected prompt: " + system[:80])
        self.calls.append((node, model))
        tin, tout = len(system + user) // 4, len(out) // 4
        self._add(tin, tout, 1e-6 * tin)
        return FakeChat(text=out, tokens_in=tin, tokens_out=tout, cost_usd=1e-6 * tin)

    def embed(self, texts, model="openai/text-embedding-3-large", **kw):
        if self.no_key:
            raise FakeMissingKeyError("OPENROUTER_API_KEY is not set")
        texts = [texts] if isinstance(texts, str) else list(texts)
        self._add(sum(len(t) for t in texts) // 4, 0, 0.0)
        return FakeEmbed(vectors=[fake_vec(t) for t in texts], tokens=1, cost_usd=0.0)

    def nodes(self):
        return [n for n, _ in self.calls]


@pytest.fixture()
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setitem(sys.modules, "research.common.llm", fake)
    return fake


# ------------------------------------------------------------------ tiny in-memory Qdrant

@pytest.fixture(scope="module")
def tiny_rows():
    return [r for r in V.load_code_rows() if r["code"].startswith(PREFIXES)]


@pytest.fixture(scope="module")
def client(tiny_rows):
    c = QdrantClient(location=":memory:")
    c.create_collection("t_codes", vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
    recs = V.product_records(tiny_rows)
    c.upsert("t_codes", points=[PointStruct(id=r["id"], vector=fake_vec(r["text"]), payload=r["payload"])
                                for r in recs])
    c.create_collection("t_corr", vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))
    corr = [("смартфон аппараты телефонные для сотовых сетей", "8517130000"), ("пресс форма", "8480710000")]
    c.upsert("t_corr", points=[PointStruct(id=i, vector=fake_vec(t), payload={"ТН ВЭД": code, "Наименование продукции": t})
                               for i, (t, code) in enumerate(corr)])
    return c


def make(client, **cfg):
    from research.systems.v1 import V1System

    return V1System(client=client, products_collection="t_codes", correction_collection="t_corr", **cfg)


class GoldTrap:
    pair_id, text, split, chapter = "p1", "айфон 15 смартфон", "dev", None

    @property
    def gold(self):
        raise AssertionError("predict read q.gold")


QUERY = GoldTrap()


# ------------------------------------------------------------------ tests

def test_text_and_payload_like_v1():
    row = {"code": "0101210000", "full_name": "Лошади, ослы, мулы и лошаки живые : лошади : чистопородные племенные животные",
           "unit": "шт"}
    rec = V.product_records([row])[0]
    assert rec["payload"]["Наименование продукции"] == ("Лошади, ослы, мулы и лошаки живые: лошади: "
                                                        "чистопородные племенные животные")
    assert rec["text"] == "лошади, ослы, мулы и лошаки живые > лошади > чистопородные племенные животные"
    assert rec["payload"]["prefixes"] == ["01", "0101", "010121", "010121000", "0101210000"]
    assert len(V.correction_records()) == 300


def test_reference_mapping_cuts_code_tables():
    from research.systems.v1 import _v1_reference_frames

    notes, expl = _v1_reference_frames()
    assert not notes["Текст примечания"].str.contains("Наименование позиции").any()
    assert set(notes["Группа"].dropna()) >= {"01", "84", "85"} and "81" not in set(notes["Группа"].dropna())
    assert (expl["Номер"] == "Группа 85").sum() == 1 and (expl["Номер"] == "8517").sum() == 1


def test_end_to_end(fake_llm, client):
    sysm = make(client)
    p = sysm.predict(QUERY)
    assert p.error is None, p.error
    assert p.ranked_codes and all(c.startswith("8517") for c in p.ranked_codes)
    assert set(p.ranked_codes) <= set(p.extras["final_permitted"])
    assert p.selected_codes is None
    nodes = fake_llm.nodes()
    assert nodes[0] == "node1" and nodes[-1] == "node4"
    assert {"node2", "node3"} <= set(nodes)
    assert set(p.extras["node_latency_s"]) == {"node1", "node2", "node3", "node4", "node5"}
    assert p.extras["expanded_query"].startswith("смартфон")
    assert p.extras["node5_query"] == "смартфон для сотовых сетей"   # Node 3 refined query
    assert len(p.extras["candidates"]) == 30
    assert p.extras["fallback_unfiltered"] is False
    assert p.n_llm_calls == len(nodes) + 2       # + 2 embedding calls (Node 1, Node 5)
    assert p.tokens_in > 0 and p.cost_usd > 0
    assert all(m == "openai/gpt-4o" for _, m in fake_llm.calls)
    cfg = sysm.config()
    assert cfg["paid"] is True and cfg["k_node1"] == 30 and cfg["k_node5"] == 50
    assert cfg["char_threshold"] == 80_000 and cfg["k_self_learn"] == 5
    assert cfg["params_not_sent"] == {"node1": [], "node2": [], "node3": [], "node4": []}
    assert "python_hash_seed" in cfg


def test_empty_permitted_returns_unfiltered_top50(fake_llm, client, tiny_rows):
    fake_llm.node4_permitted = []
    p = make(client).predict(QUERY)
    assert p.error is None
    assert p.extras["fallback_unfiltered"] is True
    assert len(p.ranked_codes) == min(50, len(tiny_rows))   # v1 behaviour kept


def test_skip_flags(fake_llm, client):
    p = make(client, skip_node2=True).predict(QUERY)
    assert "node2" not in fake_llm.nodes() and p.ranked_codes and p.extras["notes_permitted"] == []

    fake_llm.calls.clear()
    p = make(client, skip_node3=True).predict(QUERY)
    assert "node3" not in fake_llm.nodes()
    assert p.extras["node5_query"] == QUERY.text            # A2: original query in Node 5

    fake_llm.calls.clear()
    p = make(client, skip_node4=True).predict(QUERY)
    assert "node4" not in fake_llm.nodes()
    # Table 3: union of permitted minus union of forbidden
    want = (set(p.extras["notes_permitted"]) | set(p.extras["explanations_permitted"])) - (
        set(p.extras["notes_forbidden"]) | set(p.extras["explanations_forbidden"]))
    assert set(p.extras["final_permitted"]) == want and set(p.ranked_codes) == want

    fake_llm.calls.clear()
    p = make(client, no_query_norm="true").predict(QUERY)
    assert "node1" not in fake_llm.nodes() and p.extras["expanded_query"] == QUERY.text


def test_fixed_k_and_node_models(fake_llm, client):
    p = make(client, fixed_k="5", node_models='{"node2": "x/model-a"}').predict(QUERY)
    assert len(p.selected_codes) == 5 and p.selected_codes[0] == p.extras["dynamic_codes"][0]
    assert ("node2", "x/model-a") in fake_llm.calls and ("node4", "openai/gpt-4o") in fake_llm.calls


def test_correction_index(fake_llm, client):
    p = make(client, correction_index="correction_split").predict(QUERY)
    assert p.error is None
    assert p.extras["self_learn_codes"] and p.extras["self_learn_codes"][0]["code"] == "8517130000"
    assert "8517130000" in p.ranked_codes
    p0 = make(client).predict(QUERY)
    assert p0.extras["self_learn_codes"] == []


def test_missing_key_is_an_error_not_a_silent_fallback(fake_llm, client):
    fake_llm.no_key = True
    p = make(client).predict(Query(pair_id="p2", text="чай"))
    assert p.ranked_codes == [] and p.error and "MissingKeyError" in p.error


def test_one_system_is_safe_in_several_threads(fake_llm, client):
    """The runner shares one system (one local Qdrant client) across --workers threads."""
    from concurrent.futures import ThreadPoolExecutor

    sysm = make(client)
    texts = ["айфон 15 смартфон", "ноутбук компьютер", "футболка хлопок", "пластмассовая крышка"] * 3
    queries = [Query(pair_id=f"t{i}", text=t) for i, t in enumerate(texts)]
    seq = {q.pair_id: sysm.predict(q) for q in queries}
    with ThreadPoolExecutor(max_workers=4) as pool:
        par = {p.pair_id: p for p in pool.map(sysm.predict, queries)}
    for pid, p in par.items():
        assert p.error is None, p.error
        assert p.ranked_codes == seq[pid].ranked_codes
        assert p.extras["candidates"] == seq[pid].extras["candidates"]
        assert p.extras["n_chat_calls"] == seq[pid].extras["n_chat_calls"]


def test_index_meta_file_does_not_collide_with_qdrant_meta():
    # macOS file names ignore case: "META.json" was the same file as Qdrant's own "meta.json".
    assert V.META_FILE.lower() != V.QDRANT_META_FILE.lower()
