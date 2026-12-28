"""Shared records for every system, the runner and the analysis code.

Do not change field names without updating research/CONTRACT.md.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from research.common.paths import SPLITS

CODE_RE = re.compile(r"^\d{10}$")


@dataclass
class Query:
    pair_id: str
    text: str
    gold: str | None = None   # 10-digit code; systems must NOT read it
    split: str | None = None
    chapter: str | None = None


@dataclass
class Prediction:
    pair_id: str
    system: str
    ranked_codes: list[str]            # 10-digit codes, best first, no duplicates
    selected_codes: list[str] | None = None  # set shown to the user (dynamic-k); None = same as ranked_codes
    latency_s: float = 0.0
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    n_llm_calls: int = 0
    n_search_calls: int = 0
    error: str | None = None           # set when the system failed; ranked_codes may be []
    extras: dict = field(default_factory=dict)  # free: reasons, node timings, URLs, raw output

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(line: str) -> "Prediction":
        return Prediction(**json.loads(line))

    @property
    def returned(self) -> list[str]:
        return self.ranked_codes if self.selected_codes is None else self.selected_codes


def clean_codes(codes) -> list[str]:
    """Keep valid 10-digit codes in order, drop duplicates."""
    out, seen = [], set()
    for c in codes or []:
        c = re.sub(r"\D", "", str(c))
        if CODE_RE.match(c) and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def load_split(name: str) -> list[Query]:
    path = SPLITS / f"{name}.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return [
            Query(pair_id=r["pair_id"], text=r["text"], gold=r["code"], split=name, chapter=r["chapter"])
            for r in csv.DictReader(f)
        ]


def read_predictions(path: Path) -> list[Prediction]:
    with Path(path).open(encoding="utf-8") as f:
        return [Prediction.from_json(l) for l in f if l.strip()]
