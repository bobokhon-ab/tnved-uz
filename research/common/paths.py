"""Fixed paths. All research code takes paths from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"                      # raw client data: read-only
PROCESSED = ROOT / "processed"            # derived data (not committed)
SPLITS = PROCESSED / "splits"             # dev.csv, correction.csv, test.csv
REFERENCE = PROCESSED / "reference"       # codes.csv, notes.csv, explanations.csv (2022)
SITE_CODES = PROCESSED / "nomenclature" / "site_current" / "codes.csv"
V1_OUTPUTS = PROCESSED / "v1_outputs"     # b6_predictions.csv etc.
INDEXES = PROCESSED / "indexes"           # local Qdrant, BM25, embedding caches
CACHE = PROCESSED / "cache"               # LLM / embedding response cache
RUNS = ROOT / "runs"                      # one folder per run (not committed)
