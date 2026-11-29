"""Folder locations, defined once so every step (sampling/, llm_eval/, exploration/)
agrees on where files live. Paths are absolute, so commands work from any folder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent          # the repository root (this file lives there)
DATA = ROOT / "data"
RAW = DATA / "raw"                 # downloads and query caches, kept as fetched
REF = DATA / "reference"           # lookup tables: regions, country names, historical states
PROCESSED = DATA / "processed"     # samples, coverage, LLM input
RESULTS = ROOT / "results"         # LLM runs: responses, summaries, hand-check sheets
CACHE = ROOT / "cache"             # LLM answer cache + spending record (not in git)
DOCS = ROOT / "docs"
FIGURES = ROOT / "figures"
