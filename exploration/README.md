# Exploration: early and one-off scripts

Work that shaped the project but is not part of the final pipeline. Kept so the
process is visible. Each is a module run from the repository root
(`python -m exploration.<name>`); their outputs are already in the repo.

| script | what it was for | output |
|---|---|---|
| `explore_popqa.py` | First look at PopQA (the dataset this project starts from): download the test split and plot how popular its subjects are. | `data/raw/popqa.csv`, `figures/popularity.png` (the plot is not kept in the repository) |
| `fetch_wiki_stats.py` | Early test: English Wikipedia article length and edit count for 20 sampled people, to see whether coverage could be measured this way. Grew into `sampling/fetch_coverage.py`. | `data/processed/people_wiki_stats.csv` |
| `grade_birth_years.py` | Toy birth-year grader on hand-written answers (no API key yet). Its ideas went into `llm_eval/grader.py`, which replaced it. | printed only |
| `check_people_sample.py` | Sanity checks on the early PopQA-based sample: is every entity a human (P31 = Q5)? How many were born before 1900? | printed only |
| `verify_qlever.py` | Before switching the sampling queries from WDQS to QLever (WDQS timed out on large countries), compared both on four countries. | `docs/qlever_verification.md` |

`explore_popqa.py` needs `datasets` and `matplotlib` (in `requirements.txt`).
