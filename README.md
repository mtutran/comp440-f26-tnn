# Does an LLM know less about less-covered people?

COMP 440 final project (Fall 2026): Nadezhda Dominguez Salinas, Tu Tran, Nayla Trigueros Ortiz

**Question.** When a large language model answers simple factual questions about
people (birth year, citizenship), does its accuracy track how much English
Wikipedia coverage the person has, and does that relationship differ by gender
and world region?

**Approach.** We drew a stratified sample of people from Wikidata (equal numbers
per region × gender × coverage level), measured each person's Wikipedia coverage,
asked Claude Sonnet 5.5 two questions about each, graded the answers
automatically against Wikidata, and hand-checked a sample of the grader's
decisions.

This repository is a record of that process: the code for each step, the data it
produced, the pilot results and what we learned along the way.

## Status

| | |
|---|---|
| Pilot: 200 people × 2 questions | done (2026-11-29), results in `results/pilot_sonnet_2048/` |
| Hand-check of the pilot grading (51 answers) | done (2026-11-30): we agreed with the grader on 50 of 51 |
| Full run: 3,000 people × 2 questions | done (2026-12-02), results in `results/full_sonnet_2048/` |
| Third question, occupation (professor's suggestion) | pilot done (2026-12-05), results in `results/pilot_occupation/`; full run done (2026-12-06), results in `results/full_occupation/`; hand-check in progress |
| API spending | $21.90 of the $30 budget (pilot $1.51, full run $13.63, occupation pilots $0.50, occupation full run $6.25) |

## What we did, step by step

### Stage 1: choosing the people (`sampling/`)

| step | module | what it did | output |
|---|---|---|---|
| 1 | `fetch_wikidata_people` | Early sample of PopQA's people with their Wikidata attributes (gender, citizenship, birth date). | `data/processed/people_sample.csv` |
| 2 | `build_regions` | One row per current country with its UN M49 region (Americas split into Northern America and Latin America & Caribbean) and Global South flag. | `data/reference/regions.csv` |
| 3 | `build_country_mappings` | Mapped citizenships that aren't current countries (e.g. Kingdom of the Netherlands, Soviet Union) to modern countries. | `data/reference/country_aliases.csv`, `historical_states.csv` |
| 4 | `assign_region` | Rules giving each person one region from citizenship, falling back to birthplace. | `data/processed/people_regions.csv` |
| 5 | `sample_people` | Candidate pool from Wikidata via QLever: humans, female/male, born 1900 or later, with an English Wikipedia article. Coverage level = sitelink tertile. Equal-allocation sample over 6 regions × 2 genders × 3 coverage levels (36 cells), fixed seed. | `data/processed/study_sample_pilot.csv` (200 people) |
| 6 | `find_missing_citizenships` | Counted every citizenship in the candidate population; steps 3 and 5 were then re-run so every citizenship held by 50+ candidates is mapped. | `data/reference/citizenship_counts.csv` |
| 7 | `fetch_coverage` | Wikipedia coverage per person: article length, edits, editors, 12-month page views, language editions. | `data/processed/coverage_pilot.csv` |

Shared code: `sampling/wikidata.py` (Wikidata queries) and `paths.py` (folder locations).

### Stage 2: asking the model and grading (`llm_eval/`)

| step | module | what it did | output |
|---|---|---|---|
| 8 | `prepare_input` | Turned the sample into questions' input: citizenship IDs → country names, missing names, living/dead from Wikidata; country-name and historical-state tables for the grader. | `data/processed/llm_input_pilot.csv`, `llm_input_full.csv` |
| 9 | `run_eval` (+ `templates`, `descriptions`, `query`, `grader`, `countries`) | Asked each question (with answer-revealing words removed from the description), graded each answer correct / wrong / refused, wrote a summary and hand-check sheets. Answers are cached; spending is capped. | `results/pilot_sonnet_2048/`, `results/full_sonnet_2048/` |
| 10 | `score_handcheck` | Grader error rate from the hand-checked sheets, reweighted for the over-sampled tricky cases. | printed; `grader_disagreements.csv` |
| 11 | (fixes) | Grader bugs found by the hand-check were fixed and the pilot re-graded from the cache at no cost. | see `docs/pilot_notes.md` |

Design details (questions, description cleaning, grading rules, caps, limitations):
[`docs/llm_eval_design.md`](docs/llm_eval_design.md).

## What we found in the pilot

Claude Sonnet 5.5, 200 people (100 female, 100 male; 32–35 per region), 400
questions, $0.84, about 3 minutes. Share of answers by coverage level:

| | low | medium | high |
|---|---|---|---|
| birth year correct | 16% | 18% | 52% |
| birth year "unknown" | 49% | 41% | 14% |
| citizenship correct | 75% | 76% | 88% |

Accuracy rises with coverage for both questions; for little-covered people the
model mostly declines to give a birth year rather than guessing. These are pilot
numbers. When we checked 51 of the grader's decisions by hand, we disagreed
with it only once, and that was because Wikidata was missing a citizenship. We
estimate the grader's error rate at 2.3% for the full run.

Lessons from the pilot ([`docs/pilot_notes.md`](docs/pilot_notes.md)):
1. **Hidden reasoning cut off answers.** With a 150-token reply limit, 51% of
   replies were cut off before answering, more often for low-coverage people,
   which would have biased the comparison. The limit was raised to 2048; no
   reply was cut off.
2. **The hand-check found a grader bug.** "China" was accepted for a Taiwanese
   person; fixed and re-graded (one answer changed).
3. **Wikidata is not always complete.** The model named a real US citizenship
   that Wikidata lacked; such cases are reported separately from grader errors.

## Repository map

```
README.md            this file
Makefile             verification commands (below)
requirements.txt     Python packages
paths.py             folder locations used by every step
sampling/            stage 1: steps 1–7
llm_eval/            stage 2: steps 8–11
tests/               automated tests (+ fixtures/example_people.csv for the demo)
exploration/         early and one-off scripts, with a README on what each was for
data/raw/            downloads and query caches (PopQA, QLever candidates, coverage)
data/reference/      lookup tables: regions, country names, historical states
data/processed/      samples, coverage, LLM input
results/             LLM runs: responses, summaries, hand-check sheets
                       pilot_sonnet_2048/  the pilot
                       pilot_sonnet/       first attempt, 150-token limit (kept as evidence)
                       test/               3-person test run
docs/                pilot notes, LLM-stage design, QLever verification
figures/             PopQA popularity plot
```

The LLM answer cache (`cache/`) is not in the repository: it also serves as the
spending record and was kept on the one computer that ran the paid queries.

## Checking the code

Requires Python 3.10+. From the repository root:

```bash
make setup    # install the packages in requirements.txt
make test     # run the test suite
make demo     # the whole ask-and-grade step on 6 example people, with a fake
              # model: no API key, no cost; output in /tmp/comp440_demo
make score    # recompute the grader error rate from the hand-check sheets
```

Without `make`: `pip install -r requirements.txt`, `python -m pytest`, and the
commands shown by `make -n demo` / `make -n score`.

The paid steps (the pilot and the full run) were run once, by one group member,
with the project's API key and spending caps; their exact settings are recorded
in `llm_eval/run_eval.py` and `docs/pilot_notes.md`. The Wikidata and Wikipedia
steps (1–7) need no key; each module documents its inputs and outputs at the top.
