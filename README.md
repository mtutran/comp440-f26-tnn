# Does an LLM know less about less-covered people?

COMP 440 final project (Fall 2026): Nadezhda Dominguez Salinas, Tu Tran, Nayla Trigueros Ortiz

## Our question

People ask chatbots about other people all the time, and large language models
learn a lot of what they know from Wikipedia. But Wikipedia doesn't cover
everyone equally: some people have long, much-edited articles in dozens of
languages, and others have a short English stub. We wanted to know:

> When an LLM answers simple factual questions about a person, does its accuracy
> track how much Wikipedia coverage that person has? And is the relationship
> different for women and men, or for people from different parts of the world?

We asked Claude Sonnet 5.5 three questions about 3,000 people:
1. **What year were they born?**
2. **Which country were they a citizen of?**
3. **What was their main occupation?** 

## What we did

1. **Chose the people** (`sampling/`). From Wikidata we took everyone born in
   1900 or later who has an English Wikipedia article, and drew a balanced
   sample: 6 world regions × 2 genders × 3 coverage levels = 36 groups of about
   83 people each. "Coverage level" is how many Wikimedia sites (mostly
   Wikipedia language editions) link to the person's Wikidata entry, split into
   thirds: low, medium and high.
   We also measured article length, number of edits and yearly page views.
2. **Asked the model** (`llm_eval/`). Each question gives the person's name and a
   short Wikidata description so the model knows who we mean. Descriptions often
   contain the answer ("Norwegian politician (1922–1992)"), so for each question
   we removed the part that answers it. The model could always say "unknown".
3. **Graded the answers automatically** against Wikidata, as correct, wrong or
   "unknown". The grader accepts other ways of saying the same thing: "USA" for
   the United States, a former country for its modern successor (Yugoslavia for
   Serbia), and a more specific job (a "pitcher" is a kind of baseball player).
4. **Checked the grader by hand.** Each of us graded 17 answers ourselves and we
   compared our verdicts with the grader's.
5. **Analyzed the results** (`analysis/`): accuracy tables, regression models
   and figures.

We ran small pilots first (200 people), which caught three problems before we
spent most of our budget; see [What the pilots taught us](#what-the-pilots-taught-us).

## What we found

**1. The less coverage someone has, the less the model knows about them.** This
holds for all three questions.

| share correct | low coverage | medium | high |
|---|---|---|---|
| Birth year | 12% | 22% | 49% |
| Citizenship | 73% | 79% | 89% |
| Occupation | 36% | 51% | 72% |

All four coverage measures (page views, article length, edits, number of
languages) predict a correct answer, even when the others are accounted for
(`results/full_analysis/coefficients_M1.csv`).

**2. When the model doesn't know, it mostly says so instead of guessing.** For
little-covered people it said "unknown" to 56% of birth-year questions (15% for
highly covered people) and 45% of occupation questions (16%). The share of
*wrong* answers changes much less across coverage levels.

**3. The model knows less about women, especially their work.** The model was
correct less often for women (birth year 25% vs. 30% for men; occupation 49% vs.
57%; citizenship about the same, 80% vs. 81%). The gap is mainly in how often
it says "unknown": for occupation, 38% of the time for women vs. 25% for men,
and the gap appears at every coverage level. When we count only the questions
the model actually answered, the gap disappears in our regression model (odds
ratio 0.99, `results/full_analysis/robustness.csv`); for occupation, its answers
about women were even right slightly more often (80% vs. 75%). Our sample has equal numbers of women and men in every group,
so the gap isn't a matter of sample size.

**4. Region matters most for birth years.** Birth years were right for 46% of
people from Northern America but 17% from Africa, and for 18% of people from the
Global South vs. 36% from the Global North. That gap remains when we compare
people with the same coverage level (low 8% vs. 16%, medium 12% vs. 30%, high
35% vs. 60%). For occupation there is no Global South / North gap (53% vs. 53%).
After accounting for all four coverage measures, people from Oceania and from
Latin America & the Caribbean are still the least likely to get a correct answer
(`results/full_analysis/adjusted_accuracy.csv`).

**5. The grader is reliable.** Of the 51 answers we checked by hand, we agreed
with the grader on 50. The one disagreement was a gap in Wikidata (it was missing
a US citizenship the model correctly named), not a grader mistake. Correcting for
the tricky cases we over-sampled, we estimate the grader's error rate at about
**2.3%** (`docs/pilot_notes.md`, section 3). We are hand-checking the occupation
grading the same way.

The full tables and figures are in `results/full_analysis/`.

### What our results can't tell us
- **Wikidata is our answer key, and it has gaps.** A missing fact can make a
  right answer look wrong.
- **People with the same name.** With only a name and a short description, the
  model may answer about someone else.
- **Some hints remain.** "Baseball center fielder" still suggests the job, and
  "mayor of Chicago" still suggests the country.
- **One model.** We tested only Claude Sonnet 5.5; other models may differ.
- **Correlation, not cause.** Coverage goes together with fame, era and
  language, so we show that coverage and accuracy move together, not that
  coverage alone causes it.

### What the pilots taught us
Details in [`docs/pilot_notes.md`](docs/pilot_notes.md).
1. **Cut-off answers.** The model thinks before it answers, and with a 150-token
   reply limit 51% of replies were cut off, more often for little-covered people.
   Raising the limit to 2,048 brought that to 0%.
2. **A grader bug.** The hand-check showed "China" being accepted for a
   Taiwanese person. We fixed it and re-graded.
3. **Occupation grading.** The first occupation pilot marked about 12 right
   answers wrong ("radiologist" for a physician), and some descriptions still
   named the job ("Yemeni radiologist"). We fixed both using Wikidata's full
   list of occupations and its "kind of" links.

## How to run the code

You need Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate   # optional: a clean environment
make setup      # install the packages in requirements.txt
make test       # run the automated tests
make demo       # ask and grade 6 example people with a fake model
                # (no API key, no cost; output in /tmp/comp440_demo)
make score      # recompute the grader's error rate from our hand-check sheets
make analysis   # redo the statistics and figures from the saved results
                # (about a minute; output in results/full_analysis/)
```

Without `make`: `pip install -r requirements.txt`, then `python -m pytest`, and
`make -n <target>` prints the command behind each target.

**These commands never call a paid API.** The real model runs (the pilots and the
full runs) were done once, by one of us, with the project's own API key and
spending caps; their exact settings are recorded at the top of
`llm_eval/run_eval.py` and in `docs/pilot_notes.md`. The key was read from an
environment variable on that one computer and is not stored anywhere in this
repository, its history, the results or the cache. The Wikidata and Wikipedia
steps (1–7) need no key; each module describes its inputs and outputs at the top
of the file.

## The steps, module by module

### Stage 1: choosing the people (`sampling/`)

| step | module | what it does | output |
|---|---|---|---|
| 1 | `fetch_wikidata_people` | Early sample of PopQA's people with their Wikidata attributes. | `data/processed/people_sample.csv` |
| 2 | `build_regions` | One row per current country, with its UN region (Americas split into Northern America and Latin America & Caribbean) and Global South flag. | `data/reference/regions.csv` |
| 3 | `build_country_mappings` | Maps citizenships that aren't current countries (Kingdom of the Netherlands, Soviet Union) to modern countries. | `data/reference/country_aliases.csv`, `historical_states.csv` |
| 4 | `assign_region` | Gives each person one region from their citizenship, falling back to their birthplace. | `data/processed/people_regions.csv` |
| 5 | `sample_people` | Candidate pool from Wikidata (via QLever) and the balanced sample over 6 regions × 2 genders × 3 coverage levels, with a fixed seed. | `data/processed/study_sample_pilot.csv` (200), `study_sample_full.csv` (3,000) |
| 6 | `find_missing_citizenships` | Counts every citizenship in the candidate pool, so every one held by 50+ people gets mapped (steps 3 and 5 were then re-run). | `data/reference/citizenship_counts.csv` |
| 7 | `fetch_coverage` | Wikipedia coverage per person: article length, edits, editors, 12-month page views, language editions. | `data/processed/coverage_pilot.csv`, `coverage_full.csv` |
| 7b | `fetch_reference_facts` | Each person's occupations (and education) from Wikidata, for the third question. | `data/processed/reference_facts_full.csv` |

Shared code: `sampling/wikidata.py` (Wikidata queries) and `paths.py` (folder locations).

### Stage 2: asking the model and grading (`llm_eval/`)

| step | module | what it does | output |
|---|---|---|---|
| 8 | `prepare_input` | Turns the sample into the questions' input: country names instead of Wikidata IDs, living or dead, occupations; country-name tables for the grader. | `data/processed/llm_input_pilot.csv`, `llm_input_full.csv` |
| 9 | `run_eval`, using `templates`, `descriptions`, `query`, `grader`, `countries`, `occupations` | Asks each question (with the answer removed from the description), grades each answer, writes a summary and the hand-check sheets. Answers are cached and spending is capped. | `results/<run>/` |
| 10 | `score_handcheck` | The grader's error rate from our hand-checked sheets, reweighted for the tricky cases we over-sampled. | printed; `grader_disagreements.csv` |
| 11 | (fixes) | Grader bugs found by the hand-check were fixed and the answers re-graded from the cache at no cost. | see `docs/pilot_notes.md` |

How the questions, cleaning, grading and spending caps work, and why:
[`docs/llm_eval_design.md`](docs/llm_eval_design.md).

### Stage 3: analysis (`analysis/`)

| step | script | what it does | output |
|---|---|---|---|
| 12 | `pilot_analysis.py` | First look at the pilot, to plan the full analysis. | `results/pilot_analysis/` |
| 12 | `full_analysis.py` | Accuracy tables, logistic regressions on coverage, gender and region, robustness checks, adjusted accuracy and figures. | `results/full_analysis/` |

## Repository map

```
README.md            this file
Makefile             setup, tests, demo, scoring and analysis (no paid API calls)
requirements.txt     Python packages
paths.py             folder locations used by every step
sampling/            stage 1: choosing the people (steps 1–7)
llm_eval/            stage 2: asking and grading (steps 8–11)
analysis/            stage 3: statistics and figures (step 12)
tests/               automated tests (+ fixtures/example_people.csv for the demo)
exploration/         early and one-off scripts, with a README on what each was for
docs/                pilot notes, design of the asking and grading, QLever check
data/raw/            downloads and query caches
data/reference/      lookup tables: regions, country names, occupations
data/processed/      samples, coverage, the questions' input
results/             model runs and analysis:
  full_sonnet_2048/    full run: birth year and citizenship, 3,000 people
  full_occupation/     full run: occupation, 2,972 people (28 have none on Wikidata)
  full_analysis/       statistics and figures for the full runs
  pilot_sonnet_2048/   pilot: 200 people, birth year and citizenship
  pilot_sonnet/        first pilot attempt, 150-token limit (kept as evidence)
  pilot_occupation/    occupation pilot, 216 people (also part of the full run)
  pilot_occupation_v1/ first occupation pilot, before the grading fixes
  pilot_analysis/      statistics for the pilot
  test/                3-person test run
```

Each run folder has `responses.csv` (one row per question: the prompt, the
model's reply, the grade; the occupation run's file is `occu_responses.csv`),
`summary.json` (time, tokens, cost, outcomes) and our three hand-check sheets.

The model's answer cache (`cache/`) is not in the repository. It doubled as our
spending record and stayed on the one computer that ran the paid queries.

## Timeline and budget

| | |
|---|---|
| Pilot: 200 people × 2 questions | 2026-11-29, `results/pilot_sonnet_2048/` |
| Hand-check of the pilot (51 answers) | 2026-11-30: we agreed with the grader on 50 of 51 |
| Full run: 3,000 people × 2 questions | 2026-12-02, `results/full_sonnet_2048/` |
| Occupation pilots and full run | 2026-12-05 and 2026-12-06, `results/pilot_occupation/`, `results/full_occupation/`; hand-check in progress |
| Analysis of the full runs | 2026-12-09, `results/full_analysis/` |
| API spending | $21.90 of our $30 budget (pilot $1.51, full run $13.63, occupation pilots $0.50, occupation full run $6.25) |

## Acknowledgment

We used Claude Code to help us throughout the project, including writing some
code, reviewing code, and debugging. We also used it to match different coding
styles between classmates and check for the project requirements. We designed
the study, made the decisions, checked the results ourselves, and reviewed and
edited all of the writing.
