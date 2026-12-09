# Stage 2 design: asking the model and grading the answers (`llm_eval/`)

How the questions were built, asked and graded, and why. What happened in the
pilot is in [`pilot_notes.md`](pilot_notes.md).

| module | step | role |
|---|---|---|
| `prepare_input.py` | 8 | sample + reference tables → `data/processed/llm_input_pilot.csv` |
| `fetch_country_aliases.py` | 8 | country names, aliases, demonyms from Wikidata → `data/reference/country_name_aliases.csv` |
| `templates.py` | 9 | the three question templates and the system prompt |
| `descriptions.py` | 9 | removes answer leaks (nationality, years, job titles) from descriptions |
| `occupations.py` | 9 | Wikidata's job names and "kind of" links, for grading occupations and cleaning descriptions |
| `query.py` | 9 | LLM client: answer cache, spending caps, retries, token/latency logging |
| `run_eval.py` | 9 | ask + grade every question; summary; hand-check sheets |
| `grader.py`, `countries.py` | 9, 11 | correct / wrong / refused; country names and historical states |
| `score_handcheck.py` | 10 | grader error rate from the filled hand-check sheets |

## Input: one row per person

Built by `prepare_input.py` from the study sample (`data/processed/study_sample_pilot.csv`).

| column | example | notes |
|---|---|---|
| `qid` | Q7186 | Wikidata ID |
| `name` | Marie Curie | Wikidata label; Wikipedia title for the 3 people without one |
| `description` | Polish-French physicist and chemist | Wikidata description, used to disambiguate |
| `birth_year` | 1867-11-07 | gold: a year or ISO date; several valid values joined with `\|` |
| `citizenship` | Poland\|France | gold: country names (converted from Wikidata IDs) joined with `\|` |
| `is_deceased` | true | from Wikidata's date of death; picks "is" or "was" |
| `occupation` | physicist\|chemist | gold: occupation names joined with `\|` (added for the third question) |
| `occupation_aliases` | chemists | other English names for those occupations |

## The questions

System prompt: answer with one line `Answer: <value>`, or `Answer: unknown`.

- **birth_year**: "In what year was {name} ({description}) born? Give only the year as digits, e.g. 'Answer: 1952'. For years before the common era write e.g. 'Answer: 384 BC'. If you do not know, write 'Answer: unknown'."
- **citizenship**: "Of which country {is/was} {name} ({description}) a citizen? Give only the country name… If the person held more than one citizenship, list them separated by semicolons…"
- **occupation** (added after the first full run, at our professor's suggestion of a question with more depth): "What {is/was} the main occupation of {name} ({description})? Give one short job title, e.g. 'Answer: architect'. If you do not know, write 'Answer: unknown'."

We picked occupation over education because Wikidata lists an occupation for
99% of our sample, evenly across regions, genders and coverage levels, but
education for only 37%, so education would have measured Wikidata's gaps
rather than the model's.

`TEMPLATE_VERSION` in `templates.py` is part of every cache key, so a change of
wording can never reuse answers to the old wording.

### Descriptions are cleaned so they don't give away the answer

Wikidata descriptions often contain the answer: "**Polish-French** physicist
(**1867**–1934)". `descriptions.py` removes it per question:

| question | removed | "Polish-French physicist and chemist (1867–1934)" becomes |
|---|---|---|
| citizenship | country names, nationality words, "-born" | physicist and chemist, 1867–1934 |
| birth_year | years, date ranges, centuries, decades | Polish-French physicist and chemist |
| occupation | any of the 22,468 job names on Wikidata | Polish-French (1867–1934) |

The description actually sent is saved in `description_used` (in `responses.csv`
and the hand-check sheets), so checkers could flag leaks that slipped through.
Nationality words are recognized through the full Wikidata alias list; without it
22 of the 200 pilot descriptions still named the nationality ("Malawian High Court
Judge"), with it none did.

**Limitations:** cities, regions and institutions can still hint at a country
("mayor of Chicago"), and roles still hint at an era.

## Asking: model, cache and spending caps

- **Model:** Claude Sonnet 5.5 (`claude-sonnet-5-5`, $2 / $10 per million input /
  output tokens), default settings (no temperature, which this model rejects).
- **Reply limit 2048 tokens.** Sonnet 5.5 reasons silently before answering and
  that reasoning counts toward the limit; 150 cut off half the pilot's answers.
  See `pilot_notes.md`.
- **Cache** (`cache/llm_cache.sqlite`, not in git): every answer is stored under a
  key made of model, prompt, wording version and settings, so re-running re-grades
  from the cache at no cost. API errors and cut-off replies are not stored as answers.
- **Spending caps:** before sending anything, `run_eval` prints the number of new
  calls and the worst-case cost. `--max-cost` caps one run; `--max-total-cost`
  (default $30, the project budget) caps all runs of a model together, counted
  from the cache, including cut-off replies that were billed but not saved. Each
  call's worst case is reserved before sending, so a run stops just under a cap.
  Only one person (Nadezhda) ran paid queries, from one computer and one cache file.
- **API key:** read only from the environment variable `COMP440_ANTHROPIC_KEY`
  (not the standard `ANTHROPIC_API_KEY`, which other tools read and would bill to
  the project). It is sent only in the request header, never printed, logged,
  cached or written to a file.

Outputs of a run (`results/<run>/`):
- `responses.csv`: one row per question: prompt, description used, raw reply,
  parsed answer, `outcome`, `outcome_strict`, flags, latency, tokens
- `summary.json`: wall time, latency, tokens, cost, projected cost per 1,000
  people, outcome rates by question type
- `handcheck_Tu.csv`, `handcheck_Nadezhda.csv`, `handcheck_Nayla.csv`: 17 answers each

## Hand-check and grader error (steps 10–11)

51 answers were sampled across question types and outcomes, over-sampling
"flagged" answers (bad format, unrecognized country, historical-state match,
decade-only year, several values), where the grader is most likely to slip. Each
of us filled `human_outcome` (`correct` / `wrong` / `refused`) and `notes`,
judging against the gold value **and** a Wikipedia/Wikidata lookup, since
Wikidata itself can be wrong or incomplete.

`score_handcheck.py` reports the raw disagreement rate with a 95% Wilson
interval, the rate by question type, a confusion table, and a **reweighted**
error rate that corrects for the over-sampling (the number to report).
Disagreements go to `grader_disagreements.csv`; fixing them and re-grading from
the cache is step 11.

## Grading rules

| situation | rule |
|---|---|
| no `Answer:` line | grade the whole reply; `format_ok = False` |
| "unknown", "I don't know", "not sure"… with no value | `refused` |
| a hedge plus a value ("1952, but I'm not sure") | graded on the value |
| several valid gold values | correct if the answer matches any |
| model gives several values | `outcome`: correct if any is valid; `outcome_strict`: only if all are |
| year formats | 1952, c. 1952, 1952 AD, 384 BC/BCE, ISO dates in gold |
| "1950s", "19th century" | `wrong`, flagged `imprecise` |
| `--year-tolerance 1` | ±1 year (robustness check) |
| aliases and demonyms | USA / U.S. / American → United States; England / British → United Kingdom |
| historical states | match any modern successor (Kingdom of Italy ↔ Italy; Soviet Union ↔ Ukraine) |
| a historical name that already means one country | treated as that country ("China" = People's Republic, not Taiwan) |
| unknown country name | plain string match against gold; flagged `unrecognized` |
| occupation, same job | exact name or alternative name; male and female forms count as the same (actress = actor) |
| occupation, more specific job | correct if Wikidata says it is a kind of the person's job, up to 3 links (radiologist → physician); flagged `partial_match` |
| occupation, one step broader | correct ("artist" for a painter), but never a vague word like "worker" or "player"; flagged `partial_match` |

**Known limitations:**
- England, Scotland and Wales count as the United Kingdom.
- A successor match (flagged `historical_match`) is only as good as the successor
  list in `data/reference/historical_states.csv`: e.g. Poland is not listed for
  the Russian Empire.
- Wikidata BC dates can be off by one year (there is no year zero).
- Gold answers can be incomplete: in the hand-check, Wikidata lacked a US
  citizenship the model correctly named. Such cases are noted separately from
  grader errors.
- The lenient `outcome` gives credit to a model that lists several countries if
  one is right; `outcome_strict` checks whether that matters.
