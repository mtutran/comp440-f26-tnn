# Pilot notes (Claude Sonnet 5.5, 200 people x 2 questions)

## 1. Reply limit: hidden reasoning cut off half the answers (2026-11-23)

Sonnet 5.5 reasons silently before answering; that reasoning counts toward the
reply limit (`max_tokens`) and is billed as output.

| run | limit | cut off | cost |
|---|---|---|---|
| `results/pilot_sonnet/` | 150 | 203 of 400 (51%), more often for low-coverage people (76 low vs 49 high) | $0.60 |
| 20-question test | 2048 | 0 of 20 (mean 286 tokens, max 513) | $0.06 |
| `results/pilot_sonnet_2048/` | 2048 | 0 of 400 (mean 190 tokens, max 1042) | $0.84 |

Dropping the cut-off answers would have biased the coverage comparison, so the
limit was raised to 2048 (now the default) and the budget raised to $30 with the
professor's approval. Projected full run (3,000 people): about $13.

## 2. Hand-check, first sheet (2026-11-29, before the China fix)

Nadezhda's 17 rows: 15 agree with the grader, 2 disagree, both citizenship.

| person | gold | model | grader | human | cause |
|---|---|---|---|---|---|
| Zi Hong | Taiwan | China | correct | wrong | **grader bug** (below) |
| Nichole Denby | Nigeria | United States | wrong | correct | **gold incomplete**: Wikidata lacks her US citizenship |

Grader error on these 17 rows: 2/17 = 11.8% (95% CI 3.3% to 34.3%), reweighted
8.1%. Final numbers need all 51 rows.

### The grader bug and its fix

Tu's `data/reference/historical_states.csv` has a row "China" -> People's Republic
of China | Taiwan (China as a historical whole). Once the grader accepted states
with several successors, any answer "China" matched gold "Taiwan".

Fix (`llm_eval/prepare_input.py`): a historical name that the country-name list
already resolves to one of its own successors means that country, so it is not
expanded. This drops three rows: China (-> PRC), Republic of China (-> Taiwan),
Republic of Egypt (-> Egypt, no change). The pilot was re-graded from the cache
(no API calls); only the grader's `outcome` column in the hand-check sheets was
updated, so human answers were kept.

Gold gaps like Nichole Denby's are not grader errors; report them separately as a
limitation of using Wikidata as ground truth.
