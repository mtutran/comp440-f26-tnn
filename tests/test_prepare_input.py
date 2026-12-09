"""
test_prepare_input.py - tests for building the questions' input
(llm_eval/prepare_input.py): names, occupations, and the historical-state
table (e.g. "China" must not count as correct for a Taiwanese person).

COMP 440 Final Project. Run with:  make test  (or: python -m pytest)
"""

import pandas as pd

from llm_eval.grader import Grader, CORRECT, WRONG
from llm_eval.prepare_input import add_names, drop_names_meaning_a_successor

TABLE = pd.DataFrame({
    "historical": ["China", "Soviet Union"],
    "modern": ["People's Republic of China|Taiwan", "Russia|Ukraine|Lithuania"],
})


def test_china_is_not_a_historical_state_for_taiwan(tmp_path):
    kept = drop_names_meaning_a_successor(TABLE, Grader().resolver)
    assert list(kept["historical"]) == ["Soviet Union"]

    hist = tmp_path / "historical.csv"
    kept.to_csv(hist, index=False)
    g = Grader(historical_csv=str(hist))
    assert g.grade("citizenship", "Answer: China", "Taiwan").outcome == WRONG
    assert g.grade("citizenship", "Answer: China", "People's Republic of China").outcome == CORRECT
    assert g.grade("citizenship", "Answer: Ukraine", "Soviet Union").outcome == CORRECT


def test_wikipedia_title_loses_its_bracketed_note():
    p = pd.DataFrame({
        "qid": ["Q1", "Q2", "Q3"],
        "label": [None, None, "Ana (Ana) Ruiz"],
        "enwiki_title": ["Lucha Reyes (Mexican singer)", "Julie Gao", "Ana Ruiz"],
    })
    add_names(p)
    # the note is cut from titles; real Wikidata labels are left alone
    assert list(p["name"]) == ["Lucha Reyes", "Julie Gao", "Ana (Ana) Ruiz"]


def test_occupations_come_from_reference_facts(tmp_path):
    from llm_eval.prepare_input import add_occupations
    facts = tmp_path / "facts.csv"
    pd.DataFrame({"qid": ["Q1", "Q2"], "occupation_labels": ["actor||singer", None],
                  "occupation_aliases": ["actress", None]}).to_csv(facts, index=False)
    p = pd.DataFrame({"qid": ["Q1", "Q2"]})
    add_occupations(p, facts)
    # an empty entry (a value with no English name) is dropped; no occupation -> ""
    assert list(p["occupation"]) == ["actor|singer", ""]
