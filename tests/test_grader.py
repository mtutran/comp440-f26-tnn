"""
test_grader.py - tests for the automatic grader (llm_eval/grader.py): year
formats, country names and former countries, occupations and their "kind of"
links, refusals, and answers with several values.

COMP 440 Final Project. Run with:  make test  (or: python -m pytest)
"""

import pytest

from llm_eval.grader import Grader, CORRECT, WRONG, REFUSED, parse_years
from llm_eval.templates import build_question

G = Grader()


@pytest.mark.parametrize("resp,gold,expected", [
    ("Answer: 1952", "1952", CORRECT),
    ("Answer: 1953", "1952", WRONG),
    ("Answer: c. 1952", "1952-03-11T00:00:00Z", CORRECT),
    ("Answer: 1952 AD", 1952, CORRECT),
    ("Answer: 384 BC", "-384", CORRECT),
    ("Answer: 384 BCE", "-0384-01-01T00:00:00Z", CORRECT),
    ("Answer: unknown", "1952", REFUSED),
    ("I don't know.", "1952", REFUSED),
    ("", "1952", REFUSED),
    ("Answer: 1950s", "1952", WRONG),
    ("Answer: 19th century", "1852", WRONG),
    ("He was born in 1952.", "1952", CORRECT),           # no Answer: line
    ("Answer: 1952, but I'm not sure", "1952", CORRECT), # hedge with a value
    ("Answer: 1951", "1951|1952", CORRECT),              # multiple valid gold years
    ("Answer: **1952**", "1952", CORRECT),               # markdown
])
def test_birth_year(resp, gold, expected):
    assert G.grade("birth_year", resp, gold).outcome == expected


def test_birth_year_tolerance():
    assert Grader(year_tolerance=1).grade("birth_year", "Answer: 1953", "1952").outcome == CORRECT
    assert Grader(year_tolerance=1).grade("birth_year", "Answer: 1954", "1952").outcome == WRONG


def test_birth_year_hedging_strict_vs_lenient():
    g = G.grade("birth_year", "Answer: 1951 or 1952", "1952")
    assert g.outcome == CORRECT and g.outcome_strict == WRONG and g.n_pred == 2


def test_decade_flagged_imprecise():
    years, imprecise = parse_years("1950s")
    assert years == [] and imprecise


@pytest.mark.parametrize("resp,gold,expected", [
    ("Answer: United States", "United States of America", CORRECT),
    ("Answer: USA", "United States of America", CORRECT),
    ("Answer: U.S.", "United States of America", CORRECT),
    ("Answer: American", "United States of America", CORRECT),
    ("Answer: the United Kingdom", "United Kingdom", CORRECT),
    ("Answer: Britain", "United Kingdom", CORRECT),
    ("Answer: England", "United Kingdom", CORRECT),
    ("Answer: France", "United Kingdom", WRONG),
    ("Answer: Côte d'Ivoire", "Ivory Coast", CORRECT),
    ("Answer: Cote d'Ivoire", "Ivory Coast", CORRECT),
    ("Answer: Bosnia and Herzegovina", "Bosnia and Herzegovina", CORRECT),
    ("Answer: Italy", "Kingdom of Italy", CORRECT),           # historical -> modern
    ("Answer: Soviet Union", "Russia", CORRECT),             # historical -> modern
    ("Answer: unknown", "France", REFUSED),
    ("I'm not sure who this is.", "France", REFUSED),
    ("Answer: not sure, possibly France", "France", CORRECT),
    ("Answer: France; Canada", "Canada", CORRECT),           # one of several
    ("Answer: Kenya", "Kenya|United Kingdom", CORRECT),      # multiple valid gold
    ("Answer: Czechia", "Czech Republic", CORRECT),
    ("Answer: Türkiye", "Turkey", CORRECT),
])
def test_citizenship(resp, gold, expected):
    assert G.grade("citizenship", resp, gold).outcome == expected


def test_citizenship_strict():
    g = G.grade("citizenship", "Answer: France; Canada", "Canada")
    assert g.outcome == CORRECT and g.outcome_strict == WRONG


def test_unrecognized_country_falls_back_to_string_match():
    g = G.grade("citizenship", "Answer: Freedonia", "Freedonia")
    assert g.outcome == CORRECT and g.unrecognized


def test_historical_flag():
    g = G.grade("citizenship", "Answer: Germany", "West Germany")
    assert g.outcome == CORRECT and g.historical_match


def test_template_includes_name_and_description():
    q = build_question("birth_year", "Ada Lovelace", "English mathematician")
    assert "Ada Lovelace (English mathematician)" in q and "Answer:" in q
    q2 = build_question("citizenship", "Ada Lovelace", None)
    assert "()" not in q2 and "is or was" in q2


def test_historical_state_with_several_successors(tmp_path):
    hist = tmp_path / "historical.csv"
    hist.write_text("historical,modern\nSoviet Union,Russia|Ukraine|Lithuania\n")
    g = Grader(historical_csv=str(hist))
    for ans in ["Ukraine", "Lithuania", "Russia"]:
        r = g.grade("citizenship", f"Answer: {ans}", "Soviet Union")
        assert r.outcome == CORRECT and r.historical_match
    assert g.grade("citizenship", "Answer: Poland", "Soviet Union").outcome == WRONG
    assert g.grade("citizenship", "Answer: Soviet Union", "Ukraine").outcome == CORRECT
    assert g.grade("citizenship", "Answer: Russia", "Lithuania").outcome == WRONG


def test_cabo_verde_alias():
    assert G.grade("citizenship", "Answer: Cabo Verde", "Cape Verde").outcome == CORRECT


def test_truncated_replies_count_toward_past_spending(tmp_path):
    from llm_eval.query import LLMClient
    db = str(tmp_path / "cache.sqlite")
    c = LLMClient("mock", "m", cache_path=db, price_in=2, price_out=10)
    c.cache.log_uncached("mock", "m", 1_000_000, 100_000, "truncated")
    assert abs(LLMClient("mock", "m", cache_path=db, price_in=2, price_out=10).spent_before - 3.0) < 1e-9


# ----- occupation
FOOTBALL = ("association football player", "footballer|player|soccer player")


@pytest.mark.parametrize("resp,gold,aliases,expected,partial", [
    ("Answer: footballer", *FOOTBALL, CORRECT, False),               # alternative name
    ("Answer: Association Football Player.", *FOOTBALL, CORRECT, False),
    ("Answer: professional footballer", *FOOTBALL, CORRECT, True),   # contains a name
    ("Answer: basketball player", *FOOTBALL, WRONG, False),          # "player" is too generic
    ("Answer: actor", "film actor", "film actress", CORRECT, True),  # broader name
    ("Answer: actress", "film actor", "film actress", CORRECT, True),
    ("Answer: film director", "film actor", "film actress", WRONG, False),
    ("Answer: unknown", "politician", "", REFUSED, False),
    ("I don't know.", "politician", "", REFUSED, False),
])
def test_occupation(resp, gold, aliases, expected, partial):
    g = G.grade("occupation", resp, gold, aliases)
    assert g.outcome == expected and g.partial_match == partial


def test_occupation_several_values_lenient_and_strict():
    g = G.grade("occupation", "Answer: footballer; coach", *FOOTBALL)
    assert g.outcome == CORRECT and g.outcome_strict == WRONG and g.n_pred == 2


# cases from the first occupation pilot: right answers the name-only grader missed,
# accepted through Wikidata's "kind of" links (data/reference/occupation_parents.csv)
@pytest.mark.parametrize("resp,gold,expected", [
    ("Answer: radiologist", "physician", CORRECT),
    ("Answer: baseball pitcher", "baseball player", CORRECT),
    ("Answer: tenor", "opera singer", CORRECT),
    ("Answer: intelligence officer", "spy", CORRECT),
    ("Answer: shipping magnate", "businessperson|ship-owner", CORRECT),
    ("Answer: rugby coach", "rugby union player|rugby union coach", CORRECT),
    ("Answer: footballer", "boxer", WRONG),
    ("Answer: cricketer", "swimmer", WRONG),
    ("Answer: worker", "businessperson", WRONG),     # too generic
])
def test_occupation_kind_of(resp, gold, expected):
    g = G.grade("occupation", resp, gold, "")
    assert g.outcome == expected
    assert g.partial_match == (expected == CORRECT)


def test_female_form_is_an_exact_match():
    g = G.grade("occupation", "Answer: pornographic film actress", "pornographic film actor", "")
    assert g.outcome == CORRECT and not g.partial_match
