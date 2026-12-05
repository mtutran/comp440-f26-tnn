"""
occupations.py - Wikidata's occupations: their names and which one is a kind
of which, for grading the occupation question and for cleaning descriptions.
Author: Nadezhda Dominguez Salinas, AI Assistant (Claude Code)

COMP 440 Final Project, used by grader.py and descriptions.py.

Why we need this:
    The occupation pilot showed that matching names alone marks right answers
    wrong: "baseball pitcher" for a "baseball player", "radiologist" for a
    "physician", "tenor" for an "opera singer". Wikidata records that a pitcher
    is a kind of baseball player (property P279, "subclass of"), so the grader
    can accept an answer that is a more specific kind of the person's job.
    The pilot also showed that descriptions kept occupation words nobody in our
    sample has ("Yemeni radiologist"), so descriptions are now cleaned with
    every occupation name on Wikidata, not only those in the sample.

What it saves (run once: python -m llm_eval.occupations):
    data/reference/occupation_names.csv    qid, name (one row per English name
        or alternative name; kind = label or alias) for every occupation held
        by at least 5 people on Wikidata
    data/reference/occupation_parents.csv  qid, parent: "qid is a kind of parent",
        for those occupations and for their parents (two levels)
Source: the QLever Wikidata endpoint, as in sampling/sample_people.py.
The saved files were fetched on 2026-12-05.
"""

from __future__ import annotations

import io
import re
from collections import defaultdict

import pandas as pd
import requests

from .countries import normalize
from paths import REF

NAMES_CSV = REF / "occupation_names.csv"
PARENTS_CSV = REF / "occupation_parents.csv"
MIN_PEOPLE = 5   # leave out occupations almost nobody has (often data errors)

# Too general to count as the right answer, even if Wikidata lists them as
# broader kinds of the person's job ("worker" for a businessperson).
GENERIC = {
    "worker", "person", "human", "professional", "employee", "specialist", "expert",
    "player", "member", "official", "figure", "leader", "personality", "maker",
    "owner", "agent", "occupation", "profession", "job",
}


# Female forms that Wikidata often doesn't list as alternative names
FEMININE = {
    "actress": "actor", "actresses": "actor", "waitress": "waiter", "hostess": "host",
    "stewardess": "steward", "songstress": "singer", "comedienne": "comedian",
    "headmistress": "headteacher", "headmaster": "headteacher", "priestess": "priest",
    "poetess": "poet", "sculptress": "sculptor", "aviatrix": "aviator",
}
# Jobs written with -man / -woman; both become -person ("businessperson" in Wikidata)
PERSON_JOBS = ["chair", "sports", "business", "police", "fire", "sales", "spokes",
               "congress", "camera", "crafts", "news", "states", "anchor", "council",
               "assembly", "committee", "alder", "horse", "show", "weather", "frontiers"]


def fold(s):
    """
    Normalizes an occupation name for comparing: lowercase, no accents or
    punctuation, no leading article, and male/female forms made the same.
    "Actress" -> "actor", "Businesswoman" -> "businessperson",
    "Singer-songwriter" -> "singer songwriter"
    """
    s = normalize(s)
    s = re.sub(r"^(?:a|an|the) ", "", s)
    s = " ".join(FEMININE.get(w, w) for w in s.split())
    # chairman / chairwoman -> chairperson (only for these job words, so "German" stays)
    s = re.sub(rf"\b({'|'.join(PERSON_JOBS)})(?:wo)?m[ae]n\b", r"\1person", s)
    return s


class Occupations:
    """
    Looks up occupations by name and walks Wikidata's "kind of" links.

    lookup("baseball pitcher") -> QIDs whose name or alternative name is that
    text; if none, it tries the text without its first words ("pitcher").
    is_kind_of(a, b, depth) -> True if a is a kind of b within `depth` links.
    """

    def __init__(self, names_csv=NAMES_CSV, parents_csv=PARENTS_CSV):
        names = pd.read_csv(names_csv, dtype=str, keep_default_na=False)
        self.by_name = defaultdict(set)      # folded name -> qids (labels and aliases)
        self.by_label = defaultdict(set)     # folded label -> qids (labels only)
        self.label = {}
        for qid, name, kind in zip(names["qid"], names["name"], names["kind"]):
            f = fold(name)
            if not f:
                continue
            self.by_name[f].add(qid)
            if kind == "label":
                self.by_label[f].add(qid)
                self.label.setdefault(qid, name)
        parents = pd.read_csv(parents_csv, dtype=str, keep_default_na=False)
        self.parents = defaultdict(set)
        for qid, parent in zip(parents["qid"], parents["parent"]):
            self.parents[qid].add(parent)

    def names(self):
        """Every name and alternative name, as written in Wikidata."""
        names = pd.read_csv(NAMES_CSV, dtype=str, keep_default_na=False)
        return names[["name", "kind"]]

    def lookup(self, text):
        words = fold(text).split()
        for i in range(len(words)):
            qids = self.by_name.get(" ".join(words[i:]))
            if qids:
                return qids
        return set()

    def ancestors(self, qid, depth):
        """Every occupation qid is a kind of, up to `depth` links up."""
        seen, frontier = set(), {qid}
        for _ in range(depth):
            frontier = set().union(*(self.parents.get(q, set()) for q in frontier)) - seen
            seen |= frontier
        return seen

    def is_generic(self, qid):
        return fold(self.label.get(qid, "")) in GENERIC


# ---------------------------------------------------------------------------
# Fetching (run once)
# ---------------------------------------------------------------------------

def _query(text):
    from sampling.sample_people import ENDPOINT, HEADERS, PREFIXES
    q = PREFIXES + "PREFIX skos: <http://www.w3.org/2004/02/skos/core#>\n" + text
    r = requests.post(ENDPOINT, data={"query": q}, headers=HEADERS, timeout=(30, 300))
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), dtype=str, keep_default_na=False)
    for c in ("o", "p"):
        if c in d:
            d[c] = d[c].str.rsplit("/", n=1).str[1]
    return d


def fetch():
    occ = (f"{{ SELECT ?o WHERE {{ ?h wdt:P106 ?o }} GROUP BY ?o "
           f"HAVING (COUNT(?h) >= {MIN_PEOPLE}) }}")
    labels = _query(f"SELECT ?o ?name WHERE {{ {occ} ?o rdfs:label ?name "
                    f"FILTER(LANG(?name) = 'en') }}")
    aliases = _query(f"SELECT ?o ?name WHERE {{ {occ} ?o skos:altLabel ?name "
                     f"FILTER(LANG(?name) = 'en') }}")
    names = pd.concat([labels.assign(kind="label"), aliases.assign(kind="alias")])
    names = names.rename(columns={"o": "qid"}).drop_duplicates().sort_values(["qid", "kind", "name"])
    names[["qid", "name", "kind"]].to_csv(NAMES_CSV, index=False)
    print(f"wrote {names['qid'].nunique()} occupations, {len(names)} names to {NAMES_CSV}")

    # "kind of" links for the occupations and, one level further, for their parents
    e1 = _query(f"SELECT ?o ?p WHERE {{ {occ} ?o wdt:P279 ?p }}")
    e2 = _query(f"SELECT ?o ?p WHERE {{ {{ SELECT DISTINCT ?o WHERE {{ "
                f"{occ.replace('?o', '?c')} ?c wdt:P279 ?o }} }} ?o wdt:P279 ?p }}")
    edges = pd.concat([e1, e2]).drop_duplicates().rename(columns={"o": "qid", "p": "parent"})
    edges = edges[edges["parent"].str.fullmatch(r"Q\d+")].sort_values(["qid", "parent"])
    edges.to_csv(PARENTS_CSV, index=False)
    print(f"wrote {len(edges)} 'kind of' links to {PARENTS_CSV}")


if __name__ == "__main__":
    fetch()
