"""Step 8: turn the study sample into the questions' input, plus two grader tables.

Input:  data/processed/study_sample_pilot.csv (from sampling.sample_people)
Writes:
    data/processed/llm_input_pilot.csv    one row per person, with the columns
        run_eval reads (qid, name, description, birth_year, citizenship,
        is_deceased) plus stratum, gender, region and coverage for the analysis
    data/reference/country_name_aliases.csv   every country's label, aliases and
        demonyms from Wikidata (fetched once; --refresh-aliases to re-download)
    data/reference/historical_to_modern.csv   historical states -> modern
        countries, from historical_states.csv (several successors joined with "|")
    data/reference/occupation_terms.csv   every occupation name and alternative
        name in the sample, removed from descriptions for the occupation question

What it fixes in the sample:
    - citizenship is stored as Wikidata IDs; it becomes country names
    - people with no English label on Wikidata get their Wikipedia title as name
    - is_deceased comes from Wikidata's date of death (P570). People with no death
      date who were born over 100 years ago get "unknown", so the question says
      "is or was" instead of claiming they are alive.
    - occupation and occupation_aliases come from reference_facts_full.csv
      (sampling.fetch_reference_facts), for the occupation question.

How the occupation columns were added to the full-run input (2026-12-05): with
--occupations-only, which adds just those columns to the existing file, so the
other columns stay exactly as the birth-year and citizenship run used them.

How the pilot input was made:  python -m llm_eval.prepare_input
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
import requests

from llm_eval import fetch_country_aliases
from llm_eval.countries import CountryResolver
from paths import PROCESSED, REF

SPARQL = "https://query.wikidata.org/sparql"
USER_AGENT = "COMP440-LLM-coverage-project (student research)"


def fetch_death_dates(qids: list[str]) -> dict[str, str]:
    """qid -> date of death (ISO string) for those who have one in Wikidata."""
    out = {}
    for i in range(0, len(qids), 200):
        values = " ".join(f"wd:{q}" for q in qids[i:i + 200])
        query = f"""SELECT ?p (SAMPLE(?d) AS ?death) WHERE {{
            VALUES ?p {{ {values} }} ?p wdt:P570 ?d }} GROUP BY ?p"""
        r = requests.post(SPARQL, data={"query": query, "format": "json"},
                          headers={"User-Agent": USER_AGENT}, timeout=120)
        r.raise_for_status()
        for b in r.json()["results"]["bindings"]:
            out[b["p"]["value"].rsplit("/", 1)[1]] = b["death"]["value"]
    return out


def citizenship_labels(sample: pd.DataFrame) -> pd.Series:
    counts = pd.read_csv(REF / "citizenship_counts.csv", dtype=str)
    label = dict(zip(counts["qid"], counts["label"]))
    regions = pd.read_csv(REF / "regions.csv", dtype=str)
    label.update({q: c for q, c in zip(regions["qid"], regions["country"]) if q not in label})
    missing = sorted({q for s in sample["citizenship_qids"] for q in s.split("|")} - set(label))
    if missing:
        raise SystemExit(f"No country label for citizenship QIDs {missing}; "
                         "add them to data/reference/citizenship_counts.csv")
    return sample["citizenship_qids"].map(lambda s: "|".join(label[q] for q in s.split("|")))


def drop_names_meaning_a_successor(table: pd.DataFrame, resolver) -> pd.DataFrame:
    """Drop historical states whose name already means one of their successors.

    Tu's table lists "China" -> People's Republic of China | Taiwan. Kept, it
    would make the answer "China" correct for a Taiwanese person. But "China"
    in an answer means the People's Republic, which the country-name list
    already knows, so the name should not stand for every successor.
    """
    def means_a_successor(row):
        name = resolver.canonical(row["historical"])
        successors = {resolver.canonical(m) or m for m in row["modern"].split("|")}
        return name in successors

    dropped = table.apply(means_a_successor, axis=1)
    for name in table.loc[dropped, "historical"]:
        print(f"  not treated as historical (already means a successor): {name}")
    return table[~dropped]


def write_historical(path, aliases_csv):
    """Write historical_to_modern.csv from Tu's historical_states.csv."""
    h = pd.read_csv(REF / "historical_states.csv", dtype=str)
    table = pd.DataFrame({"historical": h["historical_label"],
                          "modern": h["modern_labels"]}).dropna()
    table = drop_names_meaning_a_successor(table, CountryResolver(aliases_csv))
    table.to_csv(path, index=False)
    print(f"wrote {len(table)} historical states to {path}")


def add_names(p):
    """Use the Wikipedia title for the few people with no English Wikidata label.

    A title can end in a bracketed note, e.g. "Lucha Reyes (Mexican singer)".
    The note is cut off: it is not part of the name and can give away the answer.
    """
    no_label = p["label"].isna()
    title = p["enwiki_title"].str.replace(r"\s*\([^()]*\)\s*$", "", regex=True)
    p["name"] = p["label"].fillna(title)
    if no_label.any():
        print(f"{no_label.sum()} people had no label; using their Wikipedia title: "
              + ", ".join(p.loc[no_label, "name"]))
    if p["name"].isna().any():
        raise SystemExit(f"no name for {list(p.loc[p['name'].isna(), 'qid'])}")


def add_is_deceased(p):
    """'true' / 'false' from Wikidata's date of death; '' (unknown) for people
    with no death date born over 100 years ago, so the question says "is or was"."""
    p["death_date"] = p["qid"].map(fetch_death_dates(list(p["qid"])))
    born = pd.to_numeric(p["birth_date"].str.extract(r"^(-?\d+)")[0], errors="coerce")
    very_old = born < dt.date.today().year - 100
    p["is_deceased"] = "false"
    p.loc[p["death_date"].notna(), "is_deceased"] = "true"
    p.loc[p["death_date"].isna() & very_old, "is_deceased"] = ""
    print(f"is_deceased: {(p.is_deceased == 'true').sum()} true, "
          f"{(p.is_deceased == 'false').sum()} false, {(p.is_deceased == '').sum()} unknown")


def add_occupations(p, facts_path):
    """occupation (names) and occupation_aliases (alternative names), both joined
    with "|", from the reference facts. Returns every name and alternative name."""
    f = pd.read_csv(facts_path, dtype=str)
    missing = set(p["qid"]) - set(f["qid"])
    if missing:
        raise SystemExit(f"{len(missing)} people are not in {facts_path}; "
                         "run sampling.fetch_reference_facts for this sample")
    f = f.set_index("qid")
    # an empty entry means a value with no English name; drop it
    p["occupation"] = p["qid"].map(f["occupation_labels"]).fillna("").map(
        lambda s: "|".join(x for x in s.split("|") if x))
    p["occupation_aliases"] = p["qid"].map(f["occupation_aliases"]).fillna("")
    print(f"occupation: {(p.occupation != '').sum()} of {len(p)} people have one")
    terms = set()
    for col in ["occupation", "occupation_aliases"]:
        terms.update(t for s in p[col] for t in s.split("|") if t)
    return sorted(terms)


def write_occupation_terms(terms, path):
    pd.DataFrame({"term": terms}).to_csv(path, index=False)
    print(f"wrote {len(terms)} occupation terms to {path}")


OUTPUT_COLUMNS = ["qid", "name", "description", "birth_year", "citizenship", "is_deceased",
                  "death_date", "stratum", "gender", "region", "region_detail", "global_south",
                  "coverage", "n_sitelinks", "enwiki_title", "citizenship_qids",
                  "occupation", "occupation_aliases"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default=PROCESSED / "study_sample_pilot.csv")
    ap.add_argument("--out", default=PROCESSED / "llm_input_pilot.csv")
    ap.add_argument("--refresh-aliases", action="store_true",
                    help="re-download country_name_aliases.csv even if it exists")
    ap.add_argument("--facts", default=PROCESSED / "reference_facts_full.csv",
                    help="occupations from sampling.fetch_reference_facts")
    ap.add_argument("--occupations-only", action="store_true",
                    help="only add the occupation columns to the existing --out file")
    args = ap.parse_args()

    if args.occupations_only:
        p = pd.read_csv(args.out, dtype=str, keep_default_na=False)
        terms = add_occupations(p, args.facts)
        p.to_csv(args.out, index=False)
        print(f"added occupation columns to {args.out}")
        write_occupation_terms(terms, REF / "occupation_terms.csv")
        return

    p = pd.read_csv(args.sample, dtype=str)
    need = {"qid", "label", "description", "citizenship_qids", "birth_date", "enwiki_title"}
    if need - set(p.columns):
        raise SystemExit(f"{args.sample} is missing columns {sorted(need - set(p.columns))}")

    add_names(p)
    p["citizenship"] = citizenship_labels(p)
    p["birth_year"] = p["birth_date"]
    add_is_deceased(p)
    terms = add_occupations(p, args.facts) if Path(args.facts).exists() else None
    p[[c for c in OUTPUT_COLUMNS if c in p.columns]].to_csv(args.out, index=False)
    print(f"wrote {len(p)} people to {args.out}")

    aliases = REF / "country_name_aliases.csv"
    if args.refresh_aliases or not aliases.exists():
        fetch_country_aliases.main(aliases)
    else:
        print(f"keeping existing {aliases} (use --refresh-aliases to re-download)")
    # the historical table needs the alias list, so it comes after it
    write_historical(REF / "historical_to_modern.csv", aliases)
    if terms:
        write_occupation_terms(terms, REF / "occupation_terms.csv")


if __name__ == "__main__":
    main()
