"""Fetch reference facts (occupations, educational institutions) for the full sample.

Input:  data/processed/study_sample_full.csv (qid, label; region, gender and coverage
        for the summary). Not modified.
Output: data/processed/reference_facts_full.csv, one row per person in the sample:
          qid, label
          occupation_qids, occupation_labels, occupation_aliases, n_occupations
          education_qids, education_labels, education_aliases, n_education
        Multi-valued fields are joined by "|". *_qids are sorted, and *_labels has
        one entry per QID in the same order (English label; an empty entry if the
        value has no English label, so split with str.split("|") rather than
        sampling.wikidata.split, which drops empty entries). *_aliases is every
        English alias (skos:altLabel) of all the values, deduplicated and sorted,
        leaving out aliases identical to one of the labels; which alias belongs to
        which value is kept in the raw cache files (see below).

Source: the QLever Wikidata endpoint, as in sample_people.py (the index description
is printed at the start of each run; cite it with the run date). The saved reference
facts were fetched on 2026-12-04 from QLever's index of the 23 Nov 2026 Wikidata dump
(latest-all.ttl.bz2 from 23.11.2026, updated live), while the sample itself was drawn
from the 10 Aug 2026 dump (see sample_people.py). Facts edited in Wikidata between
the two dates are therefore as of the later dump.
  occupation             P106
  educated at            P69
Statements of preferred or normal rank are used (deprecated ones are left out), via
p:/ps: rather than wdt:, so that a person with one occupation marked "preferred"
keeps their other, normal-rank occupations too. "Unknown value" statements (blank
nodes) are left out. Labels and aliases are those with language tag exactly "en".

Querying, caching and retries follow sample_people.py and use its run_query (POST,
300 s deadline per query, up to 8 attempts, retrying on connection errors, HTTP 429
and 5xx with Retry-After or at least 15, 30, 45 ... s, and on QLever errors appended
to a 200 response; 1 s pause between queries). People are queried BATCH at a time
per property with VALUES; each query's rows are cached (long format: person, value,
label, alias) in data/raw/reference_facts_qlever/<property>_<hash>.csv, where the
hash is of the batch's sorted QIDs, so reruns skip finished queries and a changed
sample re-queries only the batches that changed. A batch that times out is marked
with a .timeout file and split in half.

After saving, prints by region x gender x coverage how many people have at least
one occupation and at least one educational institution, and lists every group in
which fewer than half have education data.

Usage: python -m sampling.fetch_reference_facts
"""

import hashlib
import time
from datetime import date

import pandas as pd

from paths import PROCESSED, RAW, ROOT
from sampling.sample_people import (BLANK, LEVELS, PAUSE, PREFIXES, SEP, QueryTimeout,
                                    run_query, short, snapshot_info)

SAMPLE_PATH = PROCESSED / "study_sample_full.csv"
OUT_PATH = PROCESSED / "reference_facts_full.csv"
CACHE_DIR = RAW / "reference_facts_qlever"
BATCH = 100   # people per query
PROPERTIES = {"occupation": "P106", "education": "P69"}

QUERY = PREFIXES + """PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?person ?value ?label ?alias
WHERE {
  VALUES ?person { %(values)s }
  ?person p:%(prop)s ?statement .
  ?statement ps:%(prop)s ?value ; wikibase:rank ?rank .
  FILTER(?rank != wikibase:DeprecatedRank)
  OPTIONAL { ?value rdfs:label ?label . FILTER(LANG(?label) = "en") }
  OPTIONAL { ?value skos:altLabel ?alias . FILTER(LANG(?alias) = "en") }
}
"""
COLUMNS = ["person", "value", "label", "alias"]


def check_rows(df, name, batch):
    """Fail loudly on malformed rows or people outside the batch."""
    ok = (df["person"].isin(batch)
          & (df["value"].str.fullmatch(r"Q\d+") | df["value"].str.contains(BLANK, regex=False)))
    if not ok.all():
        raise RuntimeError(f"{name}: {(~ok).sum()} malformed rows; delete its cache file "
                           f"and rerun")


def fetch_batch(prop, batch):
    """Long-format rows for `prop` and the QIDs in `batch`, cached; halves on timeout."""
    digest = hashlib.sha1(",".join(sorted(batch)).encode()).hexdigest()[:12]
    name = f"{prop}_{digest}"
    cache, marker = CACHE_DIR / f"{name}.csv", CACHE_DIR / f"{name}.timeout"
    if cache.exists():
        df = pd.read_csv(cache, dtype=str, keep_default_na=False)
        check_rows(df, cache.name, batch)
        return [df]
    if not marker.exists():
        try:
            values = " ".join(f"wd:{q}" for q in batch)
            df = run_query(QUERY % {"values": values, "prop": prop})
            time.sleep(PAUSE)
            df = df.reindex(columns=COLUMNS, fill_value="")
            for c in ["person", "value"]:
                df[c] = short(df[c])
            check_rows(df, name, batch)
            tmp = cache.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            tmp.rename(cache)
            print(f"  {name}: {len(batch)} people, {df['person'].nunique()} with values")
            return [df]
        except QueryTimeout:
            marker.touch()
            print(f"  {name}: timed out, splitting")
            time.sleep(PAUSE * 10)
    if len(batch) == 1:
        raise RuntimeError(f"{name} timed out even for a single person")
    mid = len(batch) // 2
    return fetch_batch(prop, batch[:mid]) + fetch_batch(prop, batch[mid:])


def fetch_property(prop, qids):
    batches = [qids[i:i + BATCH] for i in range(0, len(qids), BATCH)]
    print(f"{prop}: {len(batches)} batches of up to {BATCH} people")
    frames = [df for b in batches for df in fetch_batch(prop, b)]
    return pd.concat(frames, ignore_index=True)


def aggregate(rows, field, qids):
    """One row per QID: <field>_qids, _labels (aligned), _aliases, n_<field>."""
    rows = rows[~rows["value"].str.contains(BLANK, regex=False)]
    n_blank_label = rows.loc[rows["label"] == "", "value"].nunique()
    if n_blank_label:
        print(f"  {field}: {n_blank_label} distinct values have no English label")
    for c in ["label", "alias"]:
        if rows[c].str.contains(SEP, regex=False).any():
            raise RuntimeError(f"{field}: a {c} contains '{SEP}'")
    labels = rows.groupby("value")["label"].max()   # at most one "en" label per value
    out = {}
    for person, g in rows.groupby("person"):
        values = sorted(set(g["value"]), key=lambda q: int(q[1:]))
        names = [labels[v] for v in values]
        aliases = sorted({a for a in g["alias"] if a} - set(names))
        out[person] = (SEP.join(values), SEP.join(names), SEP.join(aliases), len(values))
    cols = [f"{field}_qids", f"{field}_labels", f"{field}_aliases", f"n_{field}"]
    df = pd.DataFrame.from_dict(out, orient="index", columns=cols)
    df = df.reindex(qids)
    df[cols[:3]] = df[cols[:3]].fillna("")
    df[cols[3]] = df[cols[3]].fillna(0).astype(int)
    return df


def summarize(sample, facts):
    df = sample[["qid", "region", "gender", "coverage"]].merge(facts, on="qid")
    df["has_occupation"] = df["n_occupation"] > 0
    df["has_education"] = df["n_education"] > 0
    g = df.groupby(["region", "gender", "coverage"])
    table = pd.DataFrame({
        "n": g.size(),
        "with_occupation": g["has_occupation"].sum(),
        "with_education": g["has_education"].sum(),
    })
    table = table.reindex(pd.MultiIndex.from_tuples(
        sorted(table.index, key=lambda t: (t[0], t[1], LEVELS.index(t[2]))),
        names=table.index.names))
    table["pct_occupation"] = (100 * table["with_occupation"] / table["n"]).round(1)
    table["pct_education"] = (100 * table["with_education"] / table["n"]).round(1)

    print("\nPeople with at least one occupation / educational institution, "
          "by region x gender x coverage:")
    print(table.to_string())
    print(f"\nOverall: {df['has_occupation'].sum()}/{len(df)} with an occupation "
          f"({df['has_occupation'].mean():.1%}), {df['has_education'].sum()}/{len(df)} "
          f"with an educational institution ({df['has_education'].mean():.1%})")

    low = table[table["with_education"] < table["n"] / 2]
    print(f"\nGroups where fewer than half have education data: {len(low)} of {len(table)}")
    for (region, gender, coverage), r in low.iterrows():
        print(f"  {region} x {gender} x {coverage}: {int(r['with_education'])}/{int(r['n'])} "
              f"({r['pct_education']}%)")


def main():
    print(f"Run date: {date.today().isoformat()}")
    print(f"QLever Wikidata index: {snapshot_info()}\n")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE_PATH, dtype=str, keep_default_na=False)
    if sample["qid"].duplicated().any():
        raise RuntimeError(f"{SAMPLE_PATH.name} has duplicate QIDs")
    qids = sample["qid"].tolist()

    parts = [aggregate(fetch_property(prop, qids), field, qids)
             for field, prop in PROPERTIES.items()]
    facts = pd.concat(parts, axis=1).rename_axis("qid").reset_index()
    facts.insert(1, "label", sample["label"].values)
    facts.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(facts)} people to {OUT_PATH.relative_to(ROOT)}")
    summarize(sample, facts)


if __name__ == "__main__":
    main()
