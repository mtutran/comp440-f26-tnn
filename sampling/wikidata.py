"""Shared helpers for querying the Wikidata Query Service (WDQS).

Several steps ask WDQS small questions (labels, P31 values, successor states);
they all use sparql() below. sample_people.py queries QLever instead, because
WDQS timed out on large countries (see docs/qlever_verification.md).
"""

import time

import requests

WDQS_ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {
    "User-Agent": "COMP440-PopQA-Research/0.1 (Macalester College course project; "
                  "python-requests) ",
    "Accept": "application/sparql-results+json",
}
SEP = "|"   # separator for multi-valued fields in our CSVs ("Q30|Q145")


def sparql(query, retries=4):
    """Run a SPARQL query on WDQS and return the result rows ("bindings").

    Retries rate limits (429) and server errors (5xx), waiting as long as the
    server asks (Retry-After) or 5, 10, 15... seconds.
    """
    for attempt in range(retries):
        r = requests.get(WDQS_ENDPOINT, params={"query": query}, headers=HEADERS, timeout=120)
        if r.status_code == 429 or r.status_code >= 500:
            wait = int(r.headers.get("Retry-After", 5 * (attempt + 1)))
            print(f"  HTTP {r.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()["results"]["bindings"]
    r.raise_for_status()


def split(value):
    """'Q30|Q145' -> ['Q30', 'Q145']; empty or missing (NaN) -> []."""
    return [v for v in value.split(SEP) if v] if isinstance(value, str) and value else []
