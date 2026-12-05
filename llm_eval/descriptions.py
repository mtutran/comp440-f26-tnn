"""
descriptions.py - removes answer giveaways from Wikidata descriptions.
Author: Nadezhda Dominguez Salinas, AI Assistant (Claude Code)

COMP 440 Final Project used by templates.py.

Why we need this:
    We add each person's Wikidata description to the question so the model
    knows who we mean. But descriptions often contain the answer, e.g.
    "Polish-French physicist and chemist (1867-1934)" has both Marie Curie's
    citizenship and her birth year. If we left that in, the model could just
    copy the answer, and accuracy would look too high. It would also be
    uneven, because well-known people tend to have more detailed
    descriptions, which messes up the coverage comparison we're testing.

What it does:
    Each question type gets its own cleaned description:
        citizenship -> remove country names and nationality words
            "Polish-French physicist and chemist" -> "physicist and chemist"
        birth_year  -> remove years, date ranges, centuries and decades
            "physicist (1867-1934)" -> "physicist"
        occupation  -> remove occupation words (every occupation name and
            alternative name on Wikidata, from occupation_names.csv)
            "Ecuadorian footballer" -> "Ecuadorian"
    Everything else is kept so the person can still be identified.

Limitations (for our write-up):
    - Cities and institutions can still hint at a country ("mayor of Chicago").
    - Job titles can still hint at an era.
    - For occupation, words that aren't occupation names can still hint at
      one ("member of the Kenyan parliament", "Olympic gold medalist"), and
      occupation words missing from occupation_names.csv are not removed.
    - Rare nationality words are only caught if they're in the country list,
      so for the real run we should load the full Wikidata list with
      llm_eval/fetch_country_aliases.py.
"""

from __future__ import annotations

import re

from .countries import BUILTIN_ALIASES, BUILTIN_HISTORICAL

# Wikidata uses several kinds of dashes (-, en dash, em dash...), so this
# matches a normal hyphen plus the Unicode dash characters U+2010 to U+2015.
DASH = r"[-\u2010-\u2015]"

# Nationality words that aren't in the country list in countries.py:
# adjectives for historical states, and prefixes like "Franco-" in
# "Franco-British" or "Sino-" in "Sino-Japanese".
EXTRA_TERMS = [
    "Soviet", "Prussian", "Ottoman", "Yugoslav", "Yugoslavian", "Czechoslovak",
    "Czechoslovakian", "Austro-Hungarian", "Austria-Hungary", "Byzantine",
    "Rhodesian", "Siamese", "Ceylonese", "Bohemian", "Bavarian", "Venetian",
    "Franco", "Anglo", "Sino", "Russo", "Austro", "Italo", "Hispano", "Luso",
    "Greco", "Indo",
]

# Occupation names of 3 letters that are removed. Other 3-letter names on
# Wikidata are mostly everyday words ("man", "kid", "fan", "act") or
# abbreviations, so they are left alone.
SHORT_JOBS = {"spy", "vet", "cop", "nun", "sgt", "pvt", "ump", "cox"}

# Endings that go with a nationality word and should be removed with it,
# e.g. "German-born" or "London-based"
_NAT_SUFFIX = rf"(?:{DASH}born|{DASH}based|{DASH}descended)?"


class DescriptionCleaner:
    """
    Cleans descriptions for each question type.

    When it's created, it builds one big regex out of every country name,
    alias and nationality word we know about, so removing them is a single
    regex substitution.

    Arguments:
        resolver: optional CountryResolver from countries.py. If it was loaded
            with the full Wikidata alias list, those names get removed too.
        occupation_terms: occupation names to remove for the occupation
            question (see load_occupation_terms). Needed for that question.
    """

    def __init__(self, resolver=None, occupation_terms=None):
        # collect every country word: names, aliases, demonyms, historical states
        terms = set()
        for canon, aliases in BUILTIN_ALIASES.items():
            terms.add(canon)
            terms.update(aliases)
        terms.update(BUILTIN_HISTORICAL)
        terms.update(EXTRA_TERMS)
        if resolver is not None:
            terms.update(resolver.all_names())

        # Short all-caps forms (US, UK, PRC) are matched case-sensitively so
        # the normal word "us" doesn't get removed. Everything else ignores case.
        acronyms = sorted({t for t in terms if t.isupper() and len(t) <= 4},
                          key=len, reverse=True)
        words = sorted({t for t in terms if t not in acronyms and len(t) >= 3},
                       key=len, reverse=True)

        # Longest names go first in the regex so "South Africa" is matched
        # before "Africa" could be. The lookarounds make sure we only match
        # whole words ("Indian" shouldn't match inside "Indiana").
        alt = "|".join(re.escape(w) for w in words)
        self._country_re = re.compile(
            rf"(?<![\w])(?:{alt}){_NAT_SUFFIX}(?![\w])", re.IGNORECASE)
        self._acronym_re = re.compile(
            rf"(?<![\w.])(?:{'|'.join(re.escape(a) for a in acronyms)})(?![\w])")

        # Occupation names, looked up word by word in for_occupation. Country
        # words are kept out ("American" is not a job), and so are names under
        # 4 letters except a few real jobs (SHORT_JOBS).
        self._occupation_names = None
        self._occupation_acronyms = set()
        if occupation_terms:
            from .occupations import fold
            names, acr = set(), set()
            for t in (t.strip() for t in occupation_terms if t and t.strip()):
                if t.isupper() and len(t) <= 5:
                    acr.add(t)                       # "MP", "CEO": exact case only
                elif (len(fold(t)) >= 4 or fold(t) in SHORT_JOBS) \
                        and not self._country_re.fullmatch(t):
                    names.add(fold(t))
            names.discard("")
            self._occupation_names, self._occupation_acronyms = names, acr

    def for_citizenship(self, desc):
        """
        Removes country names and nationality words.
        "Polish-French physicist and chemist" -> "physicist and chemist"
        """
        s = self._country_re.sub(" ", desc)
        s = self._acronym_re.sub(" ", s)
        return _tidy(s)

    def for_birth_year(self, desc):
        """
        Removes years and dates.
        "Polish-French physicist and chemist (1867-1934)"
            -> "Polish-French physicist and chemist"
        """
        s = desc
        # y matches a year with an optional era, e.g. "1952", "384 BC"
        y = r"\d{1,4}(?:\s*(?:BCE|BC|CE|AD))?"

        # brackets with a year inside: "(1867-1934)", "(born 1952)"
        s = re.sub(r"\([^()]*\d{3,4}[^()]*\)", " ", s)
        # brackets with a BC year: "(c. 384 BC)"
        s = re.sub(r"\(\s*(?:born|b\.|c\.|circa|fl\.)?[^()]*\b\d{1,4}\s*(?:BCE|BC)\b[^()]*\)",
                   " ", s, flags=re.IGNORECASE)

        # centuries: "19th-century", "19th century"
        s = re.sub(rf"\b\d{{1,2}}(?:st|nd|rd|th){DASH}?\s*century\b", " ", s,
                   flags=re.IGNORECASE)
        # decades: "1960s"
        s = re.sub(r"\b\d{3,4}s\b", " ", s)

        # ranges: "from 1994 to 1999", "between 1990 and 2000", "1994-1999"
        s = re.sub(rf"\bfrom\s+{y}\s+(?:to|until|till)\s+{y}\b", " ", s, flags=re.IGNORECASE)
        s = re.sub(rf"\bbetween\s+{y}\s+and\s+{y}\b", " ", s, flags=re.IGNORECASE)
        s = re.sub(rf"\b{y}\s*{DASH}\s*{y}\b", " ", s, flags=re.IGNORECASE)

        # a word followed by a year: "born 1952", "since 2001", "in 1988"
        s = re.sub(rf"\b(?:born|b\.|since|in|from|until|after|before|circa|c\.)\s+{y}\b",
                   " ", s, flags=re.IGNORECASE)

        # anything left over: a BC year, or any 3-4 digit number on its own
        s = re.sub(r"\b\d{1,4}\s*(?:BCE|BC)\b", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"(?<![\w.])\d{3,4}(?![\w.])", " ", s)
        return _tidy(s)

    def for_occupation(self, desc):
        """
        Removes occupation words: every name and alternative name of an
        occupation on Wikidata, with plurals and female forms.
        "Polish-French physicist and chemist (1867-1934)"
            -> "Polish-French (1867-1934)"
        Looks at every run of up to 6 words (joined by spaces or hyphens),
        longest first, so "rugby union player" goes as a whole.
        """
        if self._occupation_names is None:
            raise ValueError("no occupation terms loaded; pass occupation_terms= "
                             "(see load_occupation_terms)")
        from .occupations import fold
        words = list(re.finditer(r"[\w']+", desc))
        drop, i = [], 0
        while i < len(words):
            for n in range(min(6, len(words) - i), 0, -1):
                gaps = [desc[words[k].end():words[k + 1].start()] for k in range(i, i + n - 1)]
                if any(not re.fullmatch(rf"\s*{DASH}?\s*", g) or not g for g in gaps):
                    continue
                text = desc[words[i].start():words[i + n - 1].end()]
                key = fold(text)
                if (text in self._occupation_acronyms or key in self._occupation_names
                        or (key.endswith("s") and key[:-1] in self._occupation_names)
                        or (key.endswith("es") and key[:-2] in self._occupation_names)
                        or (text.endswith("s") and text[:-1] in self._occupation_acronyms)):
                    drop.append((words[i].start(), words[i + n - 1].end()))
                    i += n
                    break
            else:
                i += 1
        s = desc
        for start, end in reversed(drop):
            s = s[:start] + " " + s[end:]
        s = _tidy(s)
        # a small word left before brackets: "Polish-French and (1867-1934)"
        s = re.sub(r"\s+(?:and|or|of|in|for|the|a|an)\s*(?=\()", " ", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+,", ",", s)
        # a small word left at the start: "and, (1901-1966)" -> "(1901-1966)"
        s = re.sub(r"^(?:and|or|of|the)\b[\s,;]*", "", s.strip(" ,;"), flags=re.IGNORECASE)
        return s.strip(" ,;")

    def clean(self, question_type, desc):
        """
        Picks the right cleaning for the question type. This is the function
        templates.py calls. Returns None if nothing is left after cleaning
        (e.g. a description that was just "American").
        """
        if not desc:
            return desc
        if question_type == "citizenship":
            out = self.for_citizenship(desc)
        elif question_type == "birth_year":
            out = self.for_birth_year(desc)
        elif question_type == "occupation":
            out = self.for_occupation(desc)
        else:
            out = desc
        return out or None


def load_occupation_terms(path):
    """Reads the occupation names to remove: occupation_names.csv (column "name",
    made by occupations.py)."""
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return [row["name"] for row in csv.DictReader(f)]


def _tidy(s):
    """
    Fixes the grammar left behind after removing words, e.g.
    "President of South Africa from 1994" -> "President of  from 1994"
    -> "President from 1994".

    Runs 3 times because fixing one thing can leave something else to fix
    (removing a comma can leave a dangling "and").
    """
    for _ in range(3):
        # leftover dashes: "Polish-French" -> " - " -> " "
        s = re.sub(rf"\s*{DASH}\s*(?={DASH}|\s|$|[,;)])", " ", s)
        s = re.sub(rf"(?:(?<=\s)|^){DASH}\s*", " ", s)
        # empty brackets: "( )" or "(, )"
        s = re.sub(r"\(\s*[,;\-–]*\s*\)", " ", s)
        # spaces before punctuation: "physicist ," -> "physicist,"
        s = re.sub(r"\s+([,;)])", r"\1", s)
        # commas with nothing after them
        s = re.sub(r"([,;])\s*(?=[,;)]|$)", "", s)
        s = re.sub(r"\(\s+", "(", s)
        # dangling small words: "President of from" -> "President from"
        s = re.sub(r"\b(?:of|in|from|for|and|or|to|the)\s+(?=(?:from|to|in|and|of|since|"
                   r"between|until)\b|[,;)]|$)", "", s, flags=re.IGNORECASE)
        # small words left at the start or end: "and chess player" -> "chess player"
        s = re.sub(r"^\s*(?:and|or|of|in|from|the|born|,|;)\s+", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+(?:and|or|of|in|from|the|to)\s*$", "", s, flags=re.IGNORECASE)
        # extra spaces
        s = re.sub(r"\s{2,}", " ", s).strip(" ,;")
    return s