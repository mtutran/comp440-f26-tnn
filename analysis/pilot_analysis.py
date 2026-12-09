"""
pilot_analysis.py - first look at the pilot results (200 people, birth year
and citizenship), used to plan the full analysis.
Author: Nayla Trigueros Ortiz

COMP 440 Final Project, analysis of the pilot.

Inputs:  data/processed/study_sample_pilot.csv, coverage_pilot.csv and
         results/pilot_sonnet_2048/responses.csv
Outputs: results/pilot_analysis/ (accuracy tables by gender, region and
         page-view quartile, figures A-C, the merged table)

Run:  python analysis/pilot_analysis.py, from any folder.
No API calls. With only 200 people, these numbers are rough; the full run
(analysis/full_analysis.py) replaces them.

Steps (see main() at the bottom):
    load_answers       one row per question asked, with the person's coverage
    add_quartiles      page-view quartile of each person
    gender_by_region   table1_gender_by_region.csv
    accuracy_tables    accuracy_by_*.csv
    plot_*             figures A-C
    quick_models       printed only: too few people to read much into them
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# make the repository root importable, so paths.py is found when this file is run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import PROCESSED, RESULTS  # noqa: E402

# ---------------------------------------------------------------------------
# Inputs, outputs and settings
# ---------------------------------------------------------------------------

SAMPLE_CSV = PROCESSED / "study_sample_pilot.csv"
COVERAGE_CSV = PROCESSED / "coverage_pilot.csv"
RESPONSES_CSV = RESULTS / "pilot_sonnet_2048" / "responses.csv"
OUT = RESULTS / "pilot_analysis"

COVERAGE_MEASURES = ["pageviews_12m", "length_bytes", "edit_count", "n_wikipedias"]
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]     # 200 people, so quartiles rather than deciles
QUARTILE_LABEL = "page view quartile (Q1 = least viewed)"


# ---------------------------------------------------------------------------
# Loading the data
# ---------------------------------------------------------------------------

def load_answers():
    """One row per question asked, with the person's gender, region, coverage,
    0/1 correct and refused columns and z-scores of the logged coverage."""
    sample = pd.read_csv(SAMPLE_CSV)[["qid", "gender", "region"]]
    coverage = pd.read_csv(COVERAGE_CSV)[["qid", *COVERAGE_MEASURES]]
    responses = pd.read_csv(RESPONSES_CSV)[["qid", "question_type", "outcome"]]

    answers = (responses.merge(sample, on="qid", validate="m:1")
                        .merge(coverage, on="qid", validate="m:1"))
    print(len(answers), "rows,", answers.qid.nunique(), "people")

    # a refusal counts as not correct, but keep it separate so we can look at it
    answers["correct"] = (answers.outcome == "correct").astype(int)
    answers["refused"] = (answers.outcome == "refused").astype(int)

    for measure in COVERAGE_MEASURES:
        logged = np.log1p(answers[measure])
        answers["z_" + measure] = (logged - logged.mean()) / logged.std()
    return answers


def add_quartiles(answers):
    """Add each person's page-view quartile (pv_q). Returns (answers, people),
    where people has one row per person."""
    people = answers.drop_duplicates("qid").copy()
    # rank first so ties don't make uneven quartiles
    people["pv_q"] = pd.qcut(people.pageviews_12m.rank(method="first"), 4, labels=QUARTILES)
    answers = answers.merge(people[["qid", "pv_q"]], on="qid")
    return answers, people


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def gender_by_region(people):
    """Table 1: number of people by gender and region (checks the balance)."""
    table = pd.crosstab(people.gender, people.region, margins=True)
    print(table)
    table.to_csv(OUT / "table1_gender_by_region.csv")


def accuracy_tables(answers):
    """Accuracy, accuracy among answered questions and refusal rate, by
    gender, region, question type and page-view quartile."""
    answered = answers[answers.refused == 0]
    for group in ["gender", "region", "question_type", "pv_q"]:
        grouped = answers.groupby(group, observed=True)
        table = pd.DataFrame({"accuracy": grouped.correct.mean(),
                              "accuracy_answered_only": answered.groupby(group, observed=True).correct.mean(),
                              "refusal_rate": grouped.refused.mean(),
                              "n": grouped.size()}).round(3)
        print("\n", table)
        table.to_csv(OUT / f"accuracy_by_{group}.csv")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def wilson_interval(successes, n, z=1.96):
    """95% Wilson confidence interval for a proportion."""
    p = successes / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mid - half, mid + half


def share_with_errors(counts):
    """From a table with 'sum' and 'count' columns, the share correct and the
    error-bar lengths (below, above) of its Wilson interval."""
    ci = np.array([wilson_interval(k, n) for k, n in zip(counts["sum"], counts["count"])])
    share = counts["sum"] / counts["count"]
    return share, [share - ci[:, 0], ci[:, 1] - share]


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200)
    plt.close()


def plot_accuracy_by_pageviews(answers):
    """Fig A: accuracy by page-view quartile."""
    counts = answers.groupby("pv_q", observed=True).correct.agg(["sum", "count"])
    share, errors = share_with_errors(counts)
    plt.figure(figsize=(5, 4))
    plt.errorbar(range(4), share, yerr=errors, marker="o", capsize=3)
    plt.xticks(range(4), counts.index)
    plt.xlabel(QUARTILE_LABEL)
    plt.ylabel("share correct")
    plt.ylim(0, 1)
    save_figure("figA_accuracy_by_pageviews.png")


def plot_accuracy_by_gender(answers):
    """Fig B: accuracy by page-view quartile for each gender."""
    plt.figure(figsize=(6, 4))
    for gender, rows in answers.groupby("gender"):
        counts = rows.groupby("pv_q", observed=True).correct.agg(["sum", "count"])
        share, errors = share_with_errors(counts)
        plt.errorbar(range(4), share, yerr=errors, marker="o", capsize=3, label=gender)
    plt.xticks(range(4), QUARTILES)
    plt.xlabel(QUARTILE_LABEL)
    plt.ylabel("share correct")
    plt.ylim(0, 1)
    plt.legend()
    save_figure("figB_accuracy_by_gender.png")


def plot_accuracy_by_region(answers):
    """Fig C: accuracy by region, with the number of questions per region."""
    counts = answers.groupby("region").correct.agg(["sum", "count"])
    share, errors = share_with_errors(counts)
    plt.figure(figsize=(7, 4))
    plt.bar(range(len(counts)), share, yerr=errors, capsize=3)
    plt.xticks(range(len(counts)), [f"{region}\n(n={n})" for region, n in zip(counts.index, counts["count"])],
               fontsize=7)
    plt.ylabel("share correct")
    plt.ylim(0, 1)
    save_figure("figC_accuracy_by_region.png")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def quick_models(answers):
    """Print odds ratios of a few logistic regressions (standard errors
    clustered by person). 200 people is too few to read much into these;
    they were a dry run for the full analysis."""
    data = answers[answers.gender.isin(["male", "female"])]
    coverage_terms = " + ".join("z_" + measure for measure in COVERAGE_MEASURES)
    formulas = {
        "pageviews only": "correct ~ z_pageviews_12m",
        "all coverage": f"correct ~ {coverage_terms}",
        "+ gender, question type": f"correct ~ {coverage_terms} + C(gender) + C(question_type)",
        "+ region": f"correct ~ {coverage_terms} + C(gender) + C(region) + C(question_type)",
    }
    for name, formula in formulas.items():
        model = smf.logit(formula, data).fit(disp=0, cov_type="cluster", cov_kwds={"groups": data.qid})
        print(f"\n{name}  AIC={model.aic:.1f}")
        print(np.exp(model.params).round(2))


# ---------------------------------------------------------------------------

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    answers = load_answers()
    answers, people = add_quartiles(answers)

    gender_by_region(people)
    accuracy_tables(answers)

    plot_accuracy_by_pageviews(answers)
    plot_accuracy_by_gender(answers)
    plot_accuracy_by_region(answers)

    quick_models(answers)
    answers.to_csv(OUT / "merged_pilot.csv", index=False)


if __name__ == "__main__":
    main()
