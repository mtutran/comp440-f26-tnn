"""
full_analysis.py - the statistics for the full run: does accuracy track
Wikipedia coverage, and does that differ by gender and region?
Author: Nayla Trigueros Ortiz

COMP 440 Final Project, step 12 (analysis of the full run).

Inputs:  the full sample and its coverage (data/processed/study_sample_full.csv,
         coverage_full.csv) and the graded answers to all three questions
         (results/full_sonnet_2048/responses.csv,
          results/full_occupation/occu_responses.csv)
Outputs: results/full_analysis/
    accuracy_by_*.csv        share correct and share "unknown" by question,
                             gender, region and page-view decile
    coefficients_M0..M3.csv  logistic regressions of "correct" on coverage
                             (page views, article length, edits, languages),
                             gender and region; model_comparison.csv compares them
    robustness.csv           the main model refit with one thing changed
                             (strict grading, +-1 year, one question at a time...)
    adjusted_accuracy.csv    predicted accuracy per region and gender with
                             coverage held the same, with bootstrap 95% CIs
    fig1..fig7 *.png         the figures; merged_full.csv, the merged table

Run:  python analysis/full_analysis.py  (or: make analysis), from any folder.
No API calls; takes about a minute.

Steps (see main() at the bottom):
    load_people        one row per person: coverage z-scores, gender, region
    load_answers       one row per question asked, with the person's columns
    accuracy_tables    accuracy_by_*.csv
    fit_models         models M0-M3, model_comparison.csv, coefficients_*.csv
    robustness_checks  robustness.csv
    adjusted_accuracy  adjusted_accuracy.csv
    plot_*             fig1..fig7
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

SAMPLE_CSV = PROCESSED / "study_sample_full.csv"
COVERAGE_CSV = PROCESSED / "coverage_full.csv"
BIRTH_AND_CITIZENSHIP_CSV = RESULTS / "full_sonnet_2048" / "responses.csv"
OCCUPATION_CSV = RESULTS / "full_occupation" / "occu_responses.csv"
OUT = RESULTS / "full_analysis"

# z-score column -> the raw coverage measure it is computed from
COVERAGE_MEASURES = {
    "z_pv": "pageviews_12m",
    "z_len": "length_bytes",
    "z_edit": "edit_count",
    "z_lang": "n_wikipedias",
}

# pieces of the model formulas; Europe and birth_year are the reference groups
QUESTION_TERM = "C(question_type, Treatment('birth_year'))"
REGION_TERM = "C(region, Treatment('Europe'))"
COVERAGE_TERMS = " + ".join(COVERAGE_MEASURES)
MAIN_MODEL = COVERAGE_TERMS + " + female + " + REGION_TERM + " + " + QUESTION_TERM

QUESTION_TYPES = ["birth_year", "citizenship", "occupation"]
REGIONS = ["Africa", "Asia", "Latin America & Caribbean", "Oceania", "Europe", "Northern America"]
N_BOOTSTRAP = 200          # resamples of people for the adjusted-accuracy CIs
BOOTSTRAP_SEED = 1
DECILE_LABEL = "page view decile (1 = least viewed)"


# ---------------------------------------------------------------------------
# Loading the data
# ---------------------------------------------------------------------------

def load_people():
    """One row per person: gender, region, coverage and the standardized
    (z-scored) log coverage measures used in the models."""
    sample = pd.read_csv(SAMPLE_CSV)[["qid", "gender", "region", "global_south", "citizenship_qids"]]
    coverage = pd.read_csv(COVERAGE_CSV)[["qid", *COVERAGE_MEASURES.values()]]
    people = sample.merge(coverage, on="qid")

    for z_col, raw_col in COVERAGE_MEASURES.items():
        logged = np.log1p(people[raw_col])
        people[z_col] = (logged - logged.mean()) / logged.std()

    people["female"] = (people.gender == "female").astype(int)
    people["multi_cit"] = people.citizenship_qids.str.contains("|", regex=False)
    # rank first so ties don't make uneven deciles
    people["decile"] = pd.qcut(people.pageviews_12m.rank(method="first"), 10, labels=range(1, 11)).astype(int)
    return people


def load_answers(people):
    """One row per question asked, with the person's columns and 0/1 outcome
    columns: correct, correct_strict, refused and correct_pm1 (birth year
    within one year counts as correct)."""
    cols = ["qid", "question_type", "gold", "parsed", "outcome", "outcome_strict"]
    responses = pd.concat([pd.read_csv(BIRTH_AND_CITIZENSHIP_CSV)[cols], pd.read_csv(OCCUPATION_CSV)[cols]])
    answers = responses.merge(people.drop(columns="citizenship_qids"), on="qid")
    print(len(answers), "rows,", answers.qid.nunique(), "people")

    # a refusal ("unknown") counts as not correct, but we keep a refused column too
    answers["correct"] = (answers.outcome == "correct").astype(int)
    answers["correct_strict"] = (answers.outcome_strict == "correct").astype(int)
    answers["refused"] = (answers.outcome == "refused").astype(int)

    guessed_year = pd.to_numeric(answers.parsed, errors="coerce")
    real_year = pd.to_numeric(answers.gold.str[:4], errors="coerce")
    within_one_year = (answers.question_type == "birth_year") & ((guessed_year - real_year).abs() <= 1)
    answers["correct_pm1"] = ((answers.correct == 1) | within_one_year).astype(int)
    return answers


def answered_only(answers):
    """The questions the model actually answered (not "unknown")."""
    return answers[answers.refused == 0]


# ---------------------------------------------------------------------------
# Accuracy tables
# ---------------------------------------------------------------------------

def accuracy_tables(answers):
    """Accuracy, accuracy among answered questions and refusal rate, by
    question type, gender, region and page-view decile."""
    answered = answered_only(answers)
    for group in ["question_type", "gender", "region", "decile"]:
        table = pd.DataFrame({"accuracy": answers.groupby(group).correct.mean(),
                              "accuracy_answered_only": answered.groupby(group).correct.mean(),
                              "refusal_rate": answers.groupby(group).refused.mean(),
                              "n": answers.groupby(group).size()}).round(3)
        print("\n", table)
        table.to_csv(OUT / f"accuracy_by_{group}.csv")


# ---------------------------------------------------------------------------
# Regression models
# ---------------------------------------------------------------------------

def fit_logit(rhs, data, outcome="correct"):
    """Logistic regression of outcome on rhs, with standard errors clustered by
    person (each person answers up to three questions)."""
    return smf.logit(outcome + " ~ " + rhs, data).fit(disp=0, cov_type="cluster",
                                                      cov_kwds={"groups": data.qid})


def odds_ratio_table(model):
    """Odds ratios, 95% CIs and p-values, with readable term names."""
    ci = np.exp(model.conf_int())
    table = pd.DataFrame({"odds_ratio": np.exp(model.params), "ci_low": ci[0], "ci_high": ci[1],
                          "p": model.pvalues})
    table.index = [term.replace(REGION_TERM + "[T.", "").replace(QUESTION_TERM + "[T.", "").replace("]", "")
                   for term in table.index]
    return table.round(3)


def fit_models(answers):
    """Fit models M0-M3, save their comparison and coefficients, and test
    whether the page-view slope differs by gender or region. Returns the
    models by name."""
    models = {
        "M0": fit_logit("z_pv + " + QUESTION_TERM, answers),
        "M1": fit_logit(COVERAGE_TERMS + " + " + QUESTION_TERM, answers),
        "M2": fit_logit(MAIN_MODEL, answers),
        "M3": fit_logit(MAIN_MODEL + " + female:z_pv + " + REGION_TERM + ":z_pv", answers),
    }
    descriptions = ["M0 page views only", "M1 all coverage", "M2 + gender, region", "M3 + page view interactions"]

    comparison = pd.DataFrame({"aic": [m.aic for m in models.values()],
                               "bic": [m.bic for m in models.values()]}, index=descriptions).round(1)
    print("\n", comparison)
    comparison.to_csv(OUT / "model_comparison.csv")

    for name, model in models.items():
        table = odds_ratio_table(model)
        table.to_csv(OUT / f"coefficients_{name}.csv")
        print("\n", name, "\n", table.drop("Intercept"))

    # joint Wald test on the interaction terms of M3
    m3 = models["M3"]
    terms = list(m3.params.index)
    for label, key in [("gender x page views", "female:"), ("region x page views", "region")]:
        rows = [i for i, term in enumerate(terms) if ":" in term and key in term]
        test = m3.wald_test(np.eye(len(terms))[rows], scalar=True)
        print("\n", label, "chi2 =", round(float(test.statistic), 2), "p =", round(float(test.pvalue), 4))
    return models


def robustness_checks(answers):
    """Refit the main model with one thing changed at a time and collect the
    odds ratios; the 'check' column names the change."""
    answered = answered_only(answers)
    no_region_model = COVERAGE_TERMS + " + female + " + REGION_TERM
    checks = [
        # (check, right-hand side, data, outcome)
        ("main", MAIN_MODEL, answers, "correct"),
        ("strict grading", MAIN_MODEL, answers, "correct_strict"),
        ("birth year +-1", MAIN_MODEL, answers, "correct_pm1"),
        ("answered only", MAIN_MODEL, answered, "correct"),
        ("one citizenship only", MAIN_MODEL, answers[~answers.multi_cit], "correct"),
        ("north/south grouping", COVERAGE_TERMS + " + female + global_south + " + QUESTION_TERM, answers, "correct"),
        ("birth year only", no_region_model, answers[answers.question_type == "birth_year"], "correct"),
        ("citizenship only", no_region_model, answers[answers.question_type == "citizenship"], "correct"),
        ("occupation only", no_region_model, answers[answers.question_type == "occupation"], "correct"),
        ("refusal as outcome", MAIN_MODEL, answers, "refused"),
    ]
    tables = []
    for check, rhs, data, outcome in checks:
        table = odds_ratio_table(fit_logit(rhs, data, outcome))
        table["check"] = check
        tables.append(table.drop("Intercept"))
    robustness = pd.concat(tables)
    robustness.to_csv(OUT / "robustness.csv")

    for term in ["female", "z_pv"]:
        print("\n", term)
        print(robustness.loc[term].set_index("check")[["odds_ratio", "ci_low", "ci_high"]])
    return robustness


# ---------------------------------------------------------------------------
# Adjusted accuracy
# ---------------------------------------------------------------------------

def predicted_accuracy(answers):
    """Predicted share correct if the whole sample were from each region (or
    each gender), keeping everyone's coverage and question type the same."""
    model = smf.logit("correct ~ " + MAIN_MODEL, answers).fit(disp=0)
    result = {region: model.predict(answers.assign(region=region)).mean() for region in REGIONS}
    result["women"] = model.predict(answers.assign(female=1)).mean()
    result["men"] = model.predict(answers.assign(female=0)).mean()
    return pd.Series(result)


def adjusted_accuracy(answers):
    """Adjusted accuracy with 95% CIs from resampling people (all of a
    person's questions stay together)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    by_person = answers.set_index("qid")
    people = answers.qid.unique()
    resamples = pd.DataFrame([predicted_accuracy(by_person.loc[rng.choice(people, len(people))])
                              for _ in range(N_BOOTSTRAP)])
    adjusted = pd.DataFrame({"adjusted_accuracy": predicted_accuracy(answers),
                             "ci_low": resamples.quantile(0.025),
                             "ci_high": resamples.quantile(0.975)}).round(3)
    print("\n", adjusted)
    adjusted.to_csv(OUT / "adjusted_accuracy.csv")
    return adjusted


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def wilson_interval(successes, n):
    """95% Wilson confidence interval for a proportion."""
    z = 1.96
    p = successes / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mid - half, mid + half


def share_with_errors(counts):
    """From a table with 'sum' and 'count' columns, the share correct and the
    error-bar lengths (below, above) of its Wilson interval."""
    share = counts["sum"] / counts["count"]
    ci = np.array([wilson_interval(s, n) for s, n in zip(counts["sum"], counts["count"])])
    return share, [share - ci[:, 0], ci[:, 1] - share]


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200)
    plt.close()


def plot_accuracy_by_pageviews(answers):
    """Fig 1: accuracy by page-view decile, overall (with CIs) and per question."""
    plt.figure(figsize=(6.5, 4.2))
    counts = answers.groupby("decile").correct.agg(["sum", "count"])
    share, errors = share_with_errors(counts)
    plt.errorbar(counts.index, share, yerr=errors, color="black", marker="o", capsize=2, lw=2,
                 label="all questions")
    for question, rows in answers.groupby("question_type"):
        plt.plot(range(1, 11), rows.groupby("decile").correct.mean(), marker=".", label=question)
    plt.xticks(range(1, 11))
    plt.xlabel(DECILE_LABEL)
    plt.ylabel("share correct")
    plt.ylim(0, 1)
    plt.legend(fontsize=8)
    save_figure("fig1_accuracy_by_pageviews.png")


def plot_accuracy_by_gender(answers):
    """Fig 2: accuracy by page-view decile for women and men."""
    plt.figure(figsize=(6.5, 4.2))
    x_offset = {"female": -0.08, "male": 0.08}   # so the error bars don't overlap
    for gender, rows in answers.groupby("gender"):
        counts = rows.groupby("decile").correct.agg(["sum", "count"])
        share, errors = share_with_errors(counts)
        plt.errorbar(counts.index + x_offset[gender], share, yerr=errors, marker="o", capsize=2, label=gender)
    plt.xticks(range(1, 11))
    plt.xlabel(DECILE_LABEL)
    plt.ylabel("share correct")
    plt.ylim(0, 1)
    plt.legend()
    save_figure("fig2_accuracy_by_gender.png")


def plot_accuracy_by_region(answers):
    """Fig 3: accuracy by region, one bar per question type."""
    plt.figure(figsize=(9, 4.2))
    bar_width = 0.27
    for i, question in enumerate(QUESTION_TYPES):
        rows = answers[answers.question_type == question]
        counts = rows.groupby("region").correct.agg(["sum", "count"]).loc[REGIONS]
        share, errors = share_with_errors(counts)
        plt.bar(np.arange(len(REGIONS)) + (i - 1) * bar_width, share, bar_width, yerr=errors, capsize=2,
                label=question)
    plt.xticks(range(len(REGIONS)), [r.replace(" & ", " &\n") for r in REGIONS], fontsize=8)
    plt.ylabel("share correct")
    plt.ylim(0, 1)
    plt.legend(fontsize=8)
    save_figure("fig3_accuracy_by_region.png")


def plot_region_odds_ratios(main_model):
    """Fig 4: odds ratios for each region compared to Europe, from model M2."""
    other_regions = [r for r in REGIONS if r != "Europe"]
    table = odds_ratio_table(main_model).loc[other_regions].iloc[::-1]
    plt.figure(figsize=(6, 4.5))
    plt.errorbar(table.odds_ratio, range(len(table)),
                 xerr=[table.odds_ratio - table.ci_low, table.ci_high - table.odds_ratio], fmt="o", capsize=3)
    plt.axvline(1, color="gray", ls="--")
    plt.yticks(range(len(table)), table.index)
    plt.xlabel("odds ratio (95% CI), regions compared to Europe")
    save_figure("fig4_model_odds_ratios.png")


def plot_robustness(robustness):
    """Fig 5: the gender and page-view odds ratios across the robustness checks."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, term, title in [(axes[0], "female", "women vs men"), (axes[1], "z_pv", "page views (per 1 sd)")]:
        table = robustness.loc[term].set_index("check").drop("refusal as outcome").iloc[::-1]
        ax.errorbar(table.odds_ratio, range(len(table)),
                    xerr=[table.odds_ratio - table.ci_low, table.ci_high - table.odds_ratio], fmt="o", capsize=3)
        ax.axvline(1, color="gray", ls="--")
        ax.set_yticks(range(len(table)))
        ax.set_yticklabels(table.index, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("odds ratio (95% CI)")
    save_figure("fig5_robustness.png")


def plot_refusals_by_pageviews(answers):
    """Fig 6: how often the model says "unknown", by page-view decile."""
    plt.figure(figsize=(6.5, 4.2))
    for question, rows in answers.groupby("question_type"):
        plt.plot(range(1, 11), rows.groupby("decile").refused.mean(), marker="o", label=question)
    plt.xticks(range(1, 11))
    plt.xlabel(DECILE_LABEL)
    plt.ylabel("share refused")
    plt.legend(fontsize=8)
    save_figure("fig6_refusals_by_pageviews.png")


def plot_adjusted_accuracy(adjusted):
    """Fig 7: adjusted accuracy by region and gender, with bootstrap CIs."""
    plt.figure(figsize=(6.5, 4.2))
    table = adjusted.loc[REGIONS + ["women", "men"]].iloc[::-1]
    plt.errorbar(table.adjusted_accuracy, range(len(table)),
                 xerr=[table.adjusted_accuracy - table.ci_low, table.ci_high - table.adjusted_accuracy],
                 fmt="o", capsize=3)
    plt.yticks(range(len(table)), table.index)
    plt.axhline(1.5, color="lightgray")   # separates the genders from the regions
    plt.xlabel("adjusted share correct (95% CI)")
    save_figure("fig7_adjusted_accuracy.png")


# ---------------------------------------------------------------------------

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    people = load_people()
    answers = load_answers(people)

    accuracy_tables(answers)
    models = fit_models(answers)
    robustness = robustness_checks(answers)
    adjusted = adjusted_accuracy(answers)

    plot_accuracy_by_pageviews(answers)
    plot_accuracy_by_gender(answers)
    plot_accuracy_by_region(answers)
    plot_region_odds_ratios(models["M2"])
    plot_robustness(robustness)
    plot_refusals_by_pageviews(answers)
    plot_adjusted_accuracy(adjusted)

    answers.to_csv(OUT / "merged_full.csv", index=False)


if __name__ == "__main__":
    main()
