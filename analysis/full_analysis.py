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

Run from the repository root:  python analysis/full_analysis.py  (or: make analysis)
No API calls; takes about a minute.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

sample_f = "data/processed/study_sample_full.csv"
cov_f = "data/processed/coverage_full.csv"
resp_f = "results/full_sonnet_2048/responses.csv"
occ_f = "results/full_occupation/occu_responses.csv"

out = "results/full_analysis"
os.makedirs(out, exist_ok=True)

sample = pd.read_csv(sample_f)[["qid", "gender", "region", "global_south", "citizenship_qids"]]
cov = pd.read_csv(cov_f)[["qid", "pageviews_12m", "length_bytes", "edit_count", "n_wikipedias"]]
cols = ["qid", "question_type", "gold", "parsed", "outcome", "outcome_strict"]
resp = pd.concat([pd.read_csv(resp_f)[cols], pd.read_csv(occ_f)[cols]])

# one row per person, z scores of the logged coverage numbers
ppl = sample.merge(cov, on="qid")
ppl["z_pv"] = np.log1p(ppl.pageviews_12m)
ppl["z_len"] = np.log1p(ppl.length_bytes)
ppl["z_edit"] = np.log1p(ppl.edit_count)
ppl["z_lang"] = np.log1p(ppl.n_wikipedias)
for c in ["z_pv", "z_len", "z_edit", "z_lang"]:
    ppl[c] = (ppl[c] - ppl[c].mean()) / ppl[c].std()
ppl["female"] = (ppl.gender == "female").astype(int)
ppl["multi_cit"] = ppl.citizenship_qids.str.contains("|", regex=False)
ppl["decile"] = pd.qcut(ppl.pageviews_12m.rank(method="first"), 10, labels=range(1, 11)).astype(int)

df = resp.merge(ppl.drop(columns="citizenship_qids"), on="qid")
print(len(df), "rows,", df.qid.nunique(), "people")

# refused counts as not correct, but we keep a refused column too
df["correct"] = (df.outcome == "correct").astype(int)
df["correct_strict"] = (df.outcome_strict == "correct").astype(int)
df["refused"] = (df.outcome == "refused").astype(int)

# birth year within 1 year of the real one
guess = pd.to_numeric(df.parsed, errors="coerce")
real = pd.to_numeric(df.gold.str[:4], errors="coerce")
close = (df.question_type == "birth_year") & ((guess - real).abs() <= 1)
df["correct_pm1"] = ((df.correct == 1) | close).astype(int)

# accuracy tables
answered = df[df.refused == 0]
for by in ["question_type", "gender", "region", "decile"]:
    t = pd.DataFrame({"accuracy": df.groupby(by).correct.mean(),
                      "accuracy_answered_only": answered.groupby(by).correct.mean(),
                      "refusal_rate": df.groupby(by).refused.mean(),
                      "n": df.groupby(by).size()}).round(3)
    print("\n", t)
    t.to_csv(f"{out}/accuracy_by_{by}.csv")

# models. europe and birth_year are the reference groups
qt = "C(question_type, Treatment('birth_year'))"
rg = "C(region, Treatment('Europe'))"
cov4 = "z_pv + z_len + z_edit + z_lang"


def fit(rhs, d, y="correct"):
    return smf.logit(y + " ~ " + rhs, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.qid})


def table(m):
    ci = np.exp(m.conf_int())
    t = pd.DataFrame({"odds_ratio": np.exp(m.params), "ci_low": ci[0], "ci_high": ci[1], "p": m.pvalues})
    t.index = [i.replace("C(region, Treatment('Europe'))[T.", "")
                .replace("C(question_type, Treatment('birth_year'))[T.", "").replace("]", "") for i in t.index]
    return t.round(3)


m0 = fit("z_pv + " + qt, df)
m1 = fit(cov4 + " + " + qt, df)
m2 = fit(cov4 + " + female + " + rg + " + " + qt, df)
m3 = fit(cov4 + " + female + " + rg + " + " + qt + " + female:z_pv + " + rg + ":z_pv", df)

comp = pd.DataFrame({"aic": [m0.aic, m1.aic, m2.aic, m3.aic], "bic": [m0.bic, m1.bic, m2.bic, m3.bic]},
                    index=["M0 page views only", "M1 all coverage", "M2 + gender, region", "M3 + page view interactions"]).round(1)
print("\n", comp)
comp.to_csv(f"{out}/model_comparison.csv")
for name, m in [("M0", m0), ("M1", m1), ("M2", m2), ("M3", m3)]:
    t = table(m)
    t.to_csv(f"{out}/coefficients_{name}.csv")
    print("\n", name, "\n", t.drop("Intercept"))

# do the page view slopes differ by gender or region? joint test on the interaction terms
names = list(m3.params.index)
for label, key in [("gender x page views", "female:"), ("region x page views", "region")]:
    rows = [i for i, n in enumerate(names) if ":" in n and key in n]
    w = m3.wald_test(np.eye(len(names))[rows], scalar=True)
    print("\n", label, "chi2 =", round(float(w.statistic), 2), "p =", round(float(w.pvalue), 4))

# robustness: rerun the model with something changed and keep the coefficients
rob = []


def run(name, rhs, d, y="correct"):
    t = table(fit(rhs, d, y))
    t["check"] = name
    rob.append(t.drop("Intercept"))


base = cov4 + " + female + " + rg + " + " + qt
run("main", base, df)
run("strict grading", base, df, "correct_strict")
run("birth year +-1", base, df, "correct_pm1")
run("answered only", base, answered)
run("one citizenship only", base, df[~df.multi_cit])
run("north/south grouping", cov4 + " + female + global_south + " + qt, df)
run("birth year only", cov4 + " + female + " + rg, df[df.question_type == "birth_year"])
run("citizenship only", cov4 + " + female + " + rg, df[df.question_type == "citizenship"])
run("occupation only", cov4 + " + female + " + rg, df[df.question_type == "occupation"])
run("refusal as outcome", base, df, "refused")
rob = pd.concat(rob)
rob.to_csv(f"{out}/robustness.csv")
for term in ["female", "z_pv"]:
    print("\n", term)
    print(rob.loc[term].set_index("check")[["odds_ratio", "ci_low", "ci_high"]])


def wilson(k, n):
    z = 1.96
    p = k / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mid - half, mid + half


# adjusted accuracy: predicted share correct if the whole sample were from each region
# (or each gender), keeping everyone's coverage and question type the same
order = ["Africa", "Asia", "Latin America & Caribbean", "Oceania", "Europe", "Northern America"]


def adjusted(d):
    m = smf.logit("correct ~ " + base, d).fit(disp=0)
    res = {r: m.predict(d.assign(region=r)).mean() for r in order}
    res["women"] = m.predict(d.assign(female=1)).mean()
    res["men"] = m.predict(d.assign(female=0)).mean()
    return pd.Series(res)


# confidence intervals from resampling people (200 times)
rng = np.random.default_rng(1)
by_person = df.set_index("qid")
people = df.qid.unique()
boot = pd.DataFrame([adjusted(by_person.loc[rng.choice(people, len(people))]) for i in range(200)])
adj = pd.DataFrame({"adjusted_accuracy": adjusted(df), "ci_low": boot.quantile(0.025),
                    "ci_high": boot.quantile(0.975)}).round(3)
print("\n", adj)
adj.to_csv(f"{out}/adjusted_accuracy.csv")

# fig 1: accuracy by page view decile
plt.figure(figsize=(6.5, 4.2))
g = df.groupby("decile").correct.agg(["sum", "count"])
acc = g["sum"] / g["count"]
ci = np.array([wilson(s, n) for s, n in zip(g["sum"], g["count"])])
plt.errorbar(g.index, acc, yerr=[acc - ci[:, 0], ci[:, 1] - acc], color="black", marker="o", capsize=2, lw=2, label="all questions")
for q, d in df.groupby("question_type"):
    plt.plot(range(1, 11), d.groupby("decile").correct.mean(), marker=".", label=q)
plt.xticks(range(1, 11))
plt.xlabel("page view decile (1 = least viewed)")
plt.ylabel("share correct")
plt.ylim(0, 1)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{out}/fig1_accuracy_by_pageviews.png", dpi=200)
plt.close()

# fig 2: same by gender
plt.figure(figsize=(6.5, 4.2))
shift = {"female": -0.08, "male": 0.08}
for gender, d in df.groupby("gender"):
    g = d.groupby("decile").correct.agg(["sum", "count"])
    acc = g["sum"] / g["count"]
    ci = np.array([wilson(s, n) for s, n in zip(g["sum"], g["count"])])
    plt.errorbar(g.index + shift[gender], acc, yerr=[acc - ci[:, 0], ci[:, 1] - acc], marker="o", capsize=2, label=gender)
plt.xticks(range(1, 11))
plt.xlabel("page view decile (1 = least viewed)")
plt.ylabel("share correct")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig(f"{out}/fig2_accuracy_by_gender.png", dpi=200)
plt.close()

# fig 3: accuracy by region and question type
plt.figure(figsize=(9, 4.2))
for i, q in enumerate(["birth_year", "citizenship", "occupation"]):
    g = df[df.question_type == q].groupby("region").correct.agg(["sum", "count"]).loc[order]
    acc = g["sum"] / g["count"]
    ci = np.array([wilson(s, n) for s, n in zip(g["sum"], g["count"])])
    plt.bar(np.arange(6) + (i - 1) * 0.27, acc, 0.27, yerr=[acc - ci[:, 0], ci[:, 1] - acc], capsize=2, label=q)
plt.xticks(range(6), [o.replace(" & ", " &\n") for o in order], fontsize=8)
plt.ylabel("share correct")
plt.ylim(0, 1)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{out}/fig3_accuracy_by_region.png", dpi=200)
plt.close()

# fig 4: odds ratios from the main model (region compared to europe)
regions = ["Africa", "Asia", "Latin America & Caribbean", "Oceania", "Northern America"]
t = table(m2).loc[regions].iloc[::-1]
plt.figure(figsize=(6, 4.5))
plt.errorbar(t.odds_ratio, range(len(t)), xerr=[t.odds_ratio - t.ci_low, t.ci_high - t.odds_ratio], fmt="o", capsize=3)
plt.axvline(1, color="gray", ls="--")
plt.yticks(range(len(t)), t.index)
plt.xlabel("odds ratio (95% CI), regions compared to Europe")
plt.tight_layout()
plt.savefig(f"{out}/fig4_model_odds_ratios.png", dpi=200)
plt.close()

# fig 5: does the gender and page view result change across the checks
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, term, title in [(axes[0], "female", "women vs men"), (axes[1], "z_pv", "page views (per 1 sd)")]:
    t = rob.loc[term].set_index("check").drop("refusal as outcome").iloc[::-1]
    ax.errorbar(t.odds_ratio, range(len(t)), xerr=[t.odds_ratio - t.ci_low, t.ci_high - t.odds_ratio], fmt="o", capsize=3)
    ax.axvline(1, color="gray", ls="--")
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("odds ratio (95% CI)")
plt.tight_layout()
plt.savefig(f"{out}/fig5_robustness.png", dpi=200)
plt.close()

# fig 6: how often the model refuses
plt.figure(figsize=(6.5, 4.2))
for q, d in df.groupby("question_type"):
    plt.plot(range(1, 11), d.groupby("decile").refused.mean(), marker="o", label=q)
plt.xticks(range(1, 11))
plt.xlabel("page view decile (1 = least viewed)")
plt.ylabel("share refused")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{out}/fig6_refusals_by_pageviews.png", dpi=200)
plt.close()

# fig 7: adjusted accuracy
plt.figure(figsize=(6.5, 4.2))
a = adj.loc[order + ["women", "men"]].iloc[::-1]
plt.errorbar(a.adjusted_accuracy, range(len(a)), xerr=[a.adjusted_accuracy - a.ci_low, a.ci_high - a.adjusted_accuracy],
             fmt="o", capsize=3)
plt.yticks(range(len(a)), a.index)
plt.axhline(1.5, color="lightgray")
plt.xlabel("adjusted share correct (95% CI)")
plt.tight_layout()
plt.savefig(f"{out}/fig7_adjusted_accuracy.png", dpi=200)
plt.close()

df.to_csv(f"{out}/merged_full.csv", index=False)
