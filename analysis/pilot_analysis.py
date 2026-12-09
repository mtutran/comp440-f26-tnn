"""
pilot_analysis.py - first look at the pilot results (200 people, birth year
and citizenship), used to plan the full analysis.
Author: Nayla Trigueros Ortiz

COMP 440 Final Project, analysis of the pilot.

Inputs:  data/processed/study_sample_pilot.csv, coverage_pilot.csv and
         results/pilot_sonnet_2048/responses.csv
Outputs: results/pilot_analysis/ (accuracy tables by gender, region and
         page-view quartile, figures A-C, the merged table)

Run from the repository root:  python analysis/pilot_analysis.py
No API calls. With only 200 people, these numbers are rough; the full run
(analysis/full_analysis.py) replaces them.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

out = "results/pilot_analysis"
os.makedirs(out, exist_ok=True)

sample = pd.read_csv("data/processed/study_sample_pilot.csv")[["qid", "gender", "region"]]
cov = pd.read_csv("data/processed/coverage_pilot.csv")[
    ["qid", "pageviews_12m", "length_bytes", "edit_count", "n_wikipedias"]]
resp = pd.read_csv("results/pilot_sonnet_2048/responses.csv")[["qid", "question_type", "outcome"]]

df = resp.merge(sample, on="qid", validate="m:1").merge(cov, on="qid", validate="m:1")
print(len(df), "rows,", df.qid.nunique(), "people")

# refused counts as not correct, but keep it separate so we can look at it
df["correct"] = (df.outcome == "correct").astype(int)
df["refused"] = (df.outcome == "refused").astype(int)

for c in ["pageviews_12m", "length_bytes", "edit_count", "n_wikipedias"]:
    x = np.log1p(df[c])
    df["z_" + c] = (x - x.mean()) / x.std()

# 200 people so quartiles, not deciles
ppl = df.drop_duplicates("qid").copy()
ppl["pv_q"] = pd.qcut(ppl.pageviews_12m.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
df = df.merge(ppl[["qid", "pv_q"]], on="qid")

t1 = pd.crosstab(ppl.gender, ppl.region, margins=True)
print(t1)
t1.to_csv(f"{out}/table1_gender_by_region.csv")

for by in ["gender", "region", "question_type", "pv_q"]:
    g = df.groupby(by, observed=True)
    t = pd.DataFrame({"accuracy": g.correct.mean(),
                      "accuracy_answered_only": df[df.refused == 0].groupby(by, observed=True).correct.mean(),
                      "refusal_rate": g.refused.mean(),
                      "n": g.size()}).round(3)
    print("\n", t)
    t.to_csv(f"{out}/accuracy_by_{by}.csv")


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mid - half, mid + half


def errbars(g):
    ci = np.array([wilson(k, n) for k, n in zip(g["sum"], g["count"])])
    acc = g["sum"] / g["count"]
    return acc, [acc - ci[:, 0], ci[:, 1] - acc]


# fig a: overall accuracy by page views
g = df.groupby("pv_q", observed=True).correct.agg(["sum", "count"])
acc, err = errbars(g)
plt.figure(figsize=(5, 4))
plt.errorbar(range(4), acc, yerr=err, marker="o", capsize=3)
plt.xticks(range(4), g.index)
plt.xlabel("page view quartile (Q1 = least viewed)")
plt.ylabel("share correct")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{out}/figA_accuracy_by_pageviews.png", dpi=200)
plt.close()

# fig b: overall accuracy by gender
plt.figure(figsize=(6, 4))
for gender, d in df.groupby("gender"):
    g = d.groupby("pv_q", observed=True).correct.agg(["sum", "count"])
    acc, err = errbars(g)
    plt.errorbar(range(4), acc, yerr=err, marker="o", capsize=3, label=gender)
plt.xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
plt.xlabel("page view quartile (Q1 = least viewed)")
plt.ylabel("share correct")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig(f"{out}/figB_accuracy_by_gender.png", dpi=200)
plt.close()

# fig c: by region
g = df.groupby("region").correct.agg(["sum", "count"])
acc, err = errbars(g)
plt.figure(figsize=(7, 4))
plt.bar(range(len(g)), acc, yerr=err, capsize=3)
plt.xticks(range(len(g)), [f"{r}\n(n={n})" for r, n in zip(g.index, g["count"])], fontsize=7)
plt.ylabel("share correct")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{out}/figC_accuracy_by_region.png", dpi=200)
plt.close()

# quick models, 200 people is too small to read much into these
d = df[df.gender.isin(["male", "female"])]
z = "z_pageviews_12m + z_length_bytes + z_edit_count + z_n_wikipedias"
models = {"pageviews only": "correct ~ z_pageviews_12m",
          "all coverage": f"correct ~ {z}",
          "+ gender, question type": f"correct ~ {z} + C(gender) + C(question_type)",
          "+ region": f"correct ~ {z} + C(gender) + C(region) + C(question_type)"}
for name, f in models.items():
    m = smf.logit(f, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.qid})
    print(f"\n{name}  AIC={m.aic:.1f}")
    print(np.exp(m.params).round(2))

df.to_csv(f"{out}/merged_pilot.csv", index=False)