# Fall26_SLS775_ICNALE
## ⭐️NLP-corpus linguistics class final project - Topic Effects and Proficiency Development on Subordinate Clause Use in Japanese L2 Writing: A Dependency-Parsing Analysis of ICNALE

### *This repository provides the Python scripts used for syntactic complexity extraction and statistical analysis on ICNALE (ICNALE_WE_2.6). Because redistribution of the corpus data is not permitted and downloading ICNALE requires a password, the corpus files are not included here. Please register for ICNALE independently, obtain the password, and apply the scripts to your own copy of the dataset.

#### 💻 Python Code

"""
ICNALE (Japanese learners): prompt (PTJ vs SMK) x proficiency effects on subordinate clauses.

Setup (VS Code terminal):
    pip install pandas numpy scipy statsmodels patsy matplotlib

Run:
    python icnale_subordination_analysis.py --csv advanced_clause_metrics.csv
or open in VS Code and run cell by cell ("# %%" cells -> Run Cell / Interactive Window).
"""
# %% 0. Imports and settings
import argparse
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 30)

ORDER = ["A2_0", "B1_1", "B1_2", "B2_0"]  # proficiency levels in the data
TYPES = ["nominal", "relative", "adverbial"]
SUBTYPES = ["causal", "conditional", "temporal", "concessive", "other"]

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="advanced_clause_metrics.csv")
parser.add_argument("--fig", default="subordination_by_prompt_proficiency.png")
args, _ = parser.parse_known_args()  # parse_known_args keeps it working in notebooks

# %% 1. Load wide data -> long format (2 rows per writer)
df = pd.read_csv(args.csv)
assert (df.SMK_prof == df.PTJ_prof).all(), "proficiency differs between essays"

BASE = ["prof", "n_words", "n_sent", "n_clause", "n_T", "n_dc", "nominal", "relative", "adverbial",
        "adv_temporal", "adv_conditional", "adv_other", "adv_causal", "adv_concessive",
        "DC_C", "DC_T", "nominal_per100", "adverbial_per100", "relative_per100"]
parts = []
for topic in ["SMK", "PTJ"]:
    d = df[["participant"] + [f"{topic}_{c}" for c in BASE]].copy()
    d.columns = ["pid"] + BASE
    d["topic"] = topic
    parts.append(d)
long = pd.concat(parts, ignore_index=True)

long["topic"] = pd.Categorical(long["topic"], ["SMK", "PTJ"])
long["prof"] = pd.Categorical(long["prof"], ORDER)
long["profn"] = long["prof"].map({p: i for i, p in enumerate(ORDER)}).astype(int)
long["dc_per100"] = long.n_dc / long.n_words * 100
for k in SUBTYPES:
    long[f"adv_{k}_per100"] = long[f"adv_{k}"] / long.n_words * 100

print("Writers per proficiency level:")
print(df.SMK_prof.value_counts().reindex(ORDER))

# %% 2. Descriptive statistics (mean, SD by prompt x proficiency)
for v in ["DC_C", "DC_T", "dc_per100", "nominal_per100", "adverbial_per100", "relative_per100"]:
    print(f"\n--- {v}")
    print(long.groupby(["prof", "topic"])[v].agg(["mean", "std"]).round(3).unstack())
    print("overall:", long.groupby("topic")[v].mean().round(3).to_dict())


# %% 3. Linear mixed models + likelihood-ratio tests (RQ1, RQ2, RQ3)
def fit_ml(metric, rhs):
    # ML (reml=False) is required to compare models that differ in fixed effects
    return smf.mixedlm(f"{metric} ~ {rhs}", long, groups=long["pid"]).fit(reml=False)


def lrt_table(metric):
    full = fit_ml(metric, "C(topic) * C(prof)")
    additive = fit_ml(metric, "C(topic) + C(prof)")
    no_topic = fit_ml(metric, "C(prof)")
    no_prof = fit_ml(metric, "C(topic)")
    tests = {"RQ1 prompt": (additive, no_topic, 1),
             "RQ2 proficiency": (additive, no_prof, 3),
             "RQ3 interaction": (full, additive, 3)}
    rows = []
    for name, (big, small, dof) in tests.items():
        chi2 = 2 * (big.llf - small.llf)
        rows.append((metric, name, chi2, dof, stats.chi2.sf(chi2, dof)))
    return rows


METRICS = ["DC_C", "DC_T", "dc_per100", "nominal_per100", "adverbial_per100", "relative_per100"] \
          + [f"adv_{k}_per100" for k in SUBTYPES]
lrt = pd.DataFrame([r for m in METRICS for r in lrt_table(m)],
                   columns=["metric", "effect", "chi2", "df", "p"])
print(lrt.round(4).to_string(index=False))

# %% 4. Ordinal trend of proficiency (0-3) and interaction with prompt
for v in ["DC_C", "DC_T", "dc_per100", "nominal_per100", "adverbial_per100", "relative_per100"]:
    m = smf.mixedlm(f"{v} ~ C(topic) * profn", long, groups=long["pid"]).fit()
    print(v, "| trend b=%.4f p=%.3f | topic x trend b=%.4f p=%.3f" % (
        m.params["profn"], m.pvalues["profn"],
        m.params["C(topic)[T.PTJ]:profn"], m.pvalues["C(topic)[T.PTJ]:profn"]))

# %% 5. Effect sizes: paired prompt difference (PTJ - SMK) with 95% CI
for lab, col in {"DC_C": "DC_C", "DC_T": "DC_T", "nominal/100w": "nominal_per100",
                 "adverbial/100w": "adverbial_per100", "relative/100w": "relative_per100"}.items():
    diff = df[f"PTJ_{col}"] - df[f"SMK_{col}"]
    t, p = stats.ttest_1samp(diff, 0)
    lo, hi = stats.t.interval(0.95, len(diff) - 1, diff.mean(), diff.sem())
    print(f"{lab:15s} diff={diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  dz={diff.mean()/diff.std():+.2f}  p={p:.4g}")

print("\nDC_C prompt difference by proficiency (exploratory, uncorrected):")
for lvl in ORDER:
    s = df[df.SMK_prof == lvl]
    diff = s.PTJ_DC_C - s.SMK_DC_C
    t, p = stats.ttest_1samp(diff, 0)
    print(f"{lvl}  n={len(s):3d}  diff={diff.mean():+.3f}  dz={diff.mean()/diff.std():+.2f}  p={p:.4f}")

# %% 6. Post-hoc proficiency contrasts (Welch t, Holm) on writer-mean DC/C, plus ANOVA eta^2
df["prof"] = df.SMK_prof
df["DC_C_mean"] = (df.SMK_DC_C + df.PTJ_DC_C) / 2
pairs, pvals, diffs = [], [], []
for a, b in itertools.combinations(ORDER, 2):
    x, y = df[df.prof == a].DC_C_mean, df[df.prof == b].DC_C_mean
    pvals.append(stats.ttest_ind(x, y, equal_var=False).pvalue)
    diffs.append(x.mean() - y.mean())
    pairs.append((a, b))
holm = multipletests(pvals, method="holm")[1]
for (a, b), d, p, q in zip(pairs, diffs, pvals, holm):
    print(f"{a} vs {b}: diff={d:+.3f}  p={p:.4f}  Holm p={q:.4f}")

groups = [g.DC_C_mean.values for _, g in df.groupby("prof")]
F, p = stats.f_oneway(*groups)
k, N = len(groups), len(df)
print(f"ANOVA: F={F:.2f}, p={p:.3f}, eta2={(F*(k-1))/(F*(k-1)+N-k):.4f}; Kruskal p={stats.kruskal(*groups).pvalue:.3f}")

# %% 7. Clause-type SHARES: weighted binomial GEE (Wald tests) + Holm across the 3 types
rows = []
for typ in TYPES:
    d = long.copy()
    d["share"] = d[typ] / d.n_dc
    d = d[d.n_dc > 0]
    y, X = patsy.dmatrices("share ~ C(topic) * C(prof)", d, return_type="dataframe")
    gee = sm.GEE(y, X, groups=d.pid, family=sm.families.Binomial(),
                 cov_struct=sm.cov_struct.Exchangeable(), weights=d.n_dc.values).fit()
    cols = list(X.columns)
    sets = {"prompt": ["C(topic)[T.PTJ]"],
            "proficiency": [c for c in cols if c.startswith("C(prof)") and ":" not in c],
            "interaction": [c for c in cols if ":" in c]}
    for eff, names in sets.items():
        R = np.eye(len(cols))[[cols.index(n) for n in names]]
        w = gee.wald_test(R, scalar=True)
        rows.append((typ, eff, float(w.statistic), len(names), float(w.pvalue)))
    print(f"{typ}: odds ratio PTJ vs SMK = {np.exp(gee.params['C(topic)[T.PTJ]']):.3f}")
shares = pd.DataFrame(rows, columns=["type", "effect", "chi2", "df", "p"])
shares["p_holm"] = shares.groupby("effect").p.transform(lambda s: multipletests(s, method="holm")[1])
print(shares.round(4).to_string(index=False))

print("\nPooled share of each clause type by prompt:")
print(long.groupby("topic")[TYPES].sum().div(long.groupby("topic").n_dc.sum(), axis=0).round(3))

# %% 8. Model diagnostics and sensitivity checks
m = smf.mixedlm("DC_C ~ C(topic) * C(prof)", long, groups=long["pid"]).fit()
print("Shapiro-Wilk on residuals (random 400):", stats.shapiro(m.resid.sample(400, random_state=1)))
print("Residual skewness:", round(float(stats.skew(m.resid)), 3))
print("ICC (writer):", round(float(m.cov_re.iloc[0, 0] / (m.cov_re.iloc[0, 0] + m.scale)), 3))
m2 = smf.mixedlm("DC_C ~ C(topic) * C(prof) + n_words", long, groups=long["pid"]).fit(reml=False)
print("n_words covariate: b=%.5f, p=%.3f" % (m2.params["n_words"], m2.pvalues["n_words"]))

# %% 9. Figure
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
panels = [("DC_C", "DC/C (amount)"), ("nominal_per100", "Nominal / 100 words"),
          ("adverbial_per100", "Adverbial / 100 words"), ("relative_per100", "Relative / 100 words")]
colors = {"SMK": "#c0392b", "PTJ": "#2471a3"}
for ax, (metric, title) in zip(axes, panels):
    for topic in ["SMK", "PTJ"]:
        g = long[long.topic == topic].groupby("prof")[metric].agg(["mean", "sem"]).reindex(ORDER)
        ax.errorbar(range(4), g["mean"], yerr=1.96 * g["sem"], marker="o", capsize=3,
                    label=topic, color=colors[topic])
    ax.set_xticks(range(4))
    ax.set_xticklabels(ORDER)
    ax.set_title(title)
    ax.set_xlabel("Proficiency")
axes[0].legend()
plt.tight_layout()
plt.savefig(args.fig, dpi=150)
print("saved:", args.fig)
