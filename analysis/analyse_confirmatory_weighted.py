#!/usr/bin/env python3
"""
Raking-weight sensitivity check for confirmatory UK study.
Two specifications:
  W1: rake on age × gender            (clean ONS benchmarks)
  W2: rake on age × gender × degree   (adds education; benchmark ~±5pp)

Outputs: results2/h1_weighted.csv, results2/raking_diagnostics.csv
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pathlib import Path

warnings.filterwarnings("ignore")

HERE   = Path(__file__).parent
DATA   = HERE.parent / "survey" / "confirmatory_data_clean.csv"
OUTDIR = HERE / "results2"
OUTDIR.mkdir(exist_ok=True)

# ── load & filter ──────────────────────────────────────────────────────────────
raw = pd.read_csv(DATA)
raw["fail_either"] = pd.to_numeric(raw["fail_either"], errors="coerce").fillna(1).astype(int)
df  = raw[raw["fail_either"] == 0].copy()

for c in ["q01_age","q02_gender","q03_education","q04_region"]:
    df[c] = df[c].astype(str)

num_cols = (
    [f"cred_pre_{k}_n"  for k in "abc"] +
    [f"cred_post_{k}_n" for k in "abc"] +
    [f"share_pre_{k}_n"  for k in "abc"] +
    [f"share_post_{k}_n" for k in "abc"] +
    ["q06_lr","q11_trust_gov","q12_trust_sci"]
)
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["treat"] = (df["condition"] == "T").astype(float)
for k in "abc":
    df[f"cred_diff_{k}"]  = df[f"cred_post_{k}_n"] - df[f"cred_pre_{k}_n"]
    df[f"share_diff_{k}"] = df[f"share_post_{k}_n"] - df[f"share_pre_{k}_n"]

# degree binary for W2
df["degree"] = df["q03_education"].isin(["undergrad","postgrad"]).astype(int)
# collapse nonbinary/selfdes/pnts into 'other' for gender margin
df["gender2"] = df["q02_gender"].where(df["q02_gender"].isin(["man","woman"]), "other")

N = len(df)
print(f"N={N}  T={df.condition.eq('T').sum()}  C={df.condition.eq('C').sum()}\n")

# ── ONS 2021 Census targets (UK adults 18+) ────────────────────────────────────
# Age: ONS 2021 Census mid-year estimates, UK 18+
AGE_TARGETS = {
    "18-24": 0.110, "25-34": 0.163, "35-44": 0.156,
    "45-54": 0.162, "55-64": 0.146, "65+":   0.263,
}
# Gender (binary proportion of man/woman; 'other' gets age weight only)
GENDER_TARGETS = {"woman": 0.514, "man": 0.486}
# Degree: ONS APS 2022, UK adults 18+ (approx; ±5pp uncertainty)
DEGREE_TARGETS = {1: 0.42, 0: 0.58}   # degree=1, no-degree=0

# ── raking (iterative proportional fitting) ────────────────────────────────────
def rake(df_r, margins, max_iter=500, tol=1e-6):
    """
    margins: list of (col, {val: target_prop}) tuples.
    Returns weights normalised so mean=1.
    """
    w = np.ones(len(df_r))
    for iteration in range(max_iter):
        w_prev = w.copy()
        for col, targets in margins:
            total = w.sum()
            for val, tgt in targets.items():
                mask = df_r[col].values == val
                cell_w = w[mask].sum()
                if cell_w > 0:
                    w[mask] *= (tgt * total) / cell_w
        delta = np.max(np.abs(w/w.sum() - w_prev/w_prev.sum()))
        if delta < tol:
            print(f"  Converged in {iteration+1} iterations (δ={delta:.2e})")
            break
    else:
        print(f"  Did NOT converge after {max_iter} iterations (δ={delta:.2e})")
    w = w / w.mean()   # normalise: mean weight = 1, sum = N
    return w

def deff(w):
    """Design effect from weight variance."""
    return np.mean(w**2) / np.mean(w)**2

def eff_n(w):
    return len(w) / deff(w)

def trim(w, lo=0.1, hi=5.0):
    """Trim extreme weights to [lo, hi] and renormalise."""
    wt = np.clip(w, lo, hi)
    return wt / wt.mean()

# W1: age × gender
print("=== W1: rake on age × gender ===")
margins_w1 = [
    ("q01_age",  AGE_TARGETS),
    ("gender2",  GENDER_TARGETS),
]
df["w1"] = rake(df.reset_index(drop=True), margins_w1)

# W2: age × gender × degree
print("=== W2: rake on age × gender × degree ===")
margins_w2 = [
    ("q01_age",  AGE_TARGETS),
    ("gender2",  GENDER_TARGETS),
    ("degree",   DEGREE_TARGETS),
]
df["w2"] = rake(df.reset_index(drop=True), margins_w2)

# ── diagnostics ────────────────────────────────────────────────────────────────
print("\n=== Raking diagnostics ===")
for wname in ["w1", "w2"]:
    w = df[wname].values
    print(f"\n{wname}:")
    print(f"  min={w.min():.3f}  max={w.max():.3f}  "
          f"DEFF={deff(w):.3f}  eff_N={eff_n(w):.0f}")
    pct_gt3 = (w > 3).mean()*100
    print(f"  weights > 3: {pct_gt3:.1f}%")

# Weighted marginal check
print("\nWeighted age distribution (W1 vs W2 vs target):")
for age_val, tgt in AGE_TARGETS.items():
    mask = df["q01_age"] == age_val
    w1_pct = df.loc[mask, "w1"].sum() / df["w1"].sum() * 100
    w2_pct = df.loc[mask, "w2"].sum() / df["w2"].sum() * 100
    print(f"  {age_val:<8} W1={w1_pct:5.1f}% W2={w2_pct:5.1f}% target={tgt*100:5.1f}%")

print("\nWeighted degree distribution (W2 vs target):")
for dv, tgt in DEGREE_TARGETS.items():
    mask = df["degree"] == dv
    pct = df.loc[mask, "w2"].sum() / df["w2"].sum() * 100
    print(f"  degree={dv}  W2={pct:.1f}%  target={tgt*100:.1f}%")

# ── weighted DiD ───────────────────────────────────────────────────────────────
CONTROLS = "C(q01_age) + C(q02_gender) + C(q03_education) + C(q04_region)"

def did_weighted(df_l, diff_col, weight_col, label=""):
    sub = df_l.dropna(subset=[diff_col]).copy()
    f   = f"{diff_col} ~ treat + {CONTROLS}"
    r   = smf.wls(f, data=sub, weights=sub[weight_col]).fit(cov_type="HC2")
    if np.any(~np.isfinite(r.bse)):
        r = smf.wls(f, data=sub, weights=sub[weight_col]).fit(cov_type="HC1")
    ci  = r.conf_int()
    return {"label": label, "weight": weight_col,
            "n": int(r.nobs), "beta": r.params["treat"], "se": r.bse["treat"],
            "t": r.tvalues["treat"], "p": r.pvalues["treat"],
            "ci_lo": ci.loc["treat",0], "ci_hi": ci.loc["treat",1]}

def did_unweighted(df_l, diff_col, label=""):
    sub = df_l.dropna(subset=[diff_col]).copy()
    f   = f"{diff_col} ~ treat + {CONTROLS}"
    r   = smf.ols(f, data=sub).fit(cov_type="HC2")
    ci  = r.conf_int()
    return {"label": label, "weight": "unweighted",
            "n": int(r.nobs), "beta": r.params["treat"], "se": r.bse["treat"],
            "t": r.tvalues["treat"], "p": r.pvalues["treat"],
            "ci_lo": ci.loc["treat",0], "ci_hi": ci.loc["treat",1]}

print("\n=== H1 DiD: unweighted vs W1 vs W2 ===")
print(f"{'Outcome':<16} {'Weight':<14} {'β':>8} {'SE':>7} {'p':>8} {'95% CI'}")
print("-"*68)

rows = []
outcomes = [
    ("cred_diff_a",  "A cred"),
    ("share_diff_a", "A share"),
    ("cred_diff_b",  "B cred"),
    ("share_diff_b", "B share"),
    ("cred_diff_c",  "C cred"),
    ("share_diff_c", "C share"),
]
for diff_col, lbl in outcomes:
    for wcol, wname, wlabel in [
        (None,  "unweighted",   "unweighted   "),
        ("w1",  "w1",           "W1 age×gender"),
        ("w2",  "w2",           "W2 +degree   "),
    ]:
        if wcol is None:
            row = did_unweighted(df, diff_col, lbl)
        else:
            row = did_weighted(df, diff_col, wcol, lbl)
        row["outcome"] = diff_col
        row["weight"]  = wname
        rows.append(row)
        print(f"{lbl:<16} {wlabel:<14} {row['beta']:>+8.3f} {row['se']:>7.3f} "
              f"{row['p']:>8.4f} [{row['ci_lo']:+.3f},{row['ci_hi']:+.3f}]")
    print()

out = pd.DataFrame(rows)[["outcome","label","weight","n","beta","se","t","p","ci_lo","ci_hi"]]
out.to_csv(OUTDIR / "h1_weighted.csv", index=False)
print(f"\n✓ Saved → results2/h1_weighted.csv")

# ── max deviation summary ──────────────────────────────────────────────────────
print("\n=== Max |Δβ| from unweighted ===")
for wname in ["w1", "w2"]:
    deltas = []
    for diff_col, lbl in outcomes:
        b_uw = [r["beta"] for r in rows if r["outcome"]==diff_col and r["weight"]=="unweighted"][0]
        b_w  = [r["beta"] for r in rows if r["outcome"]==diff_col and r["weight"]==wname][0]
        deltas.append(abs(b_w - b_uw))
    label = "W1 age×gender" if wname=="w1" else "W2 +degree   "
    print(f"  {label}: max|Δβ|={max(deltas):.4f}  mean|Δβ|={np.mean(deltas):.4f}")

