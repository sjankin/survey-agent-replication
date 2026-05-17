#!/usr/bin/env python3
"""
Confirmatory Analysis: UK Human Benchmark (Pre-registered)
HumanBench Confirmatory — Liao, Lim & Jankin (2026)
Causality workspace, Prolific UK, N_target=1200.

Primary estimator: DiD (identical design to Study 1 pilot).
Outputs: ./results2/
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
from scipy import stats

warnings.filterwarnings("ignore")

HERE   = Path(__file__).parent
DATA   = HERE.parent / "survey" / "confirmatory_data_clean.csv"
OUTDIR = HERE / "results2"
OUTDIR.mkdir(exist_ok=True)

# ── load & filter ─────────────────────────────────────────────────────────────
raw = pd.read_csv(DATA)
# fail_either stored as "0"/"1" strings; coerce to int for reliable comparison
raw["fail_either"] = pd.to_numeric(raw["fail_either"], errors="coerce").fillna(1).astype(int)
raw["fail_attn1"]  = pd.to_numeric(raw["fail_attn1"],  errors="coerce").fillna(1).astype(int)
raw["fail_attn2"]  = pd.to_numeric(raw["fail_attn2"],  errors="coerce").fillna(1).astype(int)
df  = raw[raw["fail_either"] == 0].copy()

print(f"Raw rows:    {len(raw)}")
print(f"Excluded:    {len(raw)-len(df)}  "
      f"(attn1_fail={raw['fail_attn1'].eq(1).sum()}, "
      f"attn2_fail={raw['fail_attn2'].eq(1).sum()}, "
      f"either={raw['fail_either'].eq(1).sum()})")
print(f"Primary N:   {len(df)}  T={df.condition.eq('T').sum()}  C={df.condition.eq('C').sum()}")

# Numeric conversion
num_cols = (
    [f"cred_pre_{k}_n"  for k in "abc"] +
    [f"cred_post_{k}_n" for k in "abc"] +
    [f"share_pre_{k}_n"  for k in "abc"] +
    [f"share_post_{k}_n" for k in "abc"] +
    ["q06_lr","q11_trust_gov","q12_trust_sci","ttc_total_s"]
)
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["treat"] = (df["condition"] == "T").astype(float)

for k in "abc":
    df[f"cred_diff_{k}"]  = df[f"cred_post_{k}_n"]  - df[f"cred_pre_{k}_n"]
    df[f"share_diff_{k}"] = df[f"share_post_{k}_n"]  - df[f"share_pre_{k}_n"]

df["lr_z"]  = (df["q06_lr"]  - df["q06_lr"].mean())  / df["q06_lr"].std()
df["gov_z"] = (df["q11_trust_gov"] - df["q11_trust_gov"].mean()) / df["q11_trust_gov"].std()
df["sci_z"] = (df["q12_trust_sci"] - df["q12_trust_sci"].mean()) / df["q12_trust_sci"].std()
df["parent"] = df["q16_children"].str.lower().map({"yes": 1.0, "no": 0.0})

for c in ["q01_age","q02_gender","q03_education","q04_region"]:
    df[c] = df[c].astype(str)  # keep as str; Patsy C() handles encoding

CONTROLS = "C(q01_age) + C(q02_gender) + C(q03_education) + C(q04_region)"

# ── helpers ───────────────────────────────────────────────────────────────────
def cohens_d(df_l, col):
    t = df_l.loc[df_l.treat==1, col].dropna()
    c = df_l.loc[df_l.treat==0, col].dropna()
    p = np.sqrt(((len(t)-1)*t.std()**2+(len(c)-1)*c.std()**2)/(len(t)+len(c)-2))
    return (t.mean()-c.mean())/p

def fit_ols(formula, data, out_col, cov=None):
    sub = data.dropna(subset=[out_col]+([cov] if cov else []))
    r   = smf.ols(formula, data=sub).fit(cov_type="HC2")
    if np.any(~np.isfinite(r.bse)):
        r = smf.ols(formula, data=sub).fit(cov_type="HC1")
        r._se = "HC1"
    else:
        r._se = "HC2"
    return r, sub

def did(df_l, diff_col, label=""):
    r, _ = fit_ols(f"{diff_col} ~ treat + {CONTROLS}", df_l, diff_col)
    ci = r.conf_int()
    return {"label": label, "outcome": diff_col, "se_type": r._se,
            "n": int(r.nobs), "beta": r.params["treat"], "se": r.bse["treat"],
            "t": r.tvalues["treat"], "p_twotail": r.pvalues["treat"],
            "p_onetail": r.pvalues["treat"]/2,
            "ci95_lo": ci.loc["treat",0], "ci95_hi": ci.loc["treat",1],
            "cohens_d": cohens_d(df_l.dropna(subset=[diff_col]), diff_col),
            "r2": r.rsquared}

def ancova(df_l, post_col, pre_col, label=""):
    r, _ = fit_ols(f"{post_col} ~ treat + {pre_col} + {CONTROLS}", df_l, post_col, pre_col)
    ci = r.conf_int()
    return {"label": label, "outcome": post_col, "se_type": r._se,
            "n": int(r.nobs), "beta": r.params["treat"], "se": r.bse["treat"],
            "t": r.tvalues["treat"], "p_twotail": r.pvalues["treat"],
            "p_onetail": r.pvalues["treat"]/2,
            "ci95_lo": ci.loc["treat",0], "ci95_hi": ci.loc["treat",1],
            "r2": r.rsquared}

def hte(df_l, diff_col, mod, mod_lbl, claim_lbl, exp_sign=None):
    r, _ = fit_ols(f"{diff_col} ~ treat * {mod} + {CONTROLS}", df_l, diff_col)
    term = next((p for p in r.params.index if "treat" in p and mod in p), None)
    if term is None:
        return {"claim": claim_lbl, "moderator": mod_lbl, "outcome": diff_col,
                "n": int(r.nobs), "beta_int": np.nan, "se_int": np.nan,
                "p_int": np.nan, "sign_correct": np.nan}
    ci = r.conf_int()
    return {"claim": claim_lbl, "moderator": mod_lbl, "outcome": diff_col,
            "se_type": r._se, "n": int(r.nobs),
            "beta_main": r.params.get("treat", np.nan),
            "beta_int": r.params[term], "se_int": r.bse[term],
            "t_int": r.tvalues[term], "p_int": r.pvalues[term],
            "ci95_lo_int": ci.loc[term,0], "ci95_hi_int": ci.loc[term,1],
            "expected_sign": exp_sign,
            "sign_correct": (np.sign(r.params[term])==exp_sign
                             if exp_sign is not None else np.nan)}

# ═════════════════════════════════════════════════════════════════════════════
# 1. DESCRIPTIVES
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ Descriptives ════════════════════════════════════════════════════")
desc = {}
for col, lbl, fn in [
    ("q06_lr","LR (mean±SD)", lambda s: f"{s.mean():.2f}±{s.std():.2f}"),
    ("q11_trust_gov","TrustGov (mean±SD)", lambda s: f"{s.mean():.2f}±{s.std():.2f}"),
    ("q12_trust_sci","TrustSci (mean±SD)", lambda s: f"{s.mean():.2f}±{s.std():.2f}"),
    ("parent","Parent %", lambda s: f"{s.mean()*100:.1f}%"),
    ("ttc_total_s","Duration s (med[IQR])",
     lambda s: f"{s.median():.0f}[{s.quantile(.25):.0f}–{s.quantile(.75):.0f}]"),
]:
    row = {}
    for lbl2, grp in [("T",df[df.treat==1]),("C",df[df.treat==0]),("All",df)]:
        row[lbl2] = fn(grp[col].dropna())
    desc[lbl] = row
desc_df = pd.DataFrame(desc).T
desc_df.to_csv(OUTDIR/"descriptives.csv")
print(desc_df.to_string())

print("\nPre-treatment balance (Claim A = truly pre-treatment; B/C endogenous):")
for k in "abc":
    t = df.loc[df.treat==1, f"cred_pre_{k}_n"].dropna()
    c = df.loc[df.treat==0, f"cred_pre_{k}_n"].dropna()
    ts, p = stats.ttest_ind(t, c)
    print(f"  Claim {k.upper()}: T={t.mean():.3f} C={c.mean():.3f} "
          f"Δ={t.mean()-c.mean():.3f} t={ts:.2f} p={p:.3f}")

print("\nCell balance:")
cell_n = df.groupby(["condition","claim_order"]).size().reset_index(name="n")
print(cell_n.to_string(index=False))

# ═════════════════════════════════════════════════════════════════════════════
# 2. THEMATIC SPILLOVER
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ Thematic Spillover ══════════════════════════════════════════════")
spl_rows = []
for k, lbl in [("b","B (govt spending)"),("c","C (health)")]:
    grp_t = df[df.treat==1][f"cred_pre_{k}_n"].dropna()
    grp_c = df[df.treat==0][f"cred_pre_{k}_n"].dropna()
    ts, p = stats.ttest_ind(grp_t, grp_c)
    print(f"  pre_{k} ({lbl}): T={grp_t.mean():.3f} C={grp_c.mean():.3f} "
          f"Δ={grp_t.mean()-grp_c.mean():.3f} p={p:.4f}")
    res = smf.ols(f"cred_pre_{k}_n ~ treat + cred_pre_a_n + {CONTROLS}", data=df).fit(cov_type="HC2")
    ci  = res.conf_int()
    print(f"    adj. for pre_a: β={res.params['treat']:.3f} "
          f"[{ci.loc['treat',0]:.3f},{ci.loc['treat',1]:.3f}] p={res.pvalues['treat']:.4f}")
    spl_rows.append({"claim":k,"beta":res.params["treat"],
                     "ci_lo":ci.loc["treat",0],"ci_hi":ci.loc["treat",1],
                     "p":res.pvalues["treat"]})
pd.DataFrame(spl_rows).to_csv(OUTDIR/"spillover.csv",index=False)

# ═════════════════════════════════════════════════════════════════════════════
# 3. H1 PRIMARY DiD
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ H1 Primary DiD ══════════════════════════════════════════════════")
h1_rows = []
for k, claim in [("a","A (Science R&D)"),("b","B (Overseas aid)"),("c","C (Sugar)")]:
    for otype in ["cred","share"]:
        row = did(df, f"{otype}_diff_{k}", f"Claim {claim} — {otype}")
        h1_rows.append(row)
        print(f"  {row['label']}: β={row['beta']:.3f} SE={row['se']:.3f} "
              f"d={row['cohens_d']:.2f} p={row['p_twotail']:.4f}")

h1_df = pd.DataFrame(h1_rows)

# Holm-Bonferroni: primary family = A+B, cred+share (4 tests)
pm = h1_df["outcome"].str.contains("cred_diff_a|share_diff_a|cred_diff_b|share_diff_b")
rej, padj, _, _ = multipletests(h1_df.loc[pm,"p_twotail"].values, method="holm")
h1_df["p_holm"] = np.nan
h1_df.loc[pm,"p_holm"] = padj
h1_df.loc[pm,"holm_reject"] = rej
h1_df.to_csv(OUTDIR/"h1_did_primary.csv",index=False)

print("\nHolm-adjusted (primary family A+B):")
print(h1_df.loc[pm,["label","beta","p_twotail","p_holm","holm_reject"]].to_string(index=False))

# ═════════════════════════════════════════════════════════════════════════════
# 4. R1 ANCOVA SENSITIVITY
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ R1 ANCOVA Sensitivity ═══════════════════════════════════════════")
anc_rows = []
for k, claim in [("a","A"),("b","B"),("c","C")]:
    for otype in ["cred","share"]:
        row = ancova(df, f"{otype}_post_{k}_n", f"{otype}_pre_{k}_n",
                     f"Claim {claim} — {otype}")
        anc_rows.append(row)
        print(f"  {row['label']}: β={row['beta']:.3f} SE={row['se']:.3f} p={row['p_twotail']:.4f}")
pd.DataFrame(anc_rows).to_csv(OUTDIR/"h1_ancova_sensitivity.csv",index=False)

# ═════════════════════════════════════════════════════════════════════════════
# 5. H3 HTE
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ H3 HTE ══════════════════════════════════════════════════════════")
hte_specs = [
    ("a","cred_diff_a","lr_z","LR",+1),   ("b","cred_diff_b","lr_z","LR",+1),
    ("a","cred_diff_a","gov_z","GovTrust",+1),("b","cred_diff_b","gov_z","GovTrust",+1),
    ("a","cred_diff_a","sci_z","SciTrust",-1),("c","cred_diff_c","sci_z","SciTrust",-1),
    ("a","share_diff_a","lr_z","LR",+1),   ("b","share_diff_b","lr_z","LR",+1),
    ("a","share_diff_a","gov_z","GovTrust",+1),("b","share_diff_b","gov_z","GovTrust",+1),
    ("a","share_diff_a","sci_z","SciTrust",-1),("c","share_diff_c","sci_z","SciTrust",-1),
]
hte_rows = []
for k, diff_col, mod, mod_lbl, exp_sign in hte_specs:
    row = hte(df, diff_col, mod, mod_lbl, f"Claim {k.upper()}", exp_sign)
    hte_rows.append(row)
    print(f"  {row['claim']} × {mod_lbl} on {diff_col}: "
          f"β={row['beta_int']:.3f} SE={row['se_int']:.3f} "
          f"p={row['p_int']:.4f} sign_ok={row['sign_correct']}")
pd.DataFrame(hte_rows).to_csv(OUTDIR/"h3_hte.csv",index=False)

# ═════════════════════════════════════════════════════════════════════════════
# 6. H5 PARENTING HTE (Claim C)
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ H5 Parenting HTE (Claim C) ══════════════════════════════════════")
df_par = df.dropna(subset=["parent"])
h5_rows = []
for diff_col in ["cred_diff_c","share_diff_c"]:
    row = hte(df_par, diff_col, "parent", "Parent", "C (Sugar)", exp_sign=-1)
    h5_rows.append(row)
    print(f"  {diff_col}: β={row['beta_int']:.3f} SE={row['se_int']:.3f} "
          f"p={row['p_int']:.4f} sign_ok={row['sign_correct']}")
pd.DataFrame(h5_rows).to_csv(OUTDIR/"h5_parenting_hte.csv",index=False)

# ═════════════════════════════════════════════════════════════════════════════
# 7. R2 ORDINAL LOGIT
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ R2 Ordinal Logit (credibility) ══════════════════════════════════")
ord_rows = []
for k, claim in [("a","A"),("b","B"),("c","C")]:
    post = f"cred_post_{k}_n"; pre = f"cred_pre_{k}_n"
    sub = df[[post,pre,"treat"]].dropna().copy()
    sub[post] = sub[post].astype(int)
    try:
        res = OrderedModel(sub[post], sub[["treat",pre]], distr="logit").fit(method="bfgs",disp=False)
        print(f"  Claim {claim}: β={res.params['treat']:.3f} SE={res.bse['treat']:.3f} "
              f"p={res.pvalues['treat']:.4f}")
        ord_rows.append({"claim":claim,"beta":res.params["treat"],
                         "se":res.bse["treat"],"p":res.pvalues["treat"]})
    except Exception as ex:
        print(f"  Claim {claim}: FAILED — {ex}")
pd.DataFrame(ord_rows).to_csv(OUTDIR/"r2_ordinal.csv",index=False)

# ═════════════════════════════════════════════════════════════════════════════
# 8. SUMMARY TABLE
# ═════════════════════════════════════════════════════════════════════════════
print("\n═══ Summary ══════════════════════════════════════════════════════════")
anc_df = pd.DataFrame(anc_rows)
sum_rows = []
for _, r in h1_df.iterrows():
    k = r["outcome"].split("_")[-1]
    otype = "cred" if "cred" in r["outcome"] else "share"
    am = anc_df[(anc_df["outcome"]==f"{otype}_post_{k}_n")]
    ab = am["beta"].values[0] if len(am) else np.nan
    ap = am["p_twotail"].values[0] if len(am) else np.nan
    sum_rows.append({
        "outcome": r["outcome"], "n": r["n"],
        "beta_did": round(r["beta"],3), "se_did": round(r["se"],3),
        "p_did": round(r["p_twotail"],4), "d": round(r["cohens_d"],3),
        "p_holm": round(r["p_holm"],4) if not pd.isna(r.get("p_holm",np.nan)) else "",
        "beta_ancova": round(ab,3), "p_ancova": round(ap,4),
    })
sum_df = pd.DataFrame(sum_rows)
sum_df.to_csv(OUTDIR/"summary_did_vs_ancova.csv",index=False)
print(sum_df.to_string(index=False))

print(f"\n✓ Results → {OUTDIR}/")
print(f"  N={len(df)} (T={int(df.treat.sum())}, C={int((df.treat==0).sum())})")
