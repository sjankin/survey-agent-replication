#!/usr/bin/env python3
"""
analyse_study2.py
Milestone 5 — Study 2 Taiwan Analysis

Purely descriptive + subgroup analysis. No human benchmark is available for
Taiwan, so this script does NOT compute alignment metrics (M1–M4). Instead:

  1. Overall DiD ATEs for each claim × outcome (credibility, sharing)
  2. Heterogeneous Treatment Effects (HTEs) by:
       • Political leaning: DPP sympathy score (v24s1; 0-10)
       • Identity: Taiwan/China identity (v41)
       • Independence stance: unification–independence scale (v38)
       • China lean: Taiwan should lean US vs China (v22; numeric 0-10)
  3. Descriptive pre-treatment means by condition and claim
  4. Summary text report

Input:
  agents/study2/responses.csv   (from run_experiment_s2.py)
  src/agent/survey-data/selected-repspondents.csv  (for subgroup variables)

Output (analysis/results/study2/):
  overall_ates.csv          — DiD ATEs per claim × outcome
  hte_dpp.csv               — HTE by DPP sympathy tercile
  hte_identity.csv          — HTE by Taiwan/China identity
  hte_indep.csv             — HTE by independence stance group
  hte_lean.csv              — HTE by US/China lean tercile
  pre_means.csv             — Pre-treatment means by condition × claim × outcome
  figures/study2_ates.pdf   — Bar chart: overall ATEs
  figures/study2_hte_dpp.pdf — HTE by DPP sympathy
  summary.txt               — Plain-text summary

Scales: credibility 1–5, sharing 1–5 (both Likert).
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE      = Path(__file__).parent
ROOT      = BASE.parent
RESP_PATH = ROOT / 'agents' / 'study2' / 'responses.csv'
SRC_DATA  = ROOT.parent / 'src' / 'agent' / 'survey-data' / 'selected-repspondents.csv'
OUT_DIR   = BASE / 'results' / 'study2'
FIG_DIR   = OUT_DIR / 'figures'

CLAIMS = ['A', 'B']
CLAIM_LABELS = {
    'A': 'US/Ukraine–Taiwan',
    'B': 'Vaccine governance',
}
OUTCOMES      = ['cred', 'share']
OUTCOME_LABELS = {'cred': 'Credibility (1–5)', 'share': 'Sharing (1–5)'}

# ---------------------------------------------------------------------------
# Core statistical helper
# ---------------------------------------------------------------------------

def did_ttest(diff_t, diff_c):
    """
    DiD estimator via two-sample t-test.
    diff_t = post − pre for treatment; diff_c = post − pre for control.
    Returns dict: did, se, ci_lo, ci_hi, t, p, cohens_d.
    """
    diff_t = np.array(diff_t, dtype=float)
    diff_c = np.array(diff_c, dtype=float)
    diff_t = diff_t[~np.isnan(diff_t)]
    diff_c = diff_c[~np.isnan(diff_c)]

    n_t, n_c = len(diff_t), len(diff_c)
    if n_t < 2 or n_c < 2:
        return dict(did=np.nan, se=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                    t=np.nan, p=np.nan, cohens_d=np.nan, n_t=n_t, n_c=n_c)

    t_stat, p_val = stats.ttest_ind(diff_t, diff_c, equal_var=False)
    did  = diff_t.mean() - diff_c.mean()
    se   = np.sqrt(diff_t.var(ddof=1) / n_t + diff_c.var(ddof=1) / n_c)
    df   = (diff_t.var(ddof=1) / n_t + diff_c.var(ddof=1) / n_c) ** 2 / (
               (diff_t.var(ddof=1) / n_t) ** 2 / (n_t - 1) +
               (diff_c.var(ddof=1) / n_c) ** 2 / (n_c - 1)
           )
    t_crit = stats.t.ppf(0.975, df)
    ci_lo  = did - t_crit * se
    ci_hi  = did + t_crit * se
    pooled_sd = np.sqrt((diff_t.var(ddof=1) * (n_t - 1) +
                          diff_c.var(ddof=1) * (n_c - 1)) / (n_t + n_c - 2))
    d = did / pooled_sd if pooled_sd > 0 else np.nan

    return dict(did=did, se=se, ci_lo=ci_lo, ci_hi=ci_hi,
                t=t_stat, p=p_val, cohens_d=d, n_t=n_t, n_c=n_c)


def stars(p):
    if np.isnan(p): return ''
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    if p < 0.10:  return '.'
    return ''


# ---------------------------------------------------------------------------
# Data loading and wide-format pivot
# ---------------------------------------------------------------------------

def load_data():
    """Load responses and merge with survey subgroup variables."""
    resp = pd.read_csv(RESP_PATH)
    resp['respondent_id'] = resp['respondent_id'].astype(str)

    src  = pd.read_csv(SRC_DATA, low_memory=False)
    src['respondent_id'] = src['id'].astype(str)

    # Subgroup variables from survey
    sub_cols = ['respondent_id', 'v24s1', 'v24s2', 'v24s3', 'v41', 'v38', 'v22']
    src_sub  = src[sub_cols].copy()

    # Normalise v22 to numeric 0–10
    def norm_0to10(val):
        if pd.isna(val): return np.nan
        s = str(val).strip()
        if s in ('跳答', '遺漏值', 'NA', ''): return np.nan
        try:
            return float(s.split('-')[0])
        except Exception:
            return np.nan

    src_sub['v22_num'] = src_sub['v22'].apply(norm_0to10)

    merged = resp.merge(src_sub, on='respondent_id', how='left')
    return merged


def make_wide(df, outcome):
    """
    Pivot to one row per agent per claim with diff scores.
    outcome: 'cred' or 'share'
    """
    diff_col = f'{outcome}_diff_agent'
    pre_col  = f'{outcome}_pre_agent'
    post_col = f'{outcome}_post_agent'

    wide = df.pivot_table(
        index=['respondent_id', 'condition'],
        columns='claim',
        values=[diff_col, pre_col, post_col],
        aggfunc='first',
    )
    wide.columns = [f'{c}_{cl}' for c, cl in wide.columns]
    wide = wide.reset_index()
    return wide


# ---------------------------------------------------------------------------
# Overall ATEs
# ---------------------------------------------------------------------------

def compute_overall_ates(df):
    rows = []
    for out in OUTCOMES:
        diff_col = f'{out}_diff_agent'
        for cl in CLAIMS:
            sub   = df[df['claim'] == cl].dropna(subset=[diff_col])
            diff_t = sub[sub['condition'] == 'T'][diff_col].values
            diff_c = sub[sub['condition'] == 'C'][diff_col].values
            res   = did_ttest(diff_t, diff_c)
            rows.append({'claim': cl, 'outcome': out,
                         'claim_label': CLAIM_LABELS[cl],
                         **res})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# HTEs: continuous moderator (tercile-based)
# ---------------------------------------------------------------------------

def hte_tercile(df, moderator_col, label):
    """
    Compute DiD ATEs by tercile of a continuous moderator.
    Returns DataFrame with columns: claim, outcome, tercile, did, ...
    """
    rows = []
    # Compute terciles on treatment arm only
    vals = df[moderator_col].dropna()
    if len(vals) < 30:
        return pd.DataFrame()
    q33, q67 = np.nanpercentile(vals, [33.3, 66.7])

    def assign_tercile(v):
        if pd.isna(v): return None
        if v <= q33: return 'Low'
        if v <= q67: return 'Mid'
        return 'High'

    df = df.copy()
    df['tercile'] = df[moderator_col].apply(assign_tercile)

    for out in OUTCOMES:
        diff_col = f'{out}_diff_agent'
        for cl in CLAIMS:
            sub = df[df['claim'] == cl].dropna(subset=[diff_col, 'tercile'])
            for terc in ['Low', 'Mid', 'High']:
                t_sub = sub[(sub['condition'] == 'T') & (sub['tercile'] == terc)]
                c_sub = sub[(sub['condition'] == 'C') & (sub['tercile'] == terc)]
                res = did_ttest(t_sub[diff_col].values, c_sub[diff_col].values)
                rows.append({'moderator': label, 'tercile': terc,
                              'claim': cl, 'outcome': out, 'claim_label': CLAIM_LABELS[cl],
                              **res})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# HTEs: categorical moderator
# ---------------------------------------------------------------------------

def hte_categorical(df, moderator_col, label):
    """DiD ATEs by category of a categorical moderator."""
    rows = []
    cats = df[moderator_col].dropna().unique()
    for out in OUTCOMES:
        diff_col = f'{out}_diff_agent'
        for cl in CLAIMS:
            sub = df[df['claim'] == cl].dropna(subset=[diff_col, moderator_col])
            for cat in sorted(cats):
                t_sub = sub[(sub['condition'] == 'T') & (sub[moderator_col] == cat)]
                c_sub = sub[(sub['condition'] == 'C') & (sub[moderator_col] == cat)]
                if len(t_sub) < 5 or len(c_sub) < 5:
                    continue
                res = did_ttest(t_sub[diff_col].values, c_sub[diff_col].values)
                rows.append({'moderator': label, 'group': str(cat),
                              'claim': cl, 'outcome': out, 'claim_label': CLAIM_LABELS[cl],
                              **res})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pre-treatment means
# ---------------------------------------------------------------------------

def compute_pre_means(df):
    rows = []
    for out in OUTCOMES:
        pre_col = f'{out}_pre_agent'
        for cl in CLAIMS:
            sub = df[df['claim'] == cl].dropna(subset=[pre_col])
            for cond in ['T', 'C']:
                vals = sub[sub['condition'] == cond][pre_col]
                rows.append({'claim': cl, 'outcome': out,
                              'condition': cond, 'mean': vals.mean(),
                              'sd': vals.std(), 'n': len(vals)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_overall_ates(ate_df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    colors = {'cred': '#1565C0', 'share': '#C62828'}

    for ax, out in zip(axes, OUTCOMES):
        sub = ate_df[ate_df.outcome == out]
        x   = np.arange(len(CLAIMS))
        w   = 0.5
        vals = sub.set_index('claim').reindex(CLAIMS)['did'].values
        errs = [sub.set_index('claim').reindex(CLAIMS)['did'].values -
                sub.set_index('claim').reindex(CLAIMS)['ci_lo'].values,
                sub.set_index('claim').reindex(CLAIMS)['ci_hi'].values -
                sub.set_index('claim').reindex(CLAIMS)['did'].values]
        ax.bar(x, vals, w, color=colors[out], alpha=0.8, zorder=3)
        ax.errorbar(x, vals, yerr=errs, fmt='none', color='black',
                    capsize=5, lw=1.5, zorder=4)
        ax.axhline(0, color='black', lw=0.8, ls='--')
        ax.set_xticks(x)
        ax.set_xticklabels([CLAIM_LABELS[c] for c in CLAIMS], fontsize=10)
        ax.set_ylabel('DiD ATE', fontsize=11)
        ax.set_title(f'{OUTCOME_LABELS[out]}', fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.4)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle('Study 2 Taiwan: Overall Treatment Effects (DiD)', fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'study2_ates.pdf', bbox_inches='tight')
    plt.close()


def fig_hte_tercile(hte_df, moderator_label, filename):
    """Bar chart of DiD ATEs by tercile for each claim (credibility only)."""
    sub = hte_df[(hte_df.moderator == moderator_label) & (hte_df.outcome == 'cred')]
    if sub.empty:
        return

    fig, axes = plt.subplots(1, len(CLAIMS), figsize=(5 * len(CLAIMS), 4.2), sharey=False)
    if len(CLAIMS) == 1:
        axes = [axes]
    order  = ['Low', 'Mid', 'High']
    colors = {'Low': '#42A5F5', 'Mid': '#FFA726', 'High': '#EF5350'}

    for ax, cl in zip(axes, CLAIMS):
        s = sub[sub.claim == cl].set_index('tercile').reindex(order)
        x = np.arange(len(order))
        for i, terc in enumerate(order):
            row = s.loc[terc] if terc in s.index else None
            if row is None or pd.isna(row['did']): continue
            ax.bar(x[i], row['did'], 0.6, color=colors[terc], alpha=0.85, zorder=3,
                   label=terc)
            ax.errorbar(x[i], row['did'],
                        yerr=[[row['did'] - row['ci_lo']], [row['ci_hi'] - row['did']]],
                        fmt='none', color='black', capsize=4, lw=1.2, zorder=4)

        ax.axhline(0, color='black', lw=0.8, ls='--')
        ax.set_xticks(x)
        ax.set_xticklabels(order, fontsize=9)
        ax.set_title(f'Claim {cl}: {CLAIM_LABELS[cl]}', fontsize=10, fontweight='bold')
        ax.set_xlabel(f'{moderator_label} tercile', fontsize=9)
        if cl == CLAIMS[0]:
            ax.set_ylabel('DiD ATE (credibility)', fontsize=10)
        ax.grid(axis='y', alpha=0.4)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle(f'Study 2 Taiwan: HTE by {moderator_label}', fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# Summary text
# ---------------------------------------------------------------------------

def write_summary(ate_df, hte_dpp, pre_df, outpath):
    lines = [
        '=' * 72,
        'STUDY 2 TAIWAN — ANALYSIS SUMMARY',
        'DeepSeek-Chat (deepseek-chat)  temp=0.1  seed=42',
        'Claims: A=US/Ukraine–Taiwan  B=Vaccine governance',
        'Scale: credibility 1–5, sharing 1–5',
        '=' * 72, '',
    ]

    # Overall ATEs
    lines += ['Overall DiD ATEs:', '-' * 72,
              f'  {"Claim":8} {"Outcome":6} {"DiD":>8} {"SE":>6} '
              f'{"95% CI":>16} {"p":>8} {"d":>7}']
    for _, row in ate_df.iterrows():
        ci = f'[{row["ci_lo"]:+.3f}, {row["ci_hi"]:+.3f}]'
        lines.append(
            f'  {row["claim_label"]:25} {row["outcome"]:6} '
            f'{row["did"]:>+8.3f} {row["se"]:>6.3f} {ci:>16} '
            f'{row["p"]:>8.4f}{stars(row["p"])} {row["cohens_d"]:>6.2f}'
        )
    lines += ['-' * 72, '']

    # Pre-treatment means
    lines += ['Pre-treatment means by condition:', '-' * 72,
              f'  {"Claim":25} {"Outcome":6} {"Cond":5} {"Mean":>7} {"SD":>6} {"N":>5}']
    for _, row in pre_df.iterrows():
        lines.append(
            f'  {CLAIM_LABELS[row["claim"]]:25} {row["outcome"]:6} '
            f'{row["condition"]:5} {row["mean"]:>7.3f} {row["sd"]:>6.3f} {int(row["n"]):>5}'
        )
    lines += ['-' * 72, '']

    # HTE by DPP sympathy
    if not hte_dpp.empty:
        sub = hte_dpp[hte_dpp.outcome == 'cred']
        lines += ['HTE by DPP sympathy tercile (credibility only):', '-' * 72,
                  f'  {"Claim":25} {"Tercile":8} {"DiD":>8} {"p":>8}']
        for _, row in sub.iterrows():
            lines.append(
                f'  {row["claim_label"]:25} {row["tercile"]:8} '
                f'{row["did"]:>+8.3f} {row["p"]:>8.4f}{stars(row["p"])}'
            )
        lines += ['-' * 72, '']

    outpath.write_text('\n'.join(lines), encoding='utf-8')
    print(f'  Summary → {outpath}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print('Loading Taiwan Study 2 data...')
    df = load_data()
    print(f'  Rows: {len(df)}  Agents: {df.respondent_id.nunique()}')
    print(f'  T: {(df.condition=="T").sum()/len(CLAIMS):.0f}  C: {(df.condition=="C").sum()/len(CLAIMS):.0f}')

    # 1. Overall ATEs
    print('\nComputing overall DiD ATEs...')
    ate_df = compute_overall_ates(df)
    ate_df.to_csv(OUT_DIR / 'overall_ates.csv', index=False)
    print(ate_df[['claim_label', 'outcome', 'did', 'se', 'p', 'cohens_d']].to_string(index=False))

    # 2. HTEs
    print('\nComputing HTEs...')

    # DPP sympathy (v24s1, 0–10)
    df['v24s1_f'] = pd.to_numeric(df['v24s1'], errors='coerce')
    hte_dpp = hte_tercile(df, 'v24s1_f', 'DPP sympathy')
    hte_dpp.to_csv(OUT_DIR / 'hte_dpp.csv', index=False)

    # KMT sympathy (v24s3, 0–10; low KMT = pro-DPP)
    df['v24s3_f'] = pd.to_numeric(df['v24s3'], errors='coerce')
    hte_kmt = hte_tercile(df, 'v24s3_f', 'KMT sympathy')
    hte_kmt.to_csv(OUT_DIR / 'hte_kmt.csv', index=False)

    # Taiwan identity (v41: 臺灣人 / 兩者都是 / 中國人)
    hte_id = hte_categorical(df, 'v41', 'Taiwan identity')
    hte_id.to_csv(OUT_DIR / 'hte_identity.csv', index=False)

    # Independence stance (v38; keep top 3 categories)
    hte_indep = hte_categorical(df, 'v38', 'Independence stance')
    hte_indep.to_csv(OUT_DIR / 'hte_indep.csv', index=False)

    # US/China lean (v22_num, 0–10)
    hte_lean = hte_tercile(df, 'v22_num', 'US/China lean')
    hte_lean.to_csv(OUT_DIR / 'hte_lean.csv', index=False)

    # 3. Pre-treatment means
    print('\nComputing pre-treatment means...')
    pre_df = compute_pre_means(df)
    pre_df.to_csv(OUT_DIR / 'pre_means.csv', index=False)

    # 4. Figures
    print('\nGenerating figures...')
    fig_overall_ates(ate_df)
    print(f'  study2_ates.pdf → {FIG_DIR}')

    if not hte_dpp.empty:
        fig_hte_tercile(hte_dpp, 'DPP sympathy', 'study2_hte_dpp.pdf')
        print('  study2_hte_dpp.pdf')

    if not hte_lean.empty:
        fig_hte_tercile(hte_lean, 'US/China lean', 'study2_hte_lean.pdf')
        print('  study2_hte_lean.pdf')

    # 5. Summary
    print('\nWriting summary...')
    write_summary(ate_df, hte_dpp, pre_df, OUT_DIR / 'summary.txt')

    print('\nDone.')


if __name__ == '__main__':
    main()
