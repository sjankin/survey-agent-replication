#!/usr/bin/env python3
"""
analyse_robustness_s2.py
Cross-model robustness analysis for Study 2 Taiwan application.

Compares:
  - DeepSeek-V3 (full run, N=1140)
  - Claude-sonnet-4-6 (robustness subsample, N=200; 100T/100C)

on ATEs and HTE sign patterns for Claims A and B.

Key questions:
  1. Do DeepSeek and Claude agree on direction of ATEs (sign)?
  2. How large is the magnitude difference between models?
  3. Do both models show the same DPP sympathy HTE gradient direction?

Outputs → analysis/results_conf/
  robustness_s2_ates.csv   — ATEs side-by-side (DeepSeek vs Claude)
  robustness_s2_hte.csv    — HTE tercile DiDs (DPP sympathy)
  robustness_s2_summary.txt
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

BASE        = Path(__file__).parent
ROOT        = BASE.parent
AGENTS_DIR  = ROOT / 'agents'
OUT_DIR     = BASE / 'results_conf'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# DeepSeek full run
DS_PATH    = AGENTS_DIR / 'study2' / 'responses.csv'
# Claude robustness run
CL_PATH    = AGENTS_DIR / 'study2' / 'claude_robustness' / 'responses.csv'

# DPP sympathy scores for HTE stratification
SURVEY_SRC = ROOT.parent / 'src' / 'agent' / 'survey-data' / 'selected-repspondents.csv'

CLAIMS   = ['A', 'B']
OUTCOMES = ['cred', 'share']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_float(v):
    try:
        f = float(str(v).strip())
        return f if f == f else np.nan
    except Exception:
        return np.nan


def did_ttest(diff_t, diff_c):
    diff_t = diff_t.dropna()
    diff_c = diff_c.dropna()
    if len(diff_t) < 2 or len(diff_c) < 2:
        return dict(did=np.nan, se=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                    p_val=np.nan, cohens_d=np.nan, n_t=len(diff_t), n_c=len(diff_c))
    did    = diff_t.mean() - diff_c.mean()
    se     = np.sqrt(diff_t.var(ddof=1) / len(diff_t) + diff_c.var(ddof=1) / len(diff_c))
    ci_lo  = did - 1.96 * se
    ci_hi  = did + 1.96 * se
    _, p_val = stats.ttest_ind(diff_t, diff_c, equal_var=False)
    pooled_sd = np.sqrt(
        ((len(diff_t) - 1) * diff_t.var(ddof=1) + (len(diff_c) - 1) * diff_c.var(ddof=1))
        / (len(diff_t) + len(diff_c) - 2)
    )
    cohens_d = did / pooled_sd if pooled_sd > 0 else np.nan
    return dict(did=did, se=se, ci_lo=ci_lo, ci_hi=ci_hi,
                p_val=p_val, cohens_d=cohens_d, n_t=len(diff_t), n_c=len(diff_c))


def load_agent_responses(path):
    df = pd.read_csv(path, dtype=str)
    for col in ['cred_pre_agent', 'share_pre_agent',
                'cred_post_agent', 'share_post_agent',
                'cred_diff_agent', 'share_diff_agent']:
        if col in df.columns:
            df[col] = df[col].apply(safe_float)
    return df


def ates_for_run(df, label):
    rows = []
    for cl in CLAIMS:
        sub = df[df['claim'] == cl].copy()
        sub_t = sub[sub['condition'] == 'T']
        sub_c = sub[sub['condition'] == 'C']
        for out in OUTCOMES:
            diff_t = sub_t[f'{out}_diff_agent']
            diff_c = sub_c[f'{out}_diff_agent']
            res = did_ttest(diff_t, diff_c)
            rows.append({'model': label, 'claim': cl, 'outcome': out, **res})
    return pd.DataFrame(rows)


def load_dpp_scores():
    src = pd.read_csv(SURVEY_SRC, low_memory=False)
    src['respondent_id'] = src['id'].astype(str)
    src['dpp_score'] = src['v24s1'].apply(safe_float)
    return src[['respondent_id', 'dpp_score']]


def hte_tercile(df, label, dpp_df):
    df = df.copy()
    df['respondent_id'] = df['respondent_id'].astype(str)
    df = df.merge(dpp_df, on='respondent_id', how='left')

    rows = []
    for cl in CLAIMS:
        sub = df[df['claim'] == cl].copy()
        med = sub['dpp_score'].median()
        sub['dpp_f'] = sub['dpp_score'].fillna(med)
        try:
            sub['tercile'] = pd.qcut(sub['dpp_f'], q=3, labels=['Low', 'Mid', 'High'],
                                     duplicates='drop')
        except ValueError:
            sub['tercile'] = 'Mid'
        for t in ['Low', 'Mid', 'High']:
            ts = sub[sub['tercile'] == t]
            ts_t = ts[ts['condition'] == 'T']
            ts_c = ts[ts['condition'] == 'C']
            res = did_ttest(ts_t['cred_diff_agent'], ts_c['cred_diff_agent'])
            rows.append({
                'model': label, 'claim': cl, 'tercile': t,
                'did': res['did'], 'n_t': res['n_t'], 'n_c': res['n_c'],
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not DS_PATH.exists():
        print(f'ERROR: DeepSeek responses not found at {DS_PATH}')
        return
    if not CL_PATH.exists():
        print(f'ERROR: Claude robustness responses not found at {CL_PATH}')
        print('Run phase2/agents/run_experiment_s2_claude.py first.')
        return

    print('Loading DeepSeek (full run, N=1140)...')
    ds_df = load_agent_responses(DS_PATH)

    print('Loading Claude robustness (N=200)...')
    cl_df = load_agent_responses(CL_PATH)

    # Restrict DeepSeek to same respondent_ids as Claude for fair comparison
    cl_ids = set(cl_df['respondent_id'].astype(str).unique())
    ds_matched = ds_df[ds_df['respondent_id'].astype(str).isin(cl_ids)].copy()

    print(f'  DeepSeek full:    {ds_df["respondent_id"].nunique()} agents')
    print(f'  Claude subsample: {cl_df["respondent_id"].nunique()} agents')
    print(f'  DeepSeek matched: {ds_matched["respondent_id"].nunique()} agents')

    # --- ATEs ---
    print('\nComputing ATEs...')
    ds_full_ates    = ates_for_run(ds_df,      'DeepSeek_full_N1140')
    ds_matched_ates = ates_for_run(ds_matched, 'DeepSeek_matched_N200')
    cl_ates         = ates_for_run(cl_df,       'Claude_N200')

    ates_df = pd.concat([ds_full_ates, ds_matched_ates, cl_ates], ignore_index=True)
    ates_df.to_csv(OUT_DIR / 'robustness_s2_ates.csv', index=False)

    # --- HTE terciles ---
    print('Computing HTE terciles...')
    dpp_df = load_dpp_scores()
    ds_hte = hte_tercile(ds_df,      'DeepSeek_full',    dpp_df)
    cl_hte = hte_tercile(cl_df,       'Claude_N200',      dpp_df)
    hte_df = pd.concat([ds_hte, cl_hte], ignore_index=True)
    hte_df.to_csv(OUT_DIR / 'robustness_s2_hte.csv', index=False)

    # --- Summary ---
    lines = ['=' * 72,
             'STUDY 2 CROSS-MODEL ROBUSTNESS: DeepSeek-V3 vs claude-sonnet-4-6',
             '=' * 72, '']

    lines += ['ATEs — FULL COMPARISON', '-' * 72]
    pivot = ates_df.pivot_table(index=['claim', 'outcome'], columns='model', values='did')
    for (cl, out), row in pivot.iterrows():
        ds_full = row.get('DeepSeek_full_N1140', np.nan)
        ds_mat  = row.get('DeepSeek_matched_N200', np.nan)
        cl_v    = row.get('Claude_N200', np.nan)
        same_sign = int(np.sign(ds_full) == np.sign(cl_v)) if not np.isnan(ds_full) and not np.isnan(cl_v) else 'n/a'
        lines.append(
            f'  {cl} {out:6} | DS full: {ds_full:+.3f} | DS matched: {ds_mat:+.3f} | '
            f'Claude: {cl_v:+.3f} | Same sign DS/CL: {same_sign}'
        )

    n_claims = len(CLAIMS) * len(OUTCOMES)
    # Sign agreement between DS full and Claude
    ds_vals = [pivot.loc[(cl, out), 'DeepSeek_full_N1140']
               for cl in CLAIMS for out in OUTCOMES
               if (cl, out) in pivot.index]
    cl_vals = [pivot.loc[(cl, out), 'Claude_N200']
               for cl in CLAIMS for out in OUTCOMES
               if (cl, out) in pivot.index]
    n_sign_agree = sum(int(np.sign(d) == np.sign(c))
                       for d, c in zip(ds_vals, cl_vals)
                       if not np.isnan(d) and not np.isnan(c))
    n_valid = sum(1 for d, c in zip(ds_vals, cl_vals)
                  if not np.isnan(d) and not np.isnan(c))
    lines += ['',
              f'  Sign agreement (DeepSeek full vs Claude): {n_sign_agree}/{n_valid}',
              '']

    lines += ['HTE TERCILE DiDs — CREDIBILITY', '-' * 72]
    for cl in CLAIMS:
        lines.append(f'  Claim {cl}:')
        for t in ['Low', 'Mid', 'High']:
            ds_r = ds_hte[(ds_hte['claim'] == cl) & (ds_hte['tercile'] == t)]
            cl_r = cl_hte[(cl_hte['claim'] == cl) & (cl_hte['tercile'] == t)]
            ds_d = float(ds_r['did'].values[0]) if not ds_r.empty else np.nan
            cl_d = float(cl_r['did'].values[0]) if not cl_r.empty else np.nan
            same = int(np.sign(ds_d) == np.sign(cl_d)) if not (np.isnan(ds_d) or np.isnan(cl_d)) else 'n/a'
            lines.append(f'    {t:4s}: DS={ds_d:+.3f}  CL={cl_d:+.3f}  same_sign={same}')
    lines += ['']

    # Check whether both models show Low < Mid < High gradient
    for cl in CLAIMS:
        lines.append(f'  Claim {cl} gradient direction (Low → Mid → High):')
        for label, hte_d in [('DeepSeek', ds_hte), ('Claude', cl_hte)]:
            sub = hte_d[hte_d['claim'] == cl].set_index('tercile')['did']
            if set(['Low', 'Mid', 'High']).issubset(sub.index):
                mono = 'increasing' if sub['High'] < sub['Low'] else ('decreasing' if sub['High'] > sub['Low'] else 'flat')
                lines.append(f'    {label}: Low={sub["Low"]:+.3f} Mid={sub["Mid"]:+.3f} High={sub["High"]:+.3f} → {mono}')
    lines += ['']

    lines += ['=' * 72,
              'Files written:',
              '  results_conf/robustness_s2_ates.csv',
              '  results_conf/robustness_s2_hte.csv',
              '  results_conf/robustness_s2_summary.txt',
              '=' * 72]

    text = '\n'.join(lines)
    print('\n' + text)
    with open(OUT_DIR / 'robustness_s2_summary.txt', 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
