#!/usr/bin/env python3
"""
analyse_robustness_s2_full.py
Full N=1,140 cross-model robustness analysis for Study 2 Taiwan application.

Compares:
  - DeepSeek-V3          full run  N=1,140  (study2/responses.csv)
  - claude-sonnet-4-6    full run  N=1,140  (study2/claude_full/responses.csv)

Outputs → analysis/results_conf/
  robustness_s2_full_ates.csv      — ATEs side-by-side (DeepSeek vs Claude)
  robustness_s2_full_hte.csv       — HTE tercile DiDs (DPP sympathy)
  robustness_s2_full_m4.csv        — Pre-treatment calibration bias M4
  robustness_s2_full_summary.txt   — Human-readable summary
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

BASE       = Path(__file__).parent
ROOT       = BASE.parent
AGENTS_DIR = ROOT / 'agents'
OUT_DIR    = BASE / 'results_conf'
OUT_DIR.mkdir(parents=True, exist_ok=True)

DS_PATH    = AGENTS_DIR / 'study2' / 'responses.csv'
CL_PATH    = AGENTS_DIR / 'study2' / 'claude_full' / 'responses.csv'

# DPP sympathy for HTE stratification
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
    did   = diff_t.mean() - diff_c.mean()
    se    = np.sqrt(diff_t.var(ddof=1) / len(diff_t) + diff_c.var(ddof=1) / len(diff_c))
    ci_lo = did - 1.96 * se
    ci_hi = did + 1.96 * se
    _, p_val = stats.ttest_ind(diff_t, diff_c, equal_var=False)
    pooled_sd = np.sqrt(
        ((len(diff_t) - 1) * diff_t.var(ddof=1) + (len(diff_c) - 1) * diff_c.var(ddof=1))
        / (len(diff_t) + len(diff_c) - 2)
    )
    cohens_d = did / pooled_sd if pooled_sd > 0 else np.nan
    return dict(did=did, se=se, ci_lo=ci_lo, ci_hi=ci_hi,
                p_val=p_val, cohens_d=cohens_d, n_t=len(diff_t), n_c=len(diff_c))


def load_responses(path):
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
        sub   = df[df['claim'] == cl].copy()
        sub_t = sub[sub['condition'] == 'T']
        sub_c = sub[sub['condition'] == 'C']
        for out in OUTCOMES:
            diff_t = sub_t[f'{out}_diff_agent']
            diff_c = sub_c[f'{out}_diff_agent']
            res = did_ttest(diff_t, diff_c)
            rows.append({'model': label, 'claim': cl, 'outcome': out, **res})
    return pd.DataFrame(rows)


def m4_bias(df, label):
    """Pre-treatment calibration bias: agent pre-mean (no human benchmark; report raw)."""
    rows = []
    for cl in CLAIMS:
        sub = df[df['claim'] == cl].copy()
        for out in OUTCOMES:
            pre_col = f'{out}_pre_agent'
            if pre_col in sub.columns:
                m = sub[pre_col].mean()
                rows.append({'model': label, 'claim': cl, 'outcome': out,
                             'agent_pre_mean': m, 'n': sub[pre_col].notna().sum()})
    return pd.DataFrame(rows)


def load_dpp_scores():
    if not SURVEY_SRC.exists():
        # fallback: try taiwan_personas.csv
        alt = AGENTS_DIR / 'study2' / 'taiwan_personas.csv'
        if alt.exists():
            src = pd.read_csv(alt, low_memory=False)
            if 'dpp_sympathy' in src.columns:
                src['respondent_id'] = src['respondent_id'].astype(str)
                src['dpp_score'] = src['dpp_sympathy'].apply(safe_float)
                return src[['respondent_id', 'dpp_score']]
        return pd.DataFrame(columns=['respondent_id', 'dpp_score'])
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
            ts   = sub[sub['tercile'] == t]
            ts_t = ts[ts['condition'] == 'T']
            ts_c = ts[ts['condition'] == 'C']
            res  = did_ttest(ts_t['cred_diff_agent'], ts_c['cred_diff_agent'])
            rows.append({
                'model': label, 'claim': cl, 'tercile': t,
                'did': res['did'], 'cohens_d': res['cohens_d'],
                'n_t': res['n_t'], 'n_c': res['n_c'],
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
        print(f'ERROR: Claude full responses not found at {CL_PATH}')
        print('Run phase2/agents/run_experiment_s2_claude_full.py --mode full first.')
        return

    print('Loading DeepSeek (full run, N=1140)...')
    ds_df = load_responses(DS_PATH)
    print('Loading Claude (full run, N=1140)...')
    cl_df = load_responses(CL_PATH)

    print(f'  DeepSeek agents: {ds_df["respondent_id"].nunique()}')
    print(f'  Claude agents:   {cl_df["respondent_id"].nunique()}')

    # --- ATEs ---
    print('\nComputing ATEs...')
    ds_ates = ates_for_run(ds_df, 'DeepSeek_N1140')
    cl_ates = ates_for_run(cl_df, 'Claude_N1140')
    ates_df = pd.concat([ds_ates, cl_ates], ignore_index=True)
    ates_df.to_csv(OUT_DIR / 'robustness_s2_full_ates.csv', index=False)

    # --- M4 pre-treatment bias ---
    print('Computing M4 pre-treatment bias...')
    ds_m4 = m4_bias(ds_df, 'DeepSeek_N1140')
    cl_m4 = m4_bias(cl_df, 'Claude_N1140')
    m4_df = pd.concat([ds_m4, cl_m4], ignore_index=True)
    m4_df.to_csv(OUT_DIR / 'robustness_s2_full_m4.csv', index=False)

    # --- HTE terciles ---
    print('Computing HTE terciles (DPP sympathy)...')
    dpp_df = load_dpp_scores()
    if dpp_df.empty:
        print('  WARNING: DPP sympathy scores not found; HTE analysis skipped.')
        hte_df = pd.DataFrame()
    else:
        ds_hte = hte_tercile(ds_df, 'DeepSeek_N1140', dpp_df)
        cl_hte = hte_tercile(cl_df, 'Claude_N1140',   dpp_df)
        hte_df = pd.concat([ds_hte, cl_hte], ignore_index=True)
        hte_df.to_csv(OUT_DIR / 'robustness_s2_full_hte.csv', index=False)

    # --- Summary ---
    lines = ['=' * 72,
             'STUDY 2 FULL CROSS-MODEL: DeepSeek-V3 vs claude-sonnet-4-6',
             f'  DeepSeek: {ds_df["respondent_id"].nunique()} agents',
             f'  Claude:   {cl_df["respondent_id"].nunique()} agents',
             '=' * 72, '']

    lines += ['ATEs', '-' * 72]
    pivot = ates_df.pivot_table(index=['claim', 'outcome'], columns='model', values='did')
    d_col = 'DeepSeek_N1140'
    c_col = 'Claude_N1140'
    for (cl, out), row in pivot.iterrows():
        ds_v = row.get(d_col, np.nan)
        cl_v = row.get(c_col, np.nan)
        same = (int(np.sign(ds_v) == np.sign(cl_v))
                if not (np.isnan(ds_v) or np.isnan(cl_v)) else 'n/a')
        ratio = f'{abs(cl_v / ds_v):.2f}x' if ds_v and not np.isnan(ds_v) and not np.isnan(cl_v) else 'n/a'
        lines.append(
            f'  {cl} {out:6} | DS: {ds_v:+.3f} | CL: {cl_v:+.3f} | '
            f'same_sign: {same} | CL/DS ratio: {ratio}'
        )

    # Sign agreement summary
    pairs = [(pivot.loc[(cl, out), d_col], pivot.loc[(cl, out), c_col])
             for cl in CLAIMS for out in OUTCOMES
             if (cl, out) in pivot.index]
    valid = [(d, c) for d, c in pairs if not np.isnan(d) and not np.isnan(c)]
    n_agree = sum(int(np.sign(d) == np.sign(c)) for d, c in valid)
    lines += ['', f'  M1 sign agreement: {n_agree}/{len(valid)}', '']

    lines += ['M4 PRE-TREATMENT BIAS (agent pre-mean; no human baseline for Study 2)',
              '-' * 72]
    if not m4_df.empty:
        m4_pivot = m4_df.pivot_table(index=['claim', 'outcome'], columns='model',
                                     values='agent_pre_mean')
        for (cl, out), row in m4_pivot.iterrows():
            ds_v = row.get(d_col, np.nan)
            cl_v = row.get(c_col, np.nan)
            lines.append(f'  {cl} {out:6} | DS pre: {ds_v:.3f} | CL pre: {cl_v:.3f}')
    lines += ['']

    if not hte_df.empty:
        lines += ['HTE TERCILE DiDs — CREDIBILITY (DPP sympathy)', '-' * 72]
        ds_hte_df = hte_df[hte_df['model'] == 'DeepSeek_N1140']
        cl_hte_df = hte_df[hte_df['model'] == 'Claude_N1140']
        for cl in CLAIMS:
            lines.append(f'  Claim {cl}:')
            for t in ['Low', 'Mid', 'High']:
                dr = ds_hte_df[(ds_hte_df['claim'] == cl) & (ds_hte_df['tercile'] == t)]
                cr = cl_hte_df[(cl_hte_df['claim'] == cl) & (cl_hte_df['tercile'] == t)]
                ds_d = float(dr['did'].values[0]) if not dr.empty else np.nan
                cl_d = float(cr['did'].values[0]) if not cr.empty else np.nan
                same = (int(np.sign(ds_d) == np.sign(cl_d))
                        if not (np.isnan(ds_d) or np.isnan(cl_d)) else 'n/a')
                lines.append(f'    {t:4s}: DS={ds_d:+.3f}  CL={cl_d:+.3f}  same_sign={same}')
        lines += ['']
        for cl in CLAIMS:
            lines.append(f'  Claim {cl} gradient direction (Low → Mid → High):')
            for label, hdf in [('DeepSeek', ds_hte_df), ('Claude', cl_hte_df)]:
                sub = hdf[hdf['claim'] == cl].set_index('tercile')['did']
                if {'Low', 'Mid', 'High'}.issubset(sub.index):
                    mono = ('increasing' if sub['High'] < sub['Low']
                            else ('decreasing' if sub['High'] > sub['Low'] else 'flat'))
                    lines.append(f'    {label}: Low={sub["Low"]:+.3f} Mid={sub["Mid"]:+.3f} '
                                 f'High={sub["High"]:+.3f} → {mono}')
        lines += ['']

    lines += ['=' * 72,
              'Files written:',
              '  results_conf/robustness_s2_full_ates.csv',
              '  results_conf/robustness_s2_full_m4.csv',
              '  results_conf/robustness_s2_full_hte.csv',
              '  results_conf/robustness_s2_full_summary.txt',
              '=' * 72]

    text = '\n'.join(lines)
    print('\n' + text)
    with open(OUT_DIR / 'robustness_s2_full_summary.txt', 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
