#!/usr/bin/env python3
"""
analyse_robustness_s1.py
Three-way cross-model comparison for Study 1 UK benchmark.

Compares:
  - Human benchmark     (N=1,135 Prolific participants)
  - DeepSeek-V3 agents  (N=1,135 arch5_conf full run)
  - Claude-sonnet-4-6   (N=1,135 arch5_conf claude_robustness full run)

on ATEs (M1–M4 alignment metrics) and HTE sign patterns for Claims A, B, C.

Key questions:
  1. Do DeepSeek and Claude agree on direction vs. human (M1)?
  2. How do magnitude errors compare across models (M2/M3)?
  3. Do both models show the same M4 calibration bias direction?
  4. Is the spurious LR ideology gradient present in both models (LR HTE)?

Outputs → analysis/results_conf/
  robustness_s1_ates.csv      — ATEs: human / DeepSeek / Claude side-by-side
  robustness_s1_m4.csv        — M4 calibration bias per model
  robustness_s1_hte.csv       — LR-tercile HTE DiDs per model
  robustness_s1_summary.txt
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
SURVEY_DIR  = ROOT / 'survey'
OUT_DIR     = BASE / 'results_conf'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Data paths
HUMAN_PATH  = SURVEY_DIR / 'confirmatory_data_clean.csv'
DS_PATH     = AGENTS_DIR / 'arch5_conf' / 'results' / 'responses.csv'
CL_PATH     = AGENTS_DIR / 'arch5_conf' / 'claude_robustness' / 'responses.csv'

CLAIMS   = ['A', 'B', 'C']
OUTCOMES = ['cred', 'share']

# Tolerance bands (same as main analysis)
TAU_CRED  = 0.20
TAU_SHARE = 5.0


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


def load_human(path):
    df = pd.read_csv(path, dtype=str)
    for cl in CLAIMS:
        for out in OUTCOMES:
            diff_col = f'{out}_diff_{cl.lower()}'
            diff_col_n = f'{out}_diff_{cl.lower()}_n'
            if diff_col in df.columns:
                df[diff_col] = df[diff_col].apply(safe_float)
            elif diff_col_n in df.columns:
                df[diff_col] = df[diff_col_n].apply(safe_float)
            else:
                # Compute from pre/post columns (confirmatory data format)
                pre_col  = f'{out}_pre_{cl.lower()}_n'
                post_col = f'{out}_post_{cl.lower()}_n'
                if pre_col in df.columns and post_col in df.columns:
                    df[diff_col] = df[post_col].apply(safe_float) - df[pre_col].apply(safe_float)
                else:
                    df[diff_col] = np.nan
    return df


def load_agents(path):
    df = pd.read_csv(path, dtype=str)
    for col in ['cred_pre_agent', 'share_pre_agent',
                'cred_post_agent', 'share_post_agent',
                'cred_diff_agent', 'share_diff_agent']:
        if col in df.columns:
            df[col] = df[col].apply(safe_float)
    # Normalise condition column
    if 'condition' not in df.columns and 'treat' in df.columns:
        df['condition'] = df['treat'].apply(lambda x: 'T' if str(x) == '1' else 'C')
    return df


def human_ates(df, label):
    rows = []
    for cl in CLAIMS:
        sub_t = df[df['condition'] == 'T']
        sub_c = df[df['condition'] == 'C']
        for out in OUTCOMES:
            col = f'{out}_diff_{cl.lower()}'
            if col not in df.columns:
                col = f'{out}_diff_{cl.lower()}_n'
            diff_t = sub_t[col] if col in sub_t.columns else pd.Series([], dtype=float)
            diff_c = sub_c[col] if col in sub_c.columns else pd.Series([], dtype=float)
            res = did_ttest(diff_t, diff_c)
            rows.append({'source': label, 'claim': cl, 'outcome': out, **res})
    return pd.DataFrame(rows)


def agent_ates(df, label):
    rows = []
    for cl in CLAIMS:
        sub = df[df['claim'] == cl].copy() if 'claim' in df.columns else df.copy()
        sub_t = sub[sub['condition'] == 'T']
        sub_c = sub[sub['condition'] == 'C']
        for out in OUTCOMES:
            diff_t = sub_t[f'{out}_diff_agent']
            diff_c = sub_c[f'{out}_diff_agent']
            res = did_ttest(diff_t, diff_c)
            rows.append({'source': label, 'claim': cl, 'outcome': out, **res})
    return pd.DataFrame(rows)


def m4_bias(agent_df, human_df, label):
    """M4: mean pre-treatment agent credibility minus human pre-treatment credibility."""
    rows = []
    for cl in CLAIMS:
        ag = agent_df[agent_df['claim'] == cl] if 'claim' in agent_df.columns else agent_df
        hu_col = f'cred_pre_{cl.lower()}_n'
        if hu_col not in human_df.columns:
            hu_col = f'cred_pre_{cl.lower()}'

        agent_pre = ag['cred_pre_agent'].dropna().mean() if 'cred_pre_agent' in ag.columns else np.nan
        human_pre = human_df[hu_col].apply(safe_float).dropna().mean() if hu_col in human_df.columns else np.nan
        rows.append({
            'model': label,
            'claim': cl,
            'agent_pre_mean': round(agent_pre, 3) if not np.isnan(agent_pre) else np.nan,
            'human_pre_mean': round(human_pre, 3) if not np.isnan(human_pre) else np.nan,
            'm4_bias': round(agent_pre - human_pre, 3)
                       if not (np.isnan(agent_pre) or np.isnan(human_pre)) else np.nan,
        })
    return pd.DataFrame(rows)


def lr_hte(agent_df, human_df, label):
    """LR-tercile DiDs for credibility — checks for spurious ideology gradient."""
    rows = []
    hu_lr = human_df['q06_lr'].apply(safe_float) if 'q06_lr' in human_df.columns else None

    # For agent data: join LR from human survey
    pid_col = 'PROLIFIC_PID'
    if pid_col in agent_df.columns and hu_lr is not None:
        hu_sub = human_df[['PROLIFIC_PID', 'q06_lr']].copy()
        hu_sub['q06_lr'] = hu_sub['q06_lr'].apply(safe_float)
        ag = agent_df.merge(hu_sub, on='PROLIFIC_PID', how='left')
    else:
        ag = agent_df.copy()
        ag['q06_lr'] = np.nan

    if hu_lr is not None:
        lr_med = hu_lr.median()
        human_df = human_df.copy()
        human_df['lr_f'] = hu_lr.fillna(lr_med)
        try:
            human_df['tercile'] = pd.qcut(human_df['lr_f'], q=3,
                                           labels=['Low', 'Mid', 'High'], duplicates='drop')
        except ValueError:
            human_df['tercile'] = 'Mid'

    if 'q06_lr' in ag.columns:
        lr_med_ag = ag['q06_lr'].dropna().median()
        ag['lr_f'] = ag['q06_lr'].fillna(lr_med_ag)
        try:
            ag['tercile'] = pd.qcut(ag['lr_f'], q=3,
                                     labels=['Low', 'Mid', 'High'], duplicates='drop')
        except ValueError:
            ag['tercile'] = 'Mid'
    else:
        ag['tercile'] = 'Mid'

    for cl in CLAIMS:
        ag_cl = ag[ag['claim'] == cl] if 'claim' in ag.columns else ag
        for t in ['Low', 'Mid', 'High']:
            ag_t  = ag_cl[(ag_cl['tercile'] == t) & (ag_cl['condition'] == 'T')]
            ag_c  = ag_cl[(ag_cl['tercile'] == t) & (ag_cl['condition'] == 'C')]
            res_a = did_ttest(ag_t['cred_diff_agent'], ag_c['cred_diff_agent'])

            hu_col = f'cred_diff_{cl.lower()}_n' if f'cred_diff_{cl.lower()}_n' in human_df.columns \
                     else f'cred_diff_{cl.lower()}'
            if hu_lr is not None and hu_col in human_df.columns:
                hu_t  = human_df[(human_df['tercile'] == t) & (human_df['condition'] == 'T')]
                hu_c  = human_df[(human_df['tercile'] == t) & (human_df['condition'] == 'C')]
                res_h = did_ttest(hu_t[hu_col].apply(safe_float),
                                  hu_c[hu_col].apply(safe_float))
            else:
                res_h = dict(did=np.nan)

            rows.append({
                'model': label,
                'claim': cl,
                'tercile': t,
                'agent_did': res_a['did'],
                'human_did': res_h['did'],
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    missing = []
    if not HUMAN_PATH.exists():
        missing.append(f'Human data: {HUMAN_PATH}')
    if not DS_PATH.exists():
        missing.append(f'DeepSeek agents: {DS_PATH}')
    if not CL_PATH.exists():
        missing.append(f'Claude agents: {CL_PATH}')
    if missing:
        for m in missing:
            print(f'ERROR: Not found — {m}')
        return

    print('Loading human benchmark (N=1,135)...')
    hu_df = load_human(HUMAN_PATH)
    hu_df = hu_df[hu_df['fail_either'] == '0'] if 'fail_either' in hu_df.columns else hu_df

    print('Loading DeepSeek agents...')
    ds_df = load_agents(DS_PATH)

    print('Loading Claude agents...')
    cl_df = load_agents(CL_PATH)

    print(f'  Human N:    {len(hu_df):,}')
    print(f'  DeepSeek N: {ds_df["PROLIFIC_PID"].nunique() if "PROLIFIC_PID" in ds_df.columns else "?"} agents')
    print(f'  Claude N:   {cl_df["PROLIFIC_PID"].nunique() if "PROLIFIC_PID" in cl_df.columns else "?"} agents')

    # --- ATEs ---
    print('\nComputing ATEs...')
    hu_ates = human_ates(hu_df, 'Human_N1135')
    ds_ates = agent_ates(ds_df, 'DeepSeek_N1135')
    cl_ates = agent_ates(cl_df, 'Claude_N1135')
    ates_df = pd.concat([hu_ates, ds_ates, cl_ates], ignore_index=True)
    ates_df.to_csv(OUT_DIR / 'robustness_s1_ates.csv', index=False)

    # --- M4 calibration bias ---
    print('Computing M4 calibration bias...')
    m4_ds = m4_bias(ds_df, hu_df, 'DeepSeek')
    m4_cl = m4_bias(cl_df, hu_df, 'Claude')
    m4_df = pd.concat([m4_ds, m4_cl], ignore_index=True)
    m4_df.to_csv(OUT_DIR / 'robustness_s1_m4.csv', index=False)

    # --- LR HTE ---
    print('Computing LR-tercile HTEs...')
    hte_ds = lr_hte(ds_df, hu_df, 'DeepSeek')
    hte_cl = lr_hte(cl_df, hu_df, 'Claude')
    hte_df = pd.concat([hte_ds, hte_cl], ignore_index=True)
    hte_df.to_csv(OUT_DIR / 'robustness_s1_hte.csv', index=False)

    # --- Summary ---
    lines = ['=' * 72,
             'STUDY 1 THREE-WAY: Human / DeepSeek-V3 / claude-sonnet-4-6',
             '=' * 72, '']

    lines += ['ATEs — CREDIBILITY', '-' * 72]
    pivot_cred = ates_df[ates_df['outcome'] == 'cred'].pivot_table(
        index='claim', columns='source', values='did'
    )
    for cl in CLAIMS:
        if cl not in pivot_cred.index:
            continue
        row = pivot_cred.loc[cl]
        hu = row.get('Human_N1135', np.nan)
        ds = row.get('DeepSeek_N1135', np.nan)
        cl_v = row.get('Claude_N1135', np.nan)
        ds_sign = int(np.sign(ds) == np.sign(hu)) if not (np.isnan(ds) or np.isnan(hu)) else 'n/a'
        cl_sign = int(np.sign(cl_v) == np.sign(hu)) if not (np.isnan(cl_v) or np.isnan(hu)) else 'n/a'
        ds_m2 = abs(ds - hu) / abs(hu) if not (np.isnan(ds) or np.isnan(hu) or hu == 0) else np.nan
        cl_m2 = abs(cl_v - hu) / abs(hu) if not (np.isnan(cl_v) or np.isnan(hu) or hu == 0) else np.nan
        lines.append(
            f'  Claim {cl} | Human: {hu:+.3f} | DeepSeek: {ds:+.3f} (M2={ds_m2:.2f}, sign={ds_sign}) '
            f'| Claude: {cl_v:+.3f} (M2={cl_m2:.2f}, sign={cl_sign})'
        )

    lines += ['', 'ATEs — SHARING', '-' * 72]
    pivot_share = ates_df[ates_df['outcome'] == 'share'].pivot_table(
        index='claim', columns='source', values='did'
    )
    for cl in CLAIMS:
        if cl not in pivot_share.index:
            continue
        row = pivot_share.loc[cl]
        hu = row.get('Human_N1135', np.nan)
        ds = row.get('DeepSeek_N1135', np.nan)
        cl_v = row.get('Claude_N1135', np.nan)
        lines.append(
            f'  Claim {cl} | Human: {hu:+.3f} | DeepSeek: {ds:+.3f} | Claude: {cl_v:+.3f}'
        )

    lines += ['', 'M1 SIGN AGREEMENT (vs human)', '-' * 72]
    for out in OUTCOMES:
        pivot = ates_df[ates_df['outcome'] == out].pivot_table(
            index='claim', columns='source', values='did'
        )
        ds_agree = cl_agree = ds_n = cl_n = 0
        for cl in CLAIMS:
            if cl not in pivot.index:
                continue
            row = pivot.loc[cl]
            hu = row.get('Human_N1135', np.nan)
            ds = row.get('DeepSeek_N1135', np.nan)
            cl_v = row.get('Claude_N1135', np.nan)
            if not (np.isnan(ds) or np.isnan(hu)):
                ds_agree += int(np.sign(ds) == np.sign(hu))
                ds_n += 1
            if not (np.isnan(cl_v) or np.isnan(hu)):
                cl_agree += int(np.sign(cl_v) == np.sign(hu))
                cl_n += 1
        lines.append(f'  {out:6s}: DeepSeek {ds_agree}/{ds_n}  |  Claude {cl_agree}/{cl_n}')

    lines += ['', 'M4 CALIBRATION BIAS (agent pre-treatment − human pre-treatment)', '-' * 72]
    for _, row in m4_df.iterrows():
        lines.append(
            f'  {row["model"]} Claim {row["claim"]}: '
            f'agent={row["agent_pre_mean"]:.3f}  human={row["human_pre_mean"]:.3f}  '
            f'bias={row["m4_bias"]:+.3f}'
        )

    lines += ['', 'LR-TERCILE HTE DiDs — CREDIBILITY (spurious gradient check)', '-' * 72]
    for cl in CLAIMS:
        lines.append(f'  Claim {cl}:')
        for model, hte_d in [('DeepSeek', hte_ds), ('Claude', hte_cl)]:
            sub = hte_d[hte_d['claim'] == cl].set_index('tercile')
            parts = []
            for t in ['Low', 'Mid', 'High']:
                if t in sub.index:
                    parts.append(f'{t}={sub.loc[t, "agent_did"]:+.3f}')
            # Also show human for first model
            if model == 'DeepSeek' and 'human_did' in sub.columns:
                hparts = []
                for t in ['Low', 'Mid', 'High']:
                    if t in sub.index:
                        hparts.append(f'{t}={sub.loc[t, "human_did"]:+.3f}')
                lines.append(f'    Human  : {" ".join(hparts)}')
            lines.append(f'    {model:9s}: {" ".join(parts)}')

    lines += ['', '=' * 72,
              'Files written:',
              '  results_conf/robustness_s1_ates.csv',
              '  results_conf/robustness_s1_m4.csv',
              '  results_conf/robustness_s1_hte.csv',
              '  results_conf/robustness_s1_summary.txt',
              '=' * 72]

    text = '\n'.join(lines)
    print('\n' + text)
    with open(OUT_DIR / 'robustness_s1_summary.txt', 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
