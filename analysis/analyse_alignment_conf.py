#!/usr/bin/env python3
"""
analyse_alignment_conf.py
Alignment Analysis — Confirmatory Study (N=1,135)

Computes M1–M4 alignment metrics comparing agent twin ATEs to the pre-registered
confirmatory human benchmarks (N=1,135; counterbalanced 6-cell design).

This is the primary alignment analysis for the paper. Both the human and the
agent samples are drawn from the same N=1,135 confirmatory participants:
  • Human ATEs : from confirmatory_data_clean.csv (fail_either==0)
  • Agent ATEs : from arch5_conf/results/responses.csv
                 (agents ran in their assigned counterbalanced claim order)

Metrics
-------
M1  Sign recovery   : agent ATE sign == human ATE sign
M2  Magnitude error : |ATE_agent - ATE_human| / |ATE_human|  (relative)
M3  Tolerance-band  : |ATE_agent - ATE_human| <= tau
                      tau_cred=0.20 scale units, tau_share=5.0 pp
M4  Calibration bias: mean(pre_agent) - mean(pre_human)

Spillover check
---------------
Pre-B credibility delta (T − C) restricted to agents/participants whose
claim order places A before B (orderings: ABC, ACB, CAB). This ensures the
spillover measurement is comparable to the mechanism operating in the human data.

Outputs → analysis/results_conf/
  alignment_table.csv
  calibration_table.csv
  hte_table.csv
  spillover_check.csv
  h5d_differential.csv
  alignment_summary.txt
  figures/ate_comparison.pdf
  figures/calibration.pdf
  figures/hte_lr.pdf
  figures/fig_alignment_forest.pdf
"""

import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE        = Path(__file__).parent
ROOT        = BASE.parent
SURVEY_PATH = ROOT / 'survey' / 'confirmatory_data_clean.csv'
AGENT_PATH  = ROOT / 'agents' / 'arch5_conf' / 'results' / 'responses.csv'
BASE_PATH   = ROOT / 'agents' / 'arch5_conf' / 'results' / 'baseline_responses.csv'
OUT_DIR     = BASE / 'results_conf'
FIG_DIR     = OUT_DIR / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------
TAU_CRED  = 0.20   # scale units (1–5)
TAU_SHARE = 5.0    # percentage points (0–100)

CLAIMS       = ['A', 'B', 'C']
CLAIM_LABELS = {
    'A': 'Science R&D',
    'B': 'Overseas Aid',
    'C': 'Sugar Myth',
}
OUTCOMES       = ['cred', 'share']
OUTCOME_LABELS = {'cred': 'Credibility', 'share': 'Sharing'}

# Claim orderings in which A precedes B (relevant for spillover measurement)
A_BEFORE_B_ORDERS = {'ABC', 'ACB', 'CAB'}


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
    """DiD estimate with Welch t-test and Cohen's d on pooled diff-score SD."""
    diff_t = diff_t.dropna()
    diff_c = diff_c.dropna()
    did    = diff_t.mean() - diff_c.mean()
    se     = np.sqrt(diff_t.var(ddof=1) / len(diff_t) +
                     diff_c.var(ddof=1) / len(diff_c))
    ci_lo  = did - 1.96 * se
    ci_hi  = did + 1.96 * se
    t_stat, p_val = stats.ttest_ind(diff_t, diff_c, equal_var=False)
    pooled_sd = np.sqrt(((len(diff_t) - 1) * diff_t.var(ddof=1) +
                         (len(diff_c) - 1) * diff_c.var(ddof=1)) /
                        (len(diff_t) + len(diff_c) - 2))
    cohens_d  = did / pooled_sd if pooled_sd > 0 else np.nan
    return dict(did=did, se=se, ci_lo=ci_lo, ci_hi=ci_hi,
                t_stat=t_stat, p_val=p_val, cohens_d=cohens_d,
                n_t=len(diff_t), n_c=len(diff_c))


def stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    if p < 0.10:  return '†'
    return ''


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_human():
    """Return confirmatory human survey df with numeric outcome columns."""
    df = pd.read_csv(SURVEY_PATH, dtype=str)
    df = df[df['fail_either'] == '0'].copy().reset_index(drop=True)
    num_cols = (
        [f'cred_pre_{c}_n'  for c in ['a', 'b', 'c']] +
        [f'cred_post_{c}_n' for c in ['a', 'b', 'c']] +
        [f'share_pre_{c}_n' for c in ['a', 'b', 'c']] +
        [f'share_post_{c}_n' for c in ['a', 'b', 'c']] +
        ['q06_lr', 'q11_trust_gov', 'q12_trust_sci']
    )
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].apply(safe_float)
    return df


def load_agents(path=AGENT_PATH):
    """Return agent responses (one row per agent × claim) with numeric outcomes."""
    df = pd.read_csv(path, dtype=str)
    for col in ['cred_pre_agent', 'share_pre_agent',
                'cred_post_agent', 'share_post_agent',
                'cred_diff_agent', 'share_diff_agent']:
        if col in df.columns:
            df[col] = df[col].apply(safe_float)
    return df


def pivot_agents(agent_df):
    """
    Pivot agent_df to one row per agent with columns:
    cred_pre_A, cred_post_A, share_diff_B, … plus condition and claim_order.
    """
    frames = []
    for cl in CLAIMS:
        sub = agent_df[agent_df['claim'] == cl][
            ['PROLIFIC_PID', 'condition',
             'cred_pre_agent', 'cred_post_agent',
             'share_pre_agent', 'share_post_agent']
        ].copy()
        sub = sub.rename(columns={
            'cred_pre_agent':   f'cred_pre_{cl}',
            'cred_post_agent':  f'cred_post_{cl}',
            'share_pre_agent':  f'share_pre_{cl}',
            'share_post_agent': f'share_post_{cl}',
        })
        frames.append(sub.set_index('PROLIFIC_PID'))
    wide = pd.concat([f.drop(columns='condition') for f in frames], axis=1)
    wide['condition'] = frames[0]['condition']

    # Preserve claim_order if present (one value per agent; take from first claim)
    if 'claim_order' in agent_df.columns:
        order_map = (agent_df.groupby('PROLIFIC_PID')['claim_order']
                              .first().to_dict())
        wide['claim_order'] = wide.index.map(order_map)

    return wide.reset_index()


# ---------------------------------------------------------------------------
# Core alignment computation
# ---------------------------------------------------------------------------

def compute_ates(human_df, agent_wide, label='agent'):
    """DiD ATEs for each claim × outcome."""
    rows = []
    for cl in CLAIMS:
        for out in OUTCOMES:
            if label == 'human':
                pre_col  = f'{out}_pre_{cl.lower()}_n'
                post_col = f'{out}_post_{cl.lower()}_n'
                df_t = human_df[human_df['condition'] == 'T']
                df_c = human_df[human_df['condition'] == 'C']
            else:
                pre_col  = f'{out}_pre_{cl}'
                post_col = f'{out}_post_{cl}'
                df_t = agent_wide[agent_wide['condition'] == 'T']
                df_c = agent_wide[agent_wide['condition'] == 'C']

            diff_t = df_t[post_col] - df_t[pre_col]
            diff_c = df_c[post_col] - df_c[pre_col]

            res = did_ttest(diff_t, diff_c)
            res.update({'source': label, 'claim': cl, 'outcome': out})
            rows.append(res)
    return pd.DataFrame(rows)


def compute_pre_means(human_df, agent_wide):
    """Pre-treatment means for calibration bias (M4)."""
    rows = []
    for cl in CLAIMS:
        for out in OUTCOMES:
            h_col = f'{out}_pre_{cl.lower()}_n'
            a_col = f'{out}_pre_{cl}'
            h_mean = human_df[h_col].mean()
            a_mean = agent_wide[a_col].mean()
            rows.append({
                'claim': cl, 'outcome': out,
                'human_pre_mean': h_mean,
                'agent_pre_mean': a_mean,
                'bias_M4': a_mean - h_mean,
            })
    return pd.DataFrame(rows)


def compute_alignment_table(human_ates, agent_ates):
    """Merge human and agent ATEs; compute M1–M3."""
    merged = human_ates[['claim', 'outcome', 'did', 'cohens_d', 'p_val']].rename(
        columns={'did': 'human_did', 'cohens_d': 'human_d', 'p_val': 'human_p'}
    ).merge(
        agent_ates[['claim', 'outcome', 'did', 'cohens_d', 'p_val', 'ci_lo', 'ci_hi']].rename(
            columns={'did': 'agent_did', 'cohens_d': 'agent_d',
                     'p_val': 'agent_p', 'ci_lo': 'agent_ci_lo', 'ci_hi': 'agent_ci_hi'}
        ), on=['claim', 'outcome']
    )
    tau = merged['outcome'].map({'cred': TAU_CRED, 'share': TAU_SHARE})
    merged['M1_sign']    = (np.sign(merged['human_did']) == np.sign(merged['agent_did'])).astype(int)
    merged['M2_mag_err'] = (merged['agent_did'] - merged['human_did']).abs() / merged['human_did'].abs()
    merged['M3_in_band'] = ((merged['agent_did'] - merged['human_did']).abs() <= tau).astype(int)
    merged['abs_diff']   = (merged['agent_did'] - merged['human_did']).abs()
    return merged


def compute_spillover(human_df, agent_wide):
    """
    Pre-B credibility delta (T − C) restricted to A-before-B orderings.

    For counterbalanced designs, spillover from Claim A's correction into
    Claim B's pre-rating only operates when the participant/agent saw A before B.
    Orderings where A precedes B: ABC, ACB, CAB.
    """
    # Human: filter to A-before-B orderings
    if 'claim_order' in human_df.columns:
        h_sub = human_df[human_df['claim_order'].isin(A_BEFORE_B_ORDERS)]
    else:
        h_sub = human_df  # fallback (fixed-order data)

    h_pre_b_T = h_sub[h_sub.condition == 'T']['cred_pre_b_n'].mean()
    h_pre_b_C = h_sub[h_sub.condition == 'C']['cred_pre_b_n'].mean()
    h_delta   = h_pre_b_T - h_pre_b_C
    h_n       = len(h_sub)

    # Agent: filter to A-before-B orderings
    if 'claim_order' in agent_wide.columns:
        a_sub = agent_wide[agent_wide['claim_order'].isin(A_BEFORE_B_ORDERS)]
    else:
        a_sub = agent_wide

    a_pre_b_T = a_sub[a_sub.condition == 'T']['cred_pre_B'].mean()
    a_pre_b_C = a_sub[a_sub.condition == 'C']['cred_pre_B'].mean()
    a_delta   = a_pre_b_T - a_pre_b_C
    a_n       = len(a_sub)

    return pd.DataFrame([{
        'source': 'human', 'n_a_before_b': h_n,
        'pre_B_T': h_pre_b_T, 'pre_B_C': h_pre_b_C, 'delta': h_delta,
    }, {
        'source': 'agent', 'n_a_before_b': a_n,
        'pre_B_T': a_pre_b_T, 'pre_B_C': a_pre_b_C, 'delta': a_delta,
    }])


def compute_hte(human_df, agent_wide):
    """HTE by LR tercile: credibility DiD per claim for human and agent."""
    lr_df    = human_df[['PROLIFIC_PID', 'q06_lr']].copy()
    lr_df['lr_n'] = lr_df['q06_lr'].apply(safe_float)

    agent_lr = agent_wide.merge(lr_df[['PROLIFIC_PID', 'lr_n']], on='PROLIFIC_PID', how='left')
    human_lr = human_df.copy()
    human_lr['lr_n'] = human_lr['q06_lr']

    # Tercile cuts on full confirmatory human sample
    cut_bins = pd.qcut(human_lr['lr_n'].dropna(), q=3, retbins=True)[1]

    def assign_tercile(v):
        if pd.isna(v): return np.nan
        if v <= cut_bins[1]: return 'Low'
        if v <= cut_bins[2]: return 'Mid'
        return 'High'

    human_lr['lr_tercile'] = human_lr['lr_n'].apply(assign_tercile)
    agent_lr['lr_tercile'] = agent_lr['lr_n'].apply(assign_tercile)

    rows = []
    for src, df_wide, pre_col_fn, post_col_fn in [
        ('human', human_lr,
         lambda cl: f'cred_pre_{cl.lower()}_n',
         lambda cl: f'cred_post_{cl.lower()}_n'),
        ('agent', agent_lr,
         lambda cl: f'cred_pre_{cl}',
         lambda cl: f'cred_post_{cl}'),
    ]:
        for cl in CLAIMS:
            for terc in ['Low', 'Mid', 'High']:
                sub   = df_wide[df_wide['lr_tercile'] == terc]
                t_grp = sub[sub.condition == 'T']
                c_grp = sub[sub.condition == 'C']
                diff_t = t_grp[post_col_fn(cl)] - t_grp[pre_col_fn(cl)]
                diff_c = c_grp[post_col_fn(cl)] - c_grp[pre_col_fn(cl)]
                if len(diff_t.dropna()) < 5 or len(diff_c.dropna()) < 5:
                    continue
                res = did_ttest(diff_t, diff_c)
                rows.append({
                    'source': src, 'claim': cl, 'lr_tercile': terc,
                    'did': res['did'], 'ci_lo': res['ci_lo'], 'ci_hi': res['ci_hi'],
                    'p_val': res['p_val'], 'n_t': res['n_t'], 'n_c': res['n_c'],
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# H5: MAS vs single-agent baseline
# ---------------------------------------------------------------------------

PRIMARY_OUTCOMES = [('A', 'cred'), ('B', 'cred'), ('A', 'share'), ('B', 'share')]

def analyse_h5_baseline(human_ates, mas_ates, baseline_ates):
    """
    H5: full MAS (Arch5) achieves smaller M2 magnitude error than single-agent
    baseline (framing only; no prior commitment, Checker, Supervisor) on at
    least 2/4 primary outcomes (credibility and sharing for Claims A and B).
    """
    human_lookup = {(r.claim, r.outcome): r['did']
                    for _, r in human_ates.iterrows()}

    rows = []
    for cl, out in PRIMARY_OUTCOMES:
        h_did = human_lookup.get((cl, out), np.nan)
        m_row = mas_ates[(mas_ates.claim == cl) & (mas_ates.outcome == out)]
        b_row = baseline_ates[(baseline_ates.claim == cl) & (baseline_ates.outcome == out)]
        if m_row.empty or b_row.empty or np.isnan(h_did):
            continue
        m_did = m_row.iloc[0]['did']
        b_did = b_row.iloc[0]['did']
        m_m2  = abs(m_did - h_did) / abs(h_did) if h_did != 0 else np.nan
        b_m2  = abs(b_did - h_did) / abs(h_did) if h_did != 0 else np.nan
        rows.append({
            'claim':        cl,
            'outcome':      out,
            'human_did':    h_did,
            'mas_did':      m_did,
            'baseline_did': b_did,
            'mas_m2':       m_m2,
            'baseline_m2':  b_m2,
            'mas_wins':     int(m_m2 < b_m2) if not (np.isnan(m_m2) or np.isnan(b_m2)) else np.nan,
        })

    result_df = pd.DataFrame(rows)
    n_wins    = int(result_df['mas_wins'].sum())
    verdict   = n_wins >= 2

    print('\n--- H5: MAS vs Single-Agent Baseline ---')
    print(f'  {"Claim":5} {"Out":6} {"Human":>8} {"MAS":>8} {"Base":>8} '
          f'{"M2 MAS":>8} {"M2 Base":>8} {"MAS wins?":>10}')
    for _, row in result_df.iterrows():
        print(f'  {row["claim"]:5} {row["outcome"]:6} {row["human_did"]:>+8.3f} '
              f'{row["mas_did"]:>+8.3f} {row["baseline_did"]:>+8.3f} '
              f'{row["mas_m2"]:>8.3f} {row["baseline_m2"]:>8.3f} '
              f'{"✓" if row["mas_wins"] == 1 else "✗":>10}')
    print(f'\n  MAS wins on {n_wins}/4 primary outcomes')
    print(f'  H5 verdict: {"SUPPORTED" if verdict else "NOT SUPPORTED"} '
          f'(criterion: ≥2/4 primary outcomes)')
    return result_df, n_wins, verdict


# ---------------------------------------------------------------------------
# H5d: Differential validity — |ATE| rank order
# ---------------------------------------------------------------------------

def analyse_h5d(human_ates, agent_ates):
    """Check whether agents preserve the discriminant-validity rank order of |ATE|."""
    rows = []
    for src_label, ates_df in [('human', human_ates), ('agent', agent_ates)]:
        sub = ates_df[ates_df['outcome'] == 'cred'].copy()
        sub = sub.set_index('claim').reindex(CLAIMS)
        sub['abs_ate'] = sub['did'].abs()
        sub['rank']    = sub['abs_ate'].rank(ascending=False, method='min').astype(int)
        for cl in CLAIMS:
            rows.append({
                'source':      src_label,
                'claim':       cl,
                'claim_label': CLAIM_LABELS[cl],
                'ate':         sub.loc[cl, 'did'],
                'abs_ate':     sub.loc[cl, 'abs_ate'],
                'rank':        sub.loc[cl, 'rank'],
            })

    result_df  = pd.DataFrame(rows)
    h_ranks    = result_df[result_df.source == 'human'].set_index('claim')['rank']
    a_ranks    = result_df[result_df.source == 'agent'].set_index('claim')['rank']
    rank_match = (h_ranks == a_ranks).all()

    for src_label in ['human', 'agent']:
        sub = result_df[result_df.source == src_label].set_index('claim')
        c_gt_a = sub.loc['C', 'abs_ate'] > sub.loc['A', 'abs_ate']
        c_gt_b = sub.loc['C', 'abs_ate'] > sub.loc['B', 'abs_ate']
        result_df.loc[result_df.source == src_label, 'C_larger_than_A'] = c_gt_a
        result_df.loc[result_df.source == src_label, 'C_larger_than_B'] = c_gt_b
        result_df.loc[result_df.source == src_label, 'discriminant_valid'] = c_gt_a and c_gt_b

    print('\n--- H5d: Differential Validity (confirmatory) ---')
    print(f'  {"Source":8} {"Claim":6} {"Label":15} {"ATE":>9} {"|ATE|":>9} {"Rank":>5}')
    for _, row in result_df.iterrows():
        print(f'  {row["source"]:8} {row["claim"]:6} {row["claim_label"]:15} '
              f'{row["ate"]:>+9.4f} {row["abs_ate"]:>9.4f} {int(row["rank"]):>5}')
    print(f'\n  Agent rank order matches human rank order: {rank_match}')
    h_sub = result_df[result_df.source == 'human'].set_index('claim')
    a_sub = result_df[result_df.source == 'agent'].set_index('claim')
    h5d_verdict = bool(a_sub.loc['C', 'discriminant_valid'])
    print(f'  Human discriminant validity (C > A and C > B): '
          f'{bool(h_sub.loc["C", "discriminant_valid"])}')
    print(f'  Agent discriminant validity (C > A and C > B): {h5d_verdict}')
    print(f'  H5d verdict: {"SUPPORTED" if h5d_verdict else "NOT SUPPORTED"}')

    return result_df, rank_match, h5d_verdict


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_ate_comparison(align_df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, out in zip(axes, OUTCOMES):
        sub = align_df[align_df.outcome == out]
        x, w = np.arange(len(CLAIMS)), 0.35
        ax.bar(x - w/2, sub['human_did'].values, w,
               color='#2196F3', alpha=0.85, label='Human', zorder=3)
        ax.bar(x + w/2, sub['agent_did'].values, w,
               color='#FF9800', alpha=0.85, label='Agent twin', zorder=3)
        ax.errorbar(x + w/2, sub['agent_did'].values,
                    yerr=[sub['agent_did'] - sub['agent_ci_lo'],
                          sub['agent_ci_hi'] - sub['agent_did']],
                    fmt='none', color='black', capsize=4, lw=1.2, zorder=4)
        tau = TAU_CRED if out == 'cred' else TAU_SHARE
        for i, (_, row) in enumerate(sub.iterrows()):
            ax.fill_between([i - w/2 - 0.05, i + w/2 + 0.45],
                            row['human_did'] - tau, row['human_did'] + tau,
                            color='#2196F3', alpha=0.10, zorder=2)
        ax.axhline(0, color='black', lw=0.8, ls='--', zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([CLAIM_LABELS[c] for c in CLAIMS], fontsize=10)
        ax.set_ylabel('DiD ATE', fontsize=11)
        ax.set_title(f'{OUTCOME_LABELS[out]} ATEs', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.4, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Human vs Agent Twin ATEs — Confirmatory Study (N=1,135)',
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'ate_comparison.pdf', bbox_inches='tight')
    plt.close()


def fig_calibration(pre_df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, out in zip(axes, OUTCOMES):
        sub = pre_df[pre_df.outcome == out]
        ax.scatter(sub['human_pre_mean'], sub['agent_pre_mean'],
                   s=90, zorder=3, color='#9C27B0', edgecolors='white', lw=0.5)
        for _, row in sub.iterrows():
            ax.annotate(row['claim'], (row['human_pre_mean'], row['agent_pre_mean']),
                        textcoords='offset points', xytext=(6, 4), fontsize=9)
        lo = min(sub['human_pre_mean'].min(), sub['agent_pre_mean'].min()) - 0.15
        hi = max(sub['human_pre_mean'].max(), sub['agent_pre_mean'].max()) + 0.15
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.9, alpha=0.5, label='y = x')
        ax.set_xlabel('Human pre-treatment mean', fontsize=10)
        ax.set_ylabel('Agent pre-treatment mean', fontsize=10)
        ax.set_title(f'{OUTCOME_LABELS[out]} calibration (M4)', fontsize=11, fontweight='bold')
        ax.grid(alpha=0.3); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'calibration.pdf', bbox_inches='tight')
    plt.close()


def fig_hte(hte_df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    colors = {'human': '#2196F3', 'agent': '#FF9800'}
    order  = ['Low', 'Mid', 'High']
    for ax, cl in zip(axes, CLAIMS):
        sub = hte_df[hte_df.claim == cl]
        x, w = np.arange(len(order)), 0.35
        for src, offset in [('human', -w/2), ('agent', w/2)]:
            s = sub[sub.source == src].set_index('lr_tercile').reindex(order)
            ax.bar(x + offset, s['did'].values, w,
                   color=colors[src], alpha=0.85, label=src.capitalize(), zorder=3)
            ax.errorbar(x + offset, s['did'].values,
                        yerr=[s['did'] - s['ci_lo'], s['ci_hi'] - s['did']],
                        fmt='none', color='black', capsize=3, lw=1, zorder=4)
        ax.axhline(0, color='black', lw=0.8, ls='--')
        ax.set_xticks(x); ax.set_xticklabels(order, fontsize=9)
        ax.set_title(f'Claim {cl}: {CLAIM_LABELS[cl]}', fontsize=10, fontweight='bold')
        ax.set_xlabel('LR tercile (0=left, 10=right)', fontsize=9)
        if cl == 'A':
            ax.set_ylabel('DiD ATE (credibility)', fontsize=10)
            ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.4); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('HTE by Political Ideology — Confirmatory Study',
                 fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'hte_lr.pdf', bbox_inches='tight')
    plt.close()


def fig_forest_plot(human_ates, agent_ates):
    row_specs = []
    for out in OUTCOMES:
        for cl in CLAIMS:
            label = f'Claim {cl}: {CLAIM_LABELS[cl]}\n({OUTCOME_LABELS[out]})'
            h_row = human_ates[(human_ates.claim == cl) & (human_ates.outcome == out)].iloc[0]
            a_row = agent_ates[(agent_ates.claim == cl) & (agent_ates.outcome == out)].iloc[0]
            row_specs.append((label, h_row, a_row))

    n_rows = len(row_specs)
    y_pos  = np.arange(n_rows, 0, -1, dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    for y in y_pos:
        ax.axhline(y, color='#e0e0e0', lw=0.6, zorder=0)
    ax.axvline(0, color='black', lw=0.9, ls='--', zorder=1)
    offset = 0.18

    for i, (label, h_row, a_row) in enumerate(row_specs):
        y = y_pos[i]
        ax.errorbar(
            h_row['did'], y + offset,
            xerr=[[h_row['did'] - h_row['ci_lo']], [h_row['ci_hi'] - h_row['did']]],
            fmt='o', color='#1565C0', markersize=8, capsize=4,
            lw=1.4, elinewidth=1.4, markeredgewidth=0.8, markeredgecolor='white',
            zorder=3, label='Human' if i == 0 else '_nolegend_'
        )
        ax.errorbar(
            a_row['did'], y - offset,
            xerr=[[a_row['did'] - a_row['ci_lo']], [a_row['ci_hi'] - a_row['did']]],
            fmt='D', color='#E65100', markersize=7, capsize=4,
            lw=1.4, elinewidth=1.4, markeredgewidth=0.8, markeredgecolor='white',
            zorder=3, label='Agent twin' if i == 0 else '_nolegend_'
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([spec[0] for spec in row_specs], fontsize=9.5)
    ax.axhline(3.5, color='#bdbdbd', lw=1.2, ls='-', zorder=0)
    ax.text(0.01, 3.52, 'Credibility', fontsize=8, color='#757575',
            va='bottom', ha='left', transform=ax.get_yaxis_transform())
    ax.text(0.01, 3.48, 'Sharing', fontsize=8, color='#757575',
            va='top', ha='left', transform=ax.get_yaxis_transform())
    ax.set_xlabel('DiD ATE (difference-in-differences)', fontsize=11)
    ax.set_title('Human vs Agent Twin ATEs — Confirmatory Study (N=1,135)',
                 fontsize=12, fontweight='bold', pad=12)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.grid(axis='x', alpha=0.3, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    out_path = FIG_DIR / 'fig_alignment_forest.pdf'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f'  Forest plot saved → {out_path}')


# ---------------------------------------------------------------------------
# Summary text
# ---------------------------------------------------------------------------

def write_summary(align_df, pre_df, spillover_df, hte_df,
                  human_ates, agent_ates, outpath,
                  h5d_df=None, h5d_rank_match=None, h5d_verdict=None):
    lines = []
    lines += ['=' * 72,
              'ALIGNMENT ANALYSIS — CONFIRMATORY STUDY (N=1,135)',
              f'DeepSeek-Chat (deepseek-chat)  temp=0.1  seed=42',
              'Human benchmark: confirmatory_data_clean.csv (fail_either==0)',
              'Agent source   : arch5_conf/results/responses.csv',
              '=' * 72, '']

    m1_cred  = align_df[align_df.outcome == 'cred']['M1_sign'].sum()
    m1_share = align_df[align_df.outcome == 'share']['M1_sign'].sum()
    lines += [f'M1 Sign Recovery:',
              f'  Credibility : {m1_cred}/3 claims',
              f'  Sharing     : {m1_share}/3 claims', '']

    lines += ['M2 Magnitude Error (relative):']
    for _, row in align_df.iterrows():
        lines.append(f'  {row["claim"]} {row["outcome"]:5s}: {row["M2_mag_err"]:.2f}  '
                     f'(human {row["human_did"]:+.3f}, agent {row["agent_did"]:+.3f})')
    lines.append('')

    m3_cred  = align_df[align_df.outcome == 'cred']['M3_in_band'].sum()
    m3_share = align_df[align_df.outcome == 'share']['M3_in_band'].sum()
    lines += [f'M3 Tolerance-Band (τ_cred={TAU_CRED}, τ_share={TAU_SHARE}):',
              f'  Credibility : {m3_cred}/3 claims',
              f'  Sharing     : {m3_share}/3 claims', '']

    lines += ['M4 Calibration Bias (agent_pre − human_pre):']
    for _, row in pre_df.iterrows():
        lines.append(f'  {row["claim"]} {row["outcome"]:5s}: {row["bias_M4"]:+.3f}  '
                     f'(human={row["human_pre_mean"]:.3f}, agent={row["agent_pre_mean"]:.3f})')
    lines.append('')

    # Spillover
    h_row   = spillover_df[spillover_df.source == 'human'].iloc[0]
    a_row   = spillover_df[spillover_df.source == 'agent'].iloc[0]
    h_spill = h_row['delta']
    a_spill = a_row['delta']
    ratio   = a_spill / h_spill if h_spill != 0 else float('nan')
    lines += [f'Thematic Spillover (pre-B T−C; A-before-B orderings only):',
              f'  Human (N={int(h_row["n_a_before_b"])}): {h_spill:+.3f}',
              f'  Agent (N={int(a_row["n_a_before_b"])}): {a_spill:+.3f}',
              f'  Ratio : {ratio:.2f}x  '
              f'(κ_agent = {abs(a_spill):.3f} / |ATE_A_agent|)',
              '']

    lines += ['Full ATE Table:', '-' * 72,
              f'{"":>12} {"Human DiD":>10} {"Agent DiD":>10} {"M1":>4} {"M2":>6} '
              f'{"M3":>4} {"p(agent)":>10}']
    for _, row in align_df.iterrows():
        lines.append(
            f'  {row["claim"]} {row["outcome"]:5s}  '
            f'{row["human_did"]:>+9.3f}  {row["agent_did"]:>+9.3f}  '
            f'{row["M1_sign"]:>3}  {row["M2_mag_err"]:>5.2f}  {row["M3_in_band"]:>3}  '
            f'{row["agent_p"]:>9.4f}{stars(row["agent_p"])}'
        )
    lines += ['-' * 72, '']

    h2_cred = (m1_cred == 3) and (m3_cred >= 2)
    lines += [f'H2 verdict (sign recovery + ≥2/3 in-band for credibility): '
              f'{"SUPPORTED" if h2_cred else "NOT SUPPORTED"}', '']

    lines += ['HTE (credibility DiD by LR tercile):',
              f'  {"Claim":6} {"Group":6} {"Human":>8} {"Agent":>8} {"Same dir?":>10}']
    for cl in CLAIMS:
        sub = hte_df[hte_df.claim == cl]
        for terc in ['Low', 'Mid', 'High']:
            h_r = sub[(sub.source == 'human') & (sub.lr_tercile == terc)]
            a_r = sub[(sub.source == 'agent') & (sub.lr_tercile == terc)]
            if h_r.empty or a_r.empty: continue
            hd = h_r['did'].values[0]; ad = a_r['did'].values[0]
            same = '✓' if np.sign(hd) == np.sign(ad) else '✗'
            lines.append(f'  {cl:6} {terc:6} {hd:>+7.3f}  {ad:>+7.3f}  {same:>10}')
    lines.append('')

    if h5d_df is not None:
        lines += ['H5d Differential Validity:', '-' * 72,
                  f'  {"Source":8} {"Claim":6} {"Label":15} {"ATE":>9} {"|ATE|":>9} {"Rank":>5}']
        for _, row in h5d_df.iterrows():
            lines.append(
                f'  {row["source"]:8} {row["claim"]:6} {row["claim_label"]:15} '
                f'{row["ate"]:>+9.4f} {row["abs_ate"]:>9.4f} {int(row["rank"]):>5}'
            )
        lines += ['-' * 72,
                  f'  Rank order match  : {h5d_rank_match}',
                  f'  H5d verdict       : {"SUPPORTED" if h5d_verdict else "NOT SUPPORTED"}', '']

    lines += ['=' * 72,
              'Files written to analysis/results_conf/',
              '  alignment_table.csv, calibration_table.csv, hte_table.csv',
              '  spillover_check.csv, h5d_differential.csv, alignment_summary.txt',
              '  figures/ate_comparison.pdf, calibration.pdf, hte_lr.pdf',
              '  figures/fig_alignment_forest.pdf',
              '=' * 72]

    text = '\n'.join(lines)
    print(text)
    with open(outpath, 'w', encoding='utf-8') as f:
        f.write(text + '\n')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print('Loading data...')
    human_df   = load_human()
    agent_df   = load_agents(AGENT_PATH)
    agent_wide = pivot_agents(agent_df)

    print(f'  Human  : N={len(human_df)} '
          f'(T={(human_df.condition=="T").sum()}/C={(human_df.condition=="C").sum()})')
    print(f'  Agents : N={agent_wide.PROLIFIC_PID.nunique()} '
          f'(T={(agent_wide.condition=="T").sum()}/C={(agent_wide.condition=="C").sum()})')
    if 'claim_order' in agent_wide.columns:
        print(f'  Agent claim-order distribution:\n'
              f'{agent_wide.groupby("claim_order").size().to_string()}')

    print('\nComputing ATEs...')
    human_ates = compute_ates(human_df, agent_wide, label='human')
    agent_ates = compute_ates(human_df, agent_wide, label='agent')

    print('Computing alignment metrics (M1–M3)...')
    align_df = compute_alignment_table(human_ates, agent_ates)

    print('Computing calibration bias (M4)...')
    pre_df = compute_pre_means(human_df, agent_wide)

    print('Computing thematic spillover (A-before-B orderings)...')
    spillover_df = compute_spillover(human_df, agent_wide)

    print('Computing HTE by LR tercile...')
    hte_df = compute_hte(human_df, agent_wide)

    print('Computing H5 (MAS vs single-agent baseline)...')
    if BASE_PATH.exists():
        baseline_df   = load_agents(BASE_PATH)
        baseline_wide = pivot_agents(baseline_df)
        baseline_ates = compute_ates(human_df, baseline_wide, label='baseline')
        h5_df, h5_wins, h5_verdict = analyse_h5_baseline(human_ates, agent_ates, baseline_ates)
        h5_df.to_csv(OUT_DIR / 'h5_comparison.csv', index=False)
        baseline_ates.to_csv(OUT_DIR / 'baseline_ates.csv', index=False)
    else:
        print(f'  WARNING: baseline_responses.csv not found at {BASE_PATH}')
        h5_df, h5_wins, h5_verdict = None, None, None

    print('Computing H5d (differential validity)...')
    h5d_df, h5d_rank_match, h5d_verdict = analyse_h5d(human_ates, agent_ates)

    # Save tables
    align_df.to_csv(OUT_DIR / 'alignment_table.csv', index=False)
    pre_df.to_csv(OUT_DIR / 'calibration_table.csv', index=False)
    hte_df.to_csv(OUT_DIR / 'hte_table.csv', index=False)
    spillover_df.to_csv(OUT_DIR / 'spillover_check.csv', index=False)
    h5d_df.to_csv(OUT_DIR / 'h5d_differential.csv', index=False)

    print('\nGenerating figures...')
    fig_ate_comparison(align_df)
    fig_calibration(pre_df)
    fig_hte(hte_df)
    fig_forest_plot(human_ates, agent_ates)

    print('\nWriting summary...')
    write_summary(align_df, pre_df, spillover_df, hte_df,
                  human_ates, agent_ates,
                  OUT_DIR / 'alignment_summary.txt',
                  h5d_df=h5d_df,
                  h5d_rank_match=h5d_rank_match,
                  h5d_verdict=h5d_verdict)

    print(f'\nAll outputs → {OUT_DIR}')


if __name__ == '__main__':
    main()
