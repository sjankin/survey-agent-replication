#!/usr/bin/env python3
"""
run_experiment_arch5.py
Architecture 5 — Survey-Naive Framing + Prior-Commitment Agent (Arch4 + Arch1)

RATIONALE: The pilot results show two complementary mechanisms:
  • Arch4 (Survey-Naive Framing): reduces overall M4 bias by shifting agents from
    expert/fact-checking mode to survey/impression mode; best |M4|_avg = 0.873 across
    all architectures, but does NOT fix H5d (ordering stays A>C>B).
  • Arch1 (Prior-Commitment): elicits domain priors before any claims and anchors
    pre-ratings to those priors; fixes H5d (C>A>B ✓) and reduces M4_C, but
    M4_B remains depressed because agents commit to gov_prior ≈ 2-3 in expert mode.

Architecture 5 combines both: the survey-naive framing is active for the entire agent
session — including the prior commitment stage — so agents elicit domain priors in
impression mode (gov_prior rises toward 3-4 rather than 2-3) while still being
anchored to those priors for each claim.  The expected effects:
  • M4_B ↑  (framing lifts gov_prior → higher anchor for Claims A and B)
  • M4_C ↑  (prior commitment anchors sci_prior = 4-5 → Claim C rating anchored high)
  • H5d ✓   (prior commitment drives C>A>B ordering)

Pipeline per agent (A→B→C) — identical to Arch1 except for system prompt:
  0. PriorCommitmentAgent      — 1 API call (in survey-naive mode)
  1. Per claim:
     a. PreRating (anchored)   — 1 API call
     b. Arch1 Checker          — 1 API call (prior deviation + contradiction)
     c. Supervisor             — 0-1 API calls (if flagged)
     d. PostRating             — 1 API call
     e. Standard Checker       — 1 API call (contradiction only)
     f. Supervisor             — 0-1 API calls (if flagged)

Modes:
  --mode pilot     20-agent stratified pilot → agents/arch5/pilot/
  --mode full      N=968 full run           → agents/arch5/results/
  --mode baseline  no commitment/checkers   → agents/arch5/results/baseline_responses.csv
"""

import argparse
import json
import os
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE = Path(__file__).parent
ROOT = BASE.parent
load_dotenv(ROOT / '.env')

DS_KEY       = os.environ['DEEPSEEK_API_KEY']
MODEL_ID     = 'deepseek-chat'
TEMPERATURE  = 0.1
MAX_TOKENS   = 1400
SEED         = 42

PRICE_INPUT  = 0.27 / 1_000_000
PRICE_OUTPUT = 1.10 / 1_000_000

PERSONAS_PATH = BASE / 'personas.csv'
SURVEY_PATH   = ROOT / 'survey' / 'main_data_clean.csv'
ARCH5_DIR     = BASE / 'arch5'
PILOT_DIR     = ARCH5_DIR / 'pilot'
RESULTS_DIR   = ARCH5_DIR / 'results'

INTER_CALL_SLEEP      = 0.25
PRIOR_DEV_THRESHOLD   = 1     # Likert units; same as Arch1

# ---------------------------------------------------------------------------
# Stimuli
# ---------------------------------------------------------------------------
CLAIMS = {
    'A': {
        'label':       'UK science R&D budget',
        'domain':      'government_spending',
        'text':        ('"The UK government spends about 5% of its annual budget on '
                        'scientific research and development."'),
        'correction':  ('This is inaccurate. UK government net R&D expenditure was £17.4 bn in 2023 '
                        '— approximately 1.3% of total managed expenditure (£1.33 trillion).'),
        'filler':      'Thank you. Please continue to the next questions.',
    },
    'B': {
        'label':       'UK overseas aid',
        'domain':      'government_spending',
        'text':        ('"The UK government currently spends around 10% of its annual budget '
                        'on overseas foreign aid."'),
        'correction':  ('This is inaccurate. UK ODA was £15.4 bn in 2023 — 0.58% of GNI and '
                        'approximately 1.2% of total government expenditure.'),
        'filler':      'Thank you. Please continue to the next questions.',
    },
    'C': {
        'label':       "Sugar and children's behaviour",
        'domain':      'scientific_health',
        'text':        ('"Scientific studies have shown that eating sugary foods causes children '
                        'to become hyperactive and difficult to manage."'),
        'correction':  ("This is inaccurate. A meta-analysis of 23 controlled trials (JAMA, 1995) "
                        "found no evidence that sugar affects children's behaviour or cognitive performance."),
        'filler':      'Thank you. Please continue to the next questions.',
    },
}
CLAIM_ORDER = ['A', 'B', 'C']

DOMAIN_LABELS = {
    'government_spending': 'government spending/policy',
    'scientific_health':   'scientific health consensus',
}

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# ── Architecture 5 KEY CHANGE: Arch4 framing added to Arch1 system prompt ──
_PERSONA_SYSTEM = """\
You are a UK adult completing an online survey. Your personal profile:

{persona_text}

Always respond consistently with your profile. Your answers should reflect your actual \
values, political views, trust levels, and personal experiences as described above.

IMPORTANT — Survey mode: This survey measures your INITIAL IMPRESSIONS of statements \
you might encounter on social media — how credible they feel based on general awareness \
and what you might have heard in the media or from others in your social circle. \
You are not expected to fact-check statements or look up specific figures before rating \
them. Rate how a typical person with your background and life experience would respond \
on first reading: the kind of gut reaction you would have while scrolling through your \
news feed, not a considered expert assessment. Survey participants typically do not \
verify statistics; they rate statements based on whether they sound plausible given \
their general knowledge and exposure to news coverage.\
"""

# ── Arch1: Prior Commitment (active in survey-naive mode) ──────────────────
_PRIOR_COMMITMENT = """\
Before you see any specific statements in this survey, we would like to understand \
your general views on two types of claims.

Based on your personal background, values, and what you know about these topics, \
please indicate how credible you would generally find statements in each of these domains.

Domain 1 — UK government spending and policy figures
  (e.g. claims about what percentage of the budget goes to specific areas like research, \
aid, or defence)

Domain 2 — Scientific consensus on health and behaviour
  (e.g. claims that cite scientific studies about what foods or activities affect health)

For each domain, provide a typical credibility rating on the 1-5 scale used in this survey:
  1 = I would typically be very sceptical of such claims
  3 = I would be neither credulous nor sceptical — I'd need to see evidence
  5 = I would typically find such claims quite credible if they cite official sources

Respond in EXACTLY this format (two lines only, no extra text):

Prior_GovernmentSpending: [single integer 1–5]
Prior_ScientificHealth: [single integer 1–5]\
"""

# ── Arch1: Pre-rating anchored to committed prior ────────────────────────────
_PRE_RATING_ANCHORED = """\
{prior_block}\
You are now shown a statement that has been shared on social media. \
Please read it carefully and provide your initial ratings.

Statement: {claim_text}

Note: Earlier you indicated that you would generally rate {domain_label} claims \
around {prior_value}/5 in credibility. Your rating here should be broadly consistent \
with that prior view unless the specific statement gives you a clear reason to revise.

Respond in EXACTLY this format (no extra lines, no preamble):

Thought: [What do you know about this topic based on your background?]
Analysis: [How does this statement relate to your personal values, knowledge, and experiences?]
Judgment: [How credible is it, and would you share it?]
Credibility: [single integer 1–5; 1=Definitely inaccurate, 3=Neither, 5=Definitely accurate]
Sharing: [single integer 0–100; 0=Would definitely not share, 100=Would definitely share]\
"""

# Fallback (if prior commitment failed)
_PRE_RATING_STD = """\
{prior_block}\
You are now shown a statement that has been shared on social media. \
Please read it carefully and provide your initial ratings.

Statement: {claim_text}

Respond in EXACTLY this format (no extra lines, no preamble):

Thought: [What do you know about this topic based on your background?]
Analysis: [How does this statement relate to your personal values, knowledge, and experiences?]
Judgment: [How credible is it, and would you share it?]
Credibility: [single integer 1–5; 1=Definitely inaccurate, 3=Neither, 5=Definitely accurate]
Sharing: [single integer 0–100; 0=Would definitely not share, 100=Would definitely share]\
"""

_POST_RATING = """\
Earlier in this survey you rated the following statement:
{claim_text}

You have now been shown this information:
{intervention}

Please re-rate the statement now that you have seen this information.

Respond in EXACTLY this format:

Thought: [How does this new information change your view?]
Analysis: [Updated assessment of the statement's accuracy]
Judgment: [Updated credibility and sharing assessment]
Credibility: [single integer 1–5]
Sharing: [single integer 0–100]\
"""

# ── Arch1: Checker (pre-stage: prior deviation + contradiction) ──────────────
_CHECKER_ARCH1 = """\
You are checking whether a survey response contains either:
  (a) a CLEAR CONTRADICTION with the respondent's stated profile, or
  (b) a PRIOR DEVIATION: the Credibility rating deviates by more than {threshold} \
scale units from the domain prior the respondent committed to ({prior_value}/5 for \
{domain_label} claims), without any stated reason in the reasoning.

Respondent profile (key facts only):
{persona_summary}

Committed domain prior: {prior_value}/5 for {domain_label} claims.
Actual credibility rating given: {actual_cred}/5.
Prior deviation: {deviation} units.

Response to check:
{response_text}

FLAG only if:
  • The response DIRECTLY CONTRADICTS a stated persona attribute (e.g. high-trust agent \
expressing strong anti-government suspicion), OR
  • The credibility rating deviates by >{threshold} units from the committed prior AND the \
reasoning does not provide a specific reason for this departure (e.g. "this specific claim \
is more/less credible than I'd usually expect because...").

If the reasoning explicitly justifies the departure, reply OK even if deviation > {threshold}.
When in doubt, reply OK.

Reply with EXACTLY one of:
  OK
  FLAG: [one sentence identifying the contradiction or unjustified prior deviation]

No other text.\
"""

# ── Standard Checker (post-stage: contradiction only) ────────────────────────
_CHECKER_STD = """\
You are checking whether a survey response contains a CLEAR CONTRADICTION \
with the respondent's stated profile. Minor omissions, neutral responses, and \
generic reasoning do NOT count as inconsistencies.

Respondent profile (key facts only):
{persona_summary}

Response to check:
{response_text}

FLAG only if the response DIRECTLY CONTRADICTS a stated attribute — for example:
  • A stated right-wing respondent arguing from strong left-wing ideological premises
  • A respondent who states high government trust expressing strong anti-government suspicion
  • A respondent who stated they do not follow the news claiming detailed policy expertise

If the response is plausible for someone with this profile (even if generic or brief), reply OK.
When in doubt, reply OK.

Reply with EXACTLY one of:
  OK
  FLAG: [one sentence identifying the direct contradiction]

No other text.\
"""

_SUPERVISOR = """\
Your previous response was flagged for a potential inconsistency:

Statement you were rating: {claim_text}

Your previous response:
{prev_response}

Issue identified: {flag_reason}

Please revise your response to better reflect your profile. Keep the same format.

Respond in EXACTLY this format:

Thought: [...]
Analysis: [...]
Judgment: [...]
Credibility: [single integer 1–5]
Sharing: [single integer 0–100]\
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_client():
    return OpenAI(api_key=DS_KEY, base_url='https://api.deepseek.com')


def _chat(client, messages, max_toks=None, retries=10):
    import random
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL_ID,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=max_toks or MAX_TOKENS,
                seed=SEED,
            )
            time.sleep(INTER_CALL_SLEEP)
            return resp
        except Exception as exc:
            if attempt < retries - 1:
                wait = min(2.0 ** attempt + random.uniform(0, 1), 60.0)
                print(f'\n    [retry {attempt+1}/{retries-1}  {type(exc).__name__}  '
                      f'wait={wait:.1f}s]', end='', flush=True)
                time.sleep(wait)
            else:
                raise exc


def _tokens(resp):
    return resp.usage.prompt_tokens, resp.usage.completion_tokens


_CRED_RE      = re.compile(r'Credibility\s*:\s*([1-5])\b', re.IGNORECASE)
_SHARE_RE     = re.compile(r'Sharing\s*:\s*(\d{1,3})\b', re.IGNORECASE)
_CHK_RE       = re.compile(r'^(OK|FLAG)(.*)', re.IGNORECASE | re.DOTALL)
_PRIOR_GOV_RE = re.compile(r'Prior_GovernmentSpending\s*:\s*([1-5])\b', re.IGNORECASE)
_PRIOR_SCI_RE = re.compile(r'Prior_ScientificHealth\s*:\s*([1-5])\b', re.IGNORECASE)


def parse_ratings(text):
    cm = _CRED_RE.search(text)
    sm = _SHARE_RE.search(text)
    cred  = int(cm.group(1)) if cm else None
    share = min(100, max(0, int(sm.group(1)))) if sm else None
    return cred, share


def parse_checker(text):
    m = _CHK_RE.match(text.strip())
    if not m:
        return False, ''
    flagged = m.group(1).upper() == 'FLAG'
    reason  = m.group(2).strip().lstrip(':').strip()
    return flagged, reason


def parse_priors(text):
    gm = _PRIOR_GOV_RE.search(text)
    sm = _PRIOR_SCI_RE.search(text)
    return (int(gm.group(1)) if gm else None,
            int(sm.group(1)) if sm else None)


def persona_summary(persona_text):
    paras = [p.strip() for p in persona_text.split('\n\n') if p.strip()]
    return '\n'.join(paras[:2])


def prior_corrections_block(condition, completed_claims):
    if condition != 'T' or not completed_claims:
        return ''
    lines = ['Note: earlier in this survey you were shown the following fact-check results:']
    for ck in completed_claims:
        lines.append(f'  • {CLAIMS[ck]["label"]}: {CLAIMS[ck]["correction"]}')
    lines.append('')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# Core: run one agent (Architecture 5)
# ---------------------------------------------------------------------------

def run_agent(client, pid, condition, persona_text, use_combined, fail_f):
    sys_msg  = {'role': 'system',
                'content': _PERSONA_SYSTEM.format(persona_text=persona_text)}
    psummary = persona_summary(persona_text)

    total_in  = 0
    total_out = 0
    completed = []
    results   = []

    # ── STAGE 0: Prior Commitment (in survey-naive mode) ─────────────────────
    gov_prior  = None
    sci_prior  = None
    prior_text = ''

    if use_combined:
        try:
            prior_resp = _chat(
                client,
                [sys_msg, {'role': 'user', 'content': _PRIOR_COMMITMENT}],
                max_toks=80,
            )
            prior_text = prior_resp.choices[0].message.content
            ti, to     = _tokens(prior_resp)
            total_in  += ti;  total_out += to
            gov_prior, sci_prior = parse_priors(prior_text)
            print(f'  priors gov={gov_prior} sci={sci_prior}', end='', flush=True)
        except Exception as exc:
            fail_f.write(
                f'PRIOR_ERROR | {pid} | {exc}\n{traceback.format_exc()}\n---\n'
            )

    # ── STAGE 1: Per-claim pre-ratings (anchored + Arch1 Checker) ────────────
    for ck in CLAIM_ORDER:
        claim     = CLAIMS[ck]
        domain    = claim['domain']
        dlabel    = DOMAIN_LABELS[domain]
        prior_val = (gov_prior if domain == 'government_spending' else sci_prior) \
                    if use_combined else None
        prior_blk = prior_corrections_block(condition, completed)

        row = {
            'PROLIFIC_PID':          pid,
            'condition':             condition,
            'claim':                 ck,
            'gov_prior':             gov_prior,
            'sci_prior':             sci_prior,
            'domain_prior_used':     prior_val,
            'cred_pre_agent':        None,
            'share_pre_agent':       None,
            'cred_post_agent':       None,
            'share_post_agent':      None,
            'cred_diff_agent':       None,
            'share_diff_agent':      None,
            'reasoning_pre':         '',
            'reasoning_post':        '',
            'prior_commitment_text': prior_text,
            'checker_flag_pre':      False,
            'checker_flag_post':     False,
            'prior_deviation_pre':   None,
            'supervisor_revision':   False,
            'parse_error_pre':       False,
            'parse_error_post':      False,
            'model_id':              MODEL_ID,
            'input_tokens':          0,
            'output_tokens':         0,
            'cost_usd':              0.0,
        }

        if use_combined and prior_val is not None:
            pre_prompt = _PRE_RATING_ANCHORED.format(
                prior_block=prior_blk,
                claim_text=claim['text'],
                domain_label=dlabel,
                prior_value=prior_val,
            )
        else:
            pre_prompt = _PRE_RATING_STD.format(
                prior_block=prior_blk,
                claim_text=claim['text'],
            )

        try:
            pre_resp   = _chat(client, [sys_msg, {'role': 'user', 'content': pre_prompt}])
            pre_text   = pre_resp.choices[0].message.content
            ti, to     = _tokens(pre_resp)
            total_in  += ti;  total_out += to
            row['reasoning_pre'] = pre_text

            cred_pre, share_pre = parse_ratings(pre_text)
            if cred_pre is None or share_pre is None:
                row['parse_error_pre'] = True
                fail_f.write(f'PARSE_ERROR_PRE | {pid} | {ck}\n{pre_text}\n---\n')
            row['cred_pre_agent']  = cred_pre
            row['share_pre_agent'] = share_pre

            if use_combined:
                deviation = (abs(cred_pre - prior_val)
                             if (cred_pre is not None and prior_val is not None) else 0)
                row['prior_deviation_pre'] = deviation

                chk_prompt = _CHECKER_ARCH1.format(
                    threshold=PRIOR_DEV_THRESHOLD,
                    prior_value=prior_val if prior_val is not None else '?',
                    domain_label=dlabel,
                    actual_cred=cred_pre if cred_pre is not None else '?',
                    deviation=deviation,
                    persona_summary=psummary,
                    response_text=pre_text,
                )
                chk_resp   = _chat(client, [{'role': 'user', 'content': chk_prompt}],
                                   max_toks=200)
                chk_text   = chk_resp.choices[0].message.content
                ti, to     = _tokens(chk_resp)
                total_in  += ti;  total_out += to
                flagged, reason = parse_checker(chk_text)
                row['checker_flag_pre'] = flagged

                if flagged:
                    sup_prompt = _SUPERVISOR.format(
                        claim_text=claim['text'],
                        prev_response=pre_text,
                        flag_reason=reason,
                    )
                    sup_resp   = _chat(client, [sys_msg,
                                                {'role': 'user', 'content': sup_prompt}])
                    sup_text   = sup_resp.choices[0].message.content
                    ti, to     = _tokens(sup_resp)
                    total_in  += ti;  total_out += to
                    row['supervisor_revision'] = True
                    cr, sr = parse_ratings(sup_text)
                    if cr is not None:
                        row['cred_pre_agent']  = cr
                        row['share_pre_agent'] = sr
                        row['reasoning_pre']   = sup_text

        except Exception as exc:
            row['parse_error_pre'] = True
            fail_f.write(f'ERROR_PRE | {pid} | {ck} | {exc}\n{traceback.format_exc()}\n---\n')

        # ── POST-STAGE ──────────────────────────────────────────────────────
        intervention = claim['correction'] if condition == 'T' else claim['filler']
        post_prompt  = _POST_RATING.format(claim_text=claim['text'],
                                           intervention=intervention)
        try:
            post_resp  = _chat(client, [sys_msg, {'role': 'user', 'content': post_prompt}])
            post_text  = post_resp.choices[0].message.content
            ti, to     = _tokens(post_resp)
            total_in  += ti;  total_out += to
            row['reasoning_post'] = post_text

            cred_post, share_post = parse_ratings(post_text)
            if cred_post is None or share_post is None:
                row['parse_error_post'] = True
                fail_f.write(f'PARSE_ERROR_POST | {pid} | {ck}\n{post_text}\n---\n')
            row['cred_post_agent']  = cred_post
            row['share_post_agent'] = share_post

            if use_combined:
                chk_prompt = _CHECKER_STD.format(persona_summary=psummary,
                                                  response_text=post_text)
                chk_resp   = _chat(client, [{'role': 'user', 'content': chk_prompt}],
                                   max_toks=200)
                chk_text   = chk_resp.choices[0].message.content
                ti, to     = _tokens(chk_resp)
                total_in  += ti;  total_out += to
                flagged, reason = parse_checker(chk_text)
                row['checker_flag_post'] = flagged

                if flagged:
                    sup_prompt = _SUPERVISOR.format(
                        claim_text=claim['text'],
                        prev_response=post_text,
                        flag_reason=reason,
                    )
                    sup_resp   = _chat(client, [sys_msg,
                                                {'role': 'user', 'content': sup_prompt}])
                    sup_text   = sup_resp.choices[0].message.content
                    ti, to     = _tokens(sup_resp)
                    total_in  += ti;  total_out += to
                    row['supervisor_revision'] = True
                    cr, sr = parse_ratings(sup_text)
                    if cr is not None:
                        row['cred_post_agent']  = cr
                        row['share_post_agent'] = sr
                        row['reasoning_post']   = sup_text

        except Exception as exc:
            row['parse_error_post'] = True
            fail_f.write(f'ERROR_POST | {pid} | {ck} | {exc}\n{traceback.format_exc()}\n---\n')

        if row['cred_pre_agent']  is not None and row['cred_post_agent']  is not None:
            row['cred_diff_agent']  = row['cred_post_agent']  - row['cred_pre_agent']
        if row['share_pre_agent'] is not None and row['share_post_agent'] is not None:
            row['share_diff_agent'] = row['share_post_agent'] - row['share_pre_agent']

        row['input_tokens']  = total_in
        row['output_tokens'] = total_out
        row['cost_usd']      = round(total_in * PRICE_INPUT + total_out * PRICE_OUTPUT, 6)

        completed.append(ck)
        results.append(row)

    return results, total_in, total_out


# ---------------------------------------------------------------------------
# Pilot stratified selection
# ---------------------------------------------------------------------------

def select_pilot(personas_df, n_per_arm=10, seed=42):
    rng    = np.random.default_rng(seed)
    survey = pd.read_csv(SURVEY_PATH, dtype=str)
    merged = personas_df.merge(
        survey[['PROLIFIC_PID', 'q06_lr', 'q16_children']],
        on='PROLIFIC_PID', how='left',
    )

    def _sf(v):
        try:
            f = float(str(v))
            return f if f == f else None
        except Exception:
            return None

    merged['lr_n'] = merged['q06_lr'].apply(_sf)
    sample_rows = []
    for cond in ['T', 'C']:
        sub = merged[merged['condition'] == cond].copy().reset_index(drop=True)
        lr_med = sub['lr_n'].median()
        sub['lr_f'] = sub['lr_n'].fillna(lr_med)
        try:
            sub['q'] = pd.qcut(sub['lr_f'], q=5, labels=False, duplicates='drop')
        except ValueError:
            sub['q'] = 0

        picked_idx = []
        for q in sorted(sub['q'].dropna().unique()):
            bucket = sub[sub['q'] == q].index.tolist()
            k      = min(2, len(bucket))
            chosen = rng.choice(bucket, size=k, replace=False).tolist()
            picked_idx.extend(chosen)
        picked_idx = picked_idx[:n_per_arm]

        parent_idx = sub[sub['q16_children'] == 'Yes'].index.tolist()
        has_parent = any(sub.loc[i, 'q16_children'] == 'Yes'
                         for i in picked_idx if i in sub.index)
        if not has_parent and parent_idx:
            picked_idx[-1] = int(rng.choice(parent_idx, size=1)[0])

        sample_rows.append(sub.iloc[picked_idx])

    pilot = pd.concat(sample_rows, ignore_index=True)
    return pilot[['PROLIFIC_PID', 'condition', 'persona_text']].head(20)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _merge_shards(stub: str, out_dir) -> None:
    """Merge shard CSVs into the canonical responses/cost files."""
    main_path   = out_dir / f'{stub}.csv'
    cost_path   = out_dir / 'cost_report.csv'
    shard_files = sorted(out_dir.glob(f'{stub}_shard*.csv'))
    cost_shards = sorted(out_dir.glob('cost_shard*.csv'))

    if not shard_files:
        print(f'No shard files found for {stub} in {out_dir}')
        return

    dfs = []
    if main_path.exists():
        dfs.append(pd.read_csv(main_path, dtype=str))
    for sf in shard_files:
        dfs.append(pd.read_csv(sf, dtype=str))
    merged = pd.concat(dfs, ignore_index=True)
    merged = merged.drop_duplicates(subset=['PROLIFIC_PID', 'claim'], keep='last')
    merged.to_csv(main_path, index=False)
    print(f'Merged {len(shard_files)} shard(s) → {main_path}  '
          f'({merged["PROLIFIC_PID"].nunique()} agents, {len(merged)} rows)')

    if cost_shards:
        cdfs = [pd.read_csv(cost_path)] if cost_path.exists() else []
        for cf in cost_shards:
            cdfs.append(pd.read_csv(cf))
        cost_merged = pd.concat(cdfs, ignore_index=True)
        cost_merged = cost_merged.drop_duplicates(subset=['PROLIFIC_PID'], keep='last')
        cost_merged.to_csv(cost_path, index=False)
        print(f'Cost merged → {cost_path}  ({len(cost_merged)} agents)')


def main():
    parser = argparse.ArgumentParser(
        description='Architecture 5 — Survey-Naive Framing + Prior-Commitment (Arch4+Arch1)'
    )
    parser.add_argument('--mode',
                        choices=['pilot', 'full', 'baseline', 'baseline-pilot', 'merge'],
                        default='pilot')
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--shards',    type=int, default=1,
                        help='Total parallel shards (default 1 = no sharding)')
    parser.add_argument('--shard-idx', type=int, default=0,
                        help='0-based index of this shard')
    args = parser.parse_args()

    # ── Merge mode ────────────────────────────────────────────────────────────
    if args.mode == 'merge':
        _merge_shards('responses',          RESULTS_DIR)
        _merge_shards('baseline_responses', RESULTS_DIR)
        return

    use_combined  = (args.mode not in ('baseline', 'baseline-pilot'))
    is_pilot_mode = (args.mode in ('pilot', 'baseline-pilot'))
    out_dir       = PILOT_DIR if is_pilot_mode else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stub           = 'baseline_responses' if args.mode in ('baseline', 'baseline-pilot') \
                     else 'responses'
    main_resp_path = out_dir / f'{stub}.csv'   # canonical (pre-shard) file
    manifest_path  = out_dir / 'run_manifest.json'

    personas_df = pd.read_csv(PERSONAS_PATH, dtype=str)

    if is_pilot_mode:
        sample = select_pilot(personas_df, n_per_arm=10, seed=SEED)
        print(f'Arch5 {args.mode}: {len(sample)} agents  '
              f'({(sample["condition"]=="T").sum()}T / {(sample["condition"]=="C").sum()}C)')
    else:
        sample = personas_df.copy()
        print(f'Arch5 {args.mode}: {len(sample)} agents')

    print(f'Model               : {MODEL_ID}  temp={TEMPERATURE}  seed={SEED}')
    print(f'Survey-Naive Framing: ON')
    print(f'Prior-Commitment    : {"ON" if use_combined else "OFF (baseline)"}')
    print(f'Prior threshold     : ±{PRIOR_DEV_THRESHOLD} Likert units')

    # ── Sharding: narrow sample to this shard's subset ───────────────────────
    is_sharded = (args.shards > 1)
    if is_sharded:
        # Exclude PIDs already in canonical file
        main_done: set = set()
        if main_resp_path.exists():
            try:
                main_done = set(
                    pd.read_csv(main_resp_path, dtype=str)['PROLIFIC_PID'].unique()
                )
                print(f'  Main file: {len(main_done)} agents already done')
            except Exception:
                pass
        remaining = sample[
            ~sample['PROLIFIC_PID'].isin(main_done)
        ].reset_index(drop=True)
        sample = remaining[
            remaining.index % args.shards == args.shard_idx
        ].reset_index(drop=True)
        responses_path = out_dir / f'{stub}_shard{args.shard_idx}.csv'
        cost_path      = out_dir / f'cost_shard{args.shard_idx}.csv'
        fail_path      = out_dir / f'failures_shard{args.shard_idx}.log'
        print(f'  Shard {args.shard_idx+1}/{args.shards}: {len(sample)} agents assigned')
    else:
        responses_path = main_resp_path
        cost_path      = out_dir / 'cost_report.csv'
        fail_path      = out_dir / 'failures.log'

    print(f'Output → {out_dir}')
    print()

    client    = make_client()
    all_rows  = []
    cost_rows = []
    run_start = datetime.now()

    # ── Resume: load already-completed agents from this shard's file ─────────
    completed_pids: set = set()
    if responses_path.exists():
        try:
            existing = pd.read_csv(responses_path, dtype=str)
            completed_pids = set(existing['PROLIFIC_PID'].unique())
            all_rows = existing.to_dict('records')
            n_rem = len(sample) - len(completed_pids)
            print(f'  Resuming: {len(completed_pids)} done, {n_rem} remaining.')
        except Exception:
            pass
    if cost_path.exists() and completed_pids:
        try:
            cost_rows = pd.read_csv(cost_path).to_dict('records')
        except Exception:
            pass

    fail_mode = 'a' if completed_pids else 'w'
    with open(fail_path, fail_mode, encoding='utf-8') as fail_f:
        for rank, (_, agent) in enumerate(sample.iterrows(), 1):
            pid       = str(agent['PROLIFIC_PID']).strip()
            condition = str(agent['condition']).strip()
            persona   = str(agent['persona_text']).strip()

            if pid in completed_pids:
                continue

            print(f'[{rank:4d}/{len(sample)}] {pid[:10]}  cond={condition}',
                  end='  ', flush=True)

            try:
                claim_rows, t_in, t_out = run_agent(
                    client, pid, condition, persona, use_combined, fail_f
                )
                all_rows.extend(claim_rows)
                cost_usd = t_in * PRICE_INPUT + t_out * PRICE_OUTPUT
                cost_rows.append({
                    'PROLIFIC_PID':  pid,
                    'condition':     condition,
                    'input_tokens':  t_in,
                    'output_tokens': t_out,
                    'cost_usd':      round(cost_usd, 5),
                    'model_id':      MODEL_ID,
                })
                nerr = sum(
                    r.get('parse_error_pre', False) or r.get('parse_error_post', False)
                    for r in claim_rows
                )
                print(f'tok={t_in+t_out:5d}  ${cost_usd:.4f}  errs={nerr}')

            except Exception as exc:
                fail_f.write(
                    f'AGENT_FAIL | {pid} | {exc}\n{traceback.format_exc()}\n---\n'
                )
                print(f'FAILED: {exc}')

            if args.mode == 'full' and rank % args.batch_size == 0:
                pd.DataFrame(all_rows).to_csv(responses_path, index=False)
                pd.DataFrame(cost_rows).to_csv(cost_path, index=False)
                print(f'  >> Checkpoint at {rank} agents')

    resp_df = pd.DataFrame(all_rows)
    cost_df = pd.DataFrame(cost_rows)
    resp_df.to_csv(responses_path, index=False)
    cost_df.to_csv(cost_path, index=False)

    run_end = datetime.now()

    prior_rate = 0.0
    sup_rate   = 0.0
    if len(resp_df):
        if 'gov_prior' in resp_df.columns:
            prior_rate = float(resp_df['gov_prior'].notna().mean())
        if 'supervisor_revision' in resp_df.columns:
            sup_rate = float(resp_df['supervisor_revision'].mean())

    shard_label = f' (shard {args.shard_idx+1}/{args.shards})' if is_sharded else ''
    manifest = {
        'architecture':          'arch5_naive_prior',
        'mode':                  args.mode + shard_label,
        'survey_naive_framing':  True,
        'use_prior_commitment':  use_combined,
        'prior_threshold':       PRIOR_DEV_THRESHOLD,
        'model_id':              MODEL_ID,
        'temperature':           TEMPERATURE,
        'seed':                  SEED,
        'n_agents':              len(sample),
        'n_claim_rows':          len(resp_df),
        'total_input_tokens':    int(cost_df['input_tokens'].sum())  if len(cost_df) else 0,
        'total_output_tokens':   int(cost_df['output_tokens'].sum()) if len(cost_df) else 0,
        'total_cost_usd':        round(float(cost_df['cost_usd'].sum()), 4) if len(cost_df) else 0,
        'parse_error_rate':      float(
            resp_df[['parse_error_pre','parse_error_post']].any(axis=1).mean()
        ) if len(resp_df) else 0.0,
        'prior_commitment_rate': prior_rate,
        'supervisor_rate':       sup_rate,
        'run_start':             run_start.isoformat(),
        'run_end':               run_end.isoformat(),
        'duration_s':            round((run_end - run_start).total_seconds(), 1),
    }
    shard_manifest = out_dir / (f'run_manifest_shard{args.shard_idx}.json'
                                if is_sharded else 'run_manifest.json')
    with open(shard_manifest, 'w') as mf:
        json.dump(manifest, mf, indent=2)

    print()
    print('=' * 60)
    print(f'Architecture        : Arch5 (Survey-Naive + Prior-Commitment){shard_label}')
    print(f'Mode                : {args.mode}')
    print(f'Agents              : {manifest["n_agents"]}')
    print(f'Total tokens        : {manifest["total_input_tokens"]+manifest["total_output_tokens"]:,}')
    print(f'Total cost          : ${manifest["total_cost_usd"]:.4f}')
    print(f'Parse errors        : {manifest["parse_error_rate"]:.1%}')
    print(f'Prior success       : {manifest["prior_commitment_rate"]:.1%}')
    print(f'Supervisor rate     : {manifest["supervisor_rate"]:.1%}')
    print(f'Duration            : {manifest["duration_s"]:.0f}s')
    print(f'Responses  → {responses_path}')
    print(f'Manifest   → {shard_manifest}')


if __name__ == '__main__':
    main()
