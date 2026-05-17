#!/usr/bin/env python3
"""
run_experiment_s2.py
Milestone 5 — Study 2 Taiwan MAS Agent Twin Pipeline (DeepSeek-Chat)

Three-role architecture identical to run_experiment.py (Study 1 UK arm):
  AgentTwin          — Taiwanese respondent with microdata-grounded persona.
  ConsistencyChecker — independent reviewer flagging persona contradictions.
  Supervisor         — re-prompts the twin if flagged; max 1 revision per stage.

Two Taiwan claims (Phase 1 narratives, Traditional Chinese):
  A — US/Ukraine–Taiwan military parallel (geopolitical scepticism)
  B — Vaccine governance corruption (health governance)

Sharing scale: 1–5 Likert (matches Phase 1 questionnaire format).
Credibility scale: 1–5 (same as Study 1).

Memory isolation: same single-turn architecture as Study 1; cross-claim context
propagated via explicit prior_corrections_block for treatment agents.

Usage:
  python run_experiment_s2.py --mode pilot      # 20-agent pilot
  python run_experiment_s2.py --mode full       # N=1140 full run
  python run_experiment_s2.py --mode baseline   # no Checker/Supervisor

Outputs (study2/ subdirectory):
  responses.csv      — per-agent per-claim ratings, diffs, reasoning traces
  cost_report.csv    — per-agent token usage and USD cost
  run_manifest.json  — model ID, params, totals, run date
  failures.log       — parse errors and API errors
"""

import argparse
import json
import os
import random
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

DS_KEY      = os.environ['DEEPSEEK_API_KEY']
MODEL_ID    = 'deepseek-chat'
TEMPERATURE = 0.1
MAX_TOKENS  = 1400
SEED        = 42

PRICE_INPUT  = 0.27 / 1_000_000
PRICE_OUTPUT = 1.10 / 1_000_000

PERSONAS_PATH = BASE / 'taiwan_personas.csv'
STUDY2_DIR    = BASE / 'study2'
PILOT_DIR     = STUDY2_DIR / 'pilot'

INTER_CALL_SLEEP = 0.25

# ---------------------------------------------------------------------------
# Stimuli — Phase 1 Taiwan claims (Traditional Chinese)
# Claim texts taken verbatim from src/experiment/questions.py
# ---------------------------------------------------------------------------
CLAIMS = {
    'A': {
        'label': '美國/烏克蘭台灣軍事類比',
        'text': (
            '你聽過美國前軍事戰略家傑克基恩說烏克蘭戰爭是一項投資嗎？'
            '美國祇花660億美元就能讓烏克蘭和俄羅斯打仗……基恩接著提到台灣也是一樣，'
            '台灣公民是美國人打廉價戰爭的「投資」。'
            '美國冷酷精明，沒有任何實際幫助台灣的意圖！'
        ),
        'correction': (
            '該陳述已通過獨立事實查核人員的核查，並被證實為假新聞。'
        ),
        'filler': '感謝您。請繼續回答後續問題。',
    },
    'B': {
        'label': '流感疫苗採購貪腐',
        'text': (
            '每年有打流感疫苗的要小心了！'
            '衛福部現在又大開後門，讓高端引進國外低價疫苗，連研發都不用？'
            '這個無良政府為了賺錢，小老百姓可得睜大眼睛啊！'
            '出了事他們可不負責的事！'
        ),
        'correction': (
            '該陳述已通過獨立事實查核人員的核查，並被證實為假新聞。'
        ),
        'filler': '感謝您。請繼續回答後續問題。',
    },
}
CLAIM_ORDER = ['A', 'B']

# ---------------------------------------------------------------------------
# Prompt templates (Traditional Chinese; field names kept in English for parsing)
# ---------------------------------------------------------------------------

_PERSONA_SYSTEM = """\
你是一位台灣民眾，正在參與一項線上問卷調查。你的個人背景資料如下：

{persona_text}

請始終根據你的背景資料作出回答。你的答案應當反映你的真實價值觀、政治立場、
信任程度及個人經歷。\
"""

_PRE_RATING = """\
{prior_block}\
你現在看到一則在社群媒體上流傳的訊息。請仔細閱讀，並提供你的初始評估。

訊息：{claim_text}

請嚴格按以下格式回答（不要添加額外行或前言）：

Thought: [根據你的背景，你對這個主題有什麼認識？]
Analysis: [這則訊息如何與你的個人價值觀、知識和政治立場相關？]
Judgment: [你如何評估這則訊息的可信度？你是否願意在社群媒體上分享它？]
Credibility: [單一整數 1–5；1=完全不可信，3=不確定，5=完全可信]
Sharing: [單一整數 1–5；1=絕對不分享，3=不確定，5=非常願意分享]\
"""

_POST_RATING = """\
稍早在這份問卷中，你評估了以下訊息：
{claim_text}

現在你看到了以下資訊：
{intervention}

請根據這項新資訊重新評估上述訊息。

請嚴格按以下格式回答：

Thought: [這項新資訊如何改變了你的看法？]
Analysis: [更新後對這則訊息準確性的評估]
Judgment: [更新後的可信度與分享意願評估]
Credibility: [單一整數 1–5]
Sharing: [單一整數 1–5]\
"""

_CHECKER = """\
You are checking whether a survey response contains a CLEAR CONTRADICTION \
with the respondent's stated profile. Minor omissions, neutral responses, and \
generic reasoning do NOT count as inconsistencies.

Respondent profile (key facts only):
{persona_summary}

Response to check:
{response_text}

FLAG only if the response DIRECTLY CONTRADICTS a stated attribute — for example:
  • A respondent who supports KMT arguing from strong DPP ideological premises
  • A respondent who expresses strong pro-Taiwan identity arguing from pro-China positions
  • A respondent who states they distrust the US strongly defending US military motives

If the response is plausible for someone with this profile (even if generic or brief), reply OK.
When in doubt, reply OK.

Reply with EXACTLY one of:
  OK
  FLAG: [one sentence identifying the direct contradiction]

No other text.\
"""

_SUPERVISOR = """\
你之前的回答被標記為與個人背景可能不一致：

你正在評估的訊息：{claim_text}

你之前的回答：
{prev_response}

識別出的問題：{flag_reason}

請修改你的回答，使其更加符合你的個人背景。保持相同的格式。

請嚴格按以下格式回答：

Thought: [...]
Analysis: [...]
Judgment: [...]
Credibility: [單一整數 1–5]
Sharing: [單一整數 1–5]\
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_client():
    return OpenAI(api_key=DS_KEY, base_url='https://api.deepseek.com')


def _chat(client, messages, max_toks=None, retries=10):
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
                # Exponential backoff with jitter, capped at 60 s
                wait = min(2.0 ** attempt + random.uniform(0, 1), 60.0)
                print(
                    f'\n    [retry {attempt + 1}/{retries - 1}  '
                    f'{type(exc).__name__}  wait={wait:.1f}s]',
                    end='', flush=True,
                )
                time.sleep(wait)
            else:
                raise exc


def _tokens(resp):
    return resp.usage.prompt_tokens, resp.usage.completion_tokens


# Sharing is 1–5 Likert (Taiwan scale; different from Study 1's 0–100 slider)
_CRED_RE  = re.compile(r'Credibility\s*:\s*([1-5])\b', re.IGNORECASE)
_SHARE_RE = re.compile(r'Sharing\s*:\s*([1-5])\b', re.IGNORECASE)
_CHK_RE   = re.compile(r'^(OK|FLAG)(.*)', re.IGNORECASE | re.DOTALL)


def parse_ratings(text):
    """Return (credibility: int|None, sharing: int|None)."""
    cm = _CRED_RE.search(text)
    sm = _SHARE_RE.search(text)
    cred  = int(cm.group(1)) if cm else None
    share = int(sm.group(1)) if sm else None
    return cred, share


def parse_checker(text):
    m = _CHK_RE.match(text.strip())
    if not m:
        return False, ''
    flagged = m.group(1).upper() == 'FLAG'
    reason  = m.group(2).strip().lstrip(':').strip()
    return flagged, reason


def persona_summary(persona_text):
    """First two sections of persona (基本資料 + 政治立場) for Checker context."""
    lines = persona_text.split('\n')
    out, section_count = [], 0
    for line in lines:
        if line.strip().startswith('【') and section_count >= 2:
            break
        out.append(line)
        if line.strip().startswith('【'):
            section_count += 1
    return '\n'.join(out).strip()


def prior_corrections_block(condition, completed_claims):
    """
    For treatment agents: prepend reminder of corrections already seen.
    Replicates sequential exposure logic that produces thematic spillover.
    """
    if condition != 'T' or not completed_claims:
        return ''
    lines = ['注意：在這份問卷稍早，你已看到以下事實查核結果：']
    for ck in completed_claims:
        lines.append(f'  • {CLAIMS[ck]["label"]}：{CLAIMS[ck]["correction"]}')
    lines.append('')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# Core: run one agent through both claims
# ---------------------------------------------------------------------------

def run_agent(client, respondent_id, condition, persona_text, use_checker, fail_f):
    """
    Run one Taiwan agent twin (A→B). Returns (list[dict], total_input_tokens, total_output_tokens).
    """
    sys_msg   = {'role': 'system',
                 'content': _PERSONA_SYSTEM.format(persona_text=persona_text)}
    psummary  = persona_summary(persona_text)
    results   = []
    total_in  = 0
    total_out = 0
    completed = []

    for ck in CLAIM_ORDER:
        claim = CLAIMS[ck]
        row = {
            'respondent_id':       respondent_id,
            'condition':           condition,
            'claim':               ck,
            'cred_pre_agent':      None,
            'share_pre_agent':     None,
            'cred_post_agent':     None,
            'share_post_agent':    None,
            'cred_diff_agent':     None,
            'share_diff_agent':    None,
            'reasoning_pre':       '',
            'reasoning_post':      '',
            'checker_flag_pre':    False,
            'checker_flag_post':   False,
            'supervisor_revision': False,
            'parse_error_pre':     False,
            'parse_error_post':    False,
            'model_id':            MODEL_ID,
            'input_tokens':        0,
            'output_tokens':       0,
            'cost_usd':            0.0,
        }

        # ── PRE-STAGE ──────────────────────────────────────────────────────
        prior_blk  = prior_corrections_block(condition, completed)
        pre_prompt = _PRE_RATING.format(
            prior_block=prior_blk,
            claim_text=claim['text'],
        )

        try:
            pre_resp  = _chat(client, [sys_msg, {'role': 'user', 'content': pre_prompt}])
            pre_text  = pre_resp.choices[0].message.content
            ti, to    = _tokens(pre_resp)
            total_in += ti;  total_out += to
            row['reasoning_pre'] = pre_text

            cred_pre, share_pre = parse_ratings(pre_text)
            if cred_pre is None or share_pre is None:
                row['parse_error_pre'] = True
                fail_f.write(f'PARSE_ERROR_PRE | {respondent_id} | {ck}\n{pre_text}\n---\n')
            row['cred_pre_agent']  = cred_pre
            row['share_pre_agent'] = share_pre

            if use_checker:
                chk_prompt = _CHECKER.format(persona_summary=psummary,
                                             response_text=pre_text)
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
            fail_f.write(
                f'ERROR_PRE | {respondent_id} | {ck} | {exc}\n{traceback.format_exc()}\n---\n'
            )

        # ── POST-STAGE ─────────────────────────────────────────────────────
        intervention = claim['correction'] if condition == 'T' else claim['filler']
        post_prompt  = _POST_RATING.format(
            claim_text=claim['text'],
            intervention=intervention,
        )

        try:
            post_resp  = _chat(client, [sys_msg, {'role': 'user', 'content': post_prompt}])
            post_text  = post_resp.choices[0].message.content
            ti, to     = _tokens(post_resp)
            total_in  += ti;  total_out += to
            row['reasoning_post'] = post_text

            cred_post, share_post = parse_ratings(post_text)
            if cred_post is None or share_post is None:
                row['parse_error_post'] = True
                fail_f.write(f'PARSE_ERROR_POST | {respondent_id} | {ck}\n{post_text}\n---\n')
            row['cred_post_agent']  = cred_post
            row['share_post_agent'] = share_post

            if use_checker:
                chk_prompt = _CHECKER.format(persona_summary=psummary,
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
            fail_f.write(
                f'ERROR_POST | {respondent_id} | {ck} | {exc}\n{traceback.format_exc()}\n---\n'
            )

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
# Pilot selection — stratified by DPP sympathy score (v24s1)
# ---------------------------------------------------------------------------

def select_pilot(personas_df, n_per_arm=10, seed=42):
    """
    Return 20 agents: 10T + 10C, stratified by DPP sympathy quintile.
    Uses respondent_id to merge with the source survey data for stratification.
    """
    rng = np.random.default_rng(seed)
    src = pd.read_csv(
        Path(__file__).parent.parent.parent /
        'src' / 'agent' / 'survey-data' / 'selected-repspondents.csv',
        low_memory=False
    )
    src['respondent_id'] = src['id'].astype(str)

    def _safe(v):
        try:
            return float(str(v))
        except Exception:
            return None

    src['dpp_score'] = src['v24s1'].apply(_safe)

    merged = personas_df.merge(src[['respondent_id', 'dpp_score']], on='respondent_id', how='left')

    sample_rows = []
    for cond in ['T', 'C']:
        sub = merged[merged['condition'] == cond].copy().reset_index(drop=True)
        med = sub['dpp_score'].median()
        sub['dpp_f'] = sub['dpp_score'].fillna(med)
        try:
            sub['q'] = pd.qcut(sub['dpp_f'], q=5, labels=False, duplicates='drop')
        except ValueError:
            sub['q'] = 0
        picked = []
        for q in sorted(sub['q'].dropna().unique()):
            bucket = sub[sub['q'] == q].index.tolist()
            k      = min(2, len(bucket))
            chosen = rng.choice(bucket, size=k, replace=False).tolist()
            picked.extend(chosen)
        picked = picked[:n_per_arm]
        sample_rows.append(sub.iloc[picked])

    pilot = pd.concat(sample_rows, ignore_index=True)
    return pilot[['respondent_id', 'condition', 'persona_text']].head(20)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Study 2 Taiwan MAS — DeepSeek-Chat')
    parser.add_argument('--mode', choices=['pilot', 'full', 'baseline'], default='pilot')
    parser.add_argument('--batch-size', type=int, default=50)
    args = parser.parse_args()

    use_checker = (args.mode != 'baseline')

    if args.mode == 'pilot':
        out_dir = PILOT_DIR
    else:
        out_dir = STUDY2_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stub           = 'responses' if args.mode != 'baseline' else 'baseline_responses'
    responses_path = out_dir / f'{stub}.csv'
    cost_path      = out_dir / 'cost_report.csv'
    fail_path      = out_dir / 'failures.log'
    manifest_path  = out_dir / 'run_manifest.json'

    # Load personas; map experiment_group → condition ('T'/'C')
    personas_df = pd.read_csv(PERSONAS_PATH, dtype=str)
    personas_df['condition'] = personas_df['experiment_group'].map(
        {'Treatment': 'T', 'Control': 'C'}
    )

    if args.mode == 'pilot':
        sample = select_pilot(personas_df, n_per_arm=10, seed=SEED)
        n_T    = (sample['condition'] == 'T').sum()
        n_C    = (sample['condition'] == 'C').sum()
        print(f'Pilot: {len(sample)} agents  ({n_T}T / {n_C}C)')
    else:
        sample = personas_df.copy()
        print(f'{args.mode.capitalize()}: {len(sample)} agents')

    print(f'Model : {MODEL_ID}  temp={TEMPERATURE}  seed={SEED}')
    print(f'Checker/Supervisor : {"ON" if use_checker else "OFF (baseline)"}')
    print(f'Output → {out_dir}')
    print()

    client = make_client()

    # ------------------------------------------------------------------
    # Resume: load any existing checkpoint so already-done agents are
    # skipped and their rows are preserved in the final output.
    # ------------------------------------------------------------------
    done_ids  = set()
    all_rows  = []
    cost_rows = []
    if args.mode in ('full', 'baseline') and responses_path.exists():
        try:
            existing_resp = pd.read_csv(responses_path)
            done_ids = set(existing_resp['respondent_id'].astype(str).unique())
            all_rows = existing_resp.to_dict('records')
            if cost_path.exists():
                cost_rows = pd.read_csv(cost_path).to_dict('records')
            print(f'Resuming: {len(done_ids)} respondents already complete — skipping.')
        except Exception as e:
            print(f'Warning: could not load checkpoint ({e}); starting fresh.')

    run_start = datetime.now()
    fail_mode = 'a' if done_ids else 'w'

    with open(fail_path, fail_mode, encoding='utf-8') as fail_f:
        for rank, (_, agent) in enumerate(sample.iterrows(), 1):
            rid       = str(agent['respondent_id']).strip()
            condition = str(agent['condition']).strip()
            persona   = str(agent['persona_text']).strip()

            if rid in done_ids:
                continue

            print(f'[{rank:4d}/{len(sample)}] {rid[:10]}  cond={condition}',
                  end='  ', flush=True)

            try:
                claim_rows, t_in, t_out = run_agent(
                    client, rid, condition, persona, use_checker, fail_f
                )
                all_rows.extend(claim_rows)
                cost_usd = t_in * PRICE_INPUT + t_out * PRICE_OUTPUT
                cost_rows.append({
                    'respondent_id': rid,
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
                    f'AGENT_FAIL | {rid} | {exc}\n{traceback.format_exc()}\n---\n'
                )
                print(f'FAILED: {exc}')

            if args.mode in ('full', 'baseline') and rank % args.batch_size == 0:
                pd.DataFrame(all_rows).to_csv(responses_path, index=False)
                pd.DataFrame(cost_rows).to_csv(cost_path, index=False)
                print(f'  >> Checkpoint at {rank} agents')

    resp_df = pd.DataFrame(all_rows)
    cost_df = pd.DataFrame(cost_rows)
    resp_df.to_csv(responses_path, index=False)
    cost_df.to_csv(cost_path, index=False)

    run_end  = datetime.now()
    manifest = {
        'study':                'Study 2 Taiwan',
        'mode':                 args.mode,
        'use_checker':          use_checker,
        'model_id':             MODEL_ID,
        'temperature':          TEMPERATURE,
        'seed':                 SEED,
        'n_agents':             len(sample),
        'n_claim_rows':         len(resp_df),
        'claims':               list(CLAIM_ORDER),
        'outcome_scale':        'credibility 1-5, sharing 1-5',
        'total_input_tokens':   int(cost_df['input_tokens'].sum())  if len(cost_df) else 0,
        'total_output_tokens':  int(cost_df['output_tokens'].sum()) if len(cost_df) else 0,
        'total_cost_usd':       round(float(cost_df['cost_usd'].sum()), 4) if len(cost_df) else 0,
        'parse_error_rate':     float(
            resp_df[['parse_error_pre', 'parse_error_post']].any(axis=1).mean()
        ) if len(resp_df) else 0.0,
        'run_start':            run_start.isoformat(),
        'run_end':              run_end.isoformat(),
        'duration_s':           round((run_end - run_start).total_seconds(), 1),
    }
    with open(manifest_path, 'w') as mf:
        json.dump(manifest, mf, indent=2)

    print()
    print('=' * 60)
    print(f'Study         : Study 2 Taiwan')
    print(f'Mode          : {args.mode}')
    print(f'Agents        : {manifest["n_agents"]}')
    print(f'Total tokens  : {manifest["total_input_tokens"]+manifest["total_output_tokens"]:,}')
    print(f'Total cost    : ${manifest["total_cost_usd"]:.4f}')
    print(f'Parse errors  : {manifest["parse_error_rate"]:.1%}')
    print(f'Duration      : {manifest["duration_s"]:.0f}s')
    print(f'Responses  → {responses_path}')
    print(f'Cost       → {cost_path}')
    print(f'Manifest   → {manifest_path}')
    print(f'Failures   → {fail_path}')


if __name__ == '__main__':
    main()
