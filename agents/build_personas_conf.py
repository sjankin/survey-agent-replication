#!/usr/bin/env python3
"""
build_personas_conf.py
Milestone 1 — Persona Construction (Confirmatory Study)

Convert each confirmatory-study participant's Q1–Q18 pre-treatment survey
responses into a structured first-person natural-language persona ready for
agent twin injection.

Input:  ../survey/confirmatory_data_clean.csv  (N=1173 raw → 1135 after exclusion)
Output: personas_conf.csv                       (PROLIFIC_PID, condition,
                                                 claim_order, persona_text)
        persona_conf_review_sample.txt          (20 sampled personas for review)

Design decisions (PLAN.md §M1):
  - All Q1–Q18 items encoded; Q15 (attention check) excluded
  - First-person framing: "I am a 35-year-old woman..."
  - Sensitive items (Q5 income, Q7 party, Q16 children): missing/declined → "prefers not to say"
  - Numeracy (Q17, Q18): raw answer + accuracy flag (correct / incorrect + correct value)
  - Contamination rule: NO outcome variables, NO post-treatment items, NO correction text
  - Exclusion: fail_either == '0' applied before persona construction → N=1135
  - claim_order column (e.g. 'ACB') included for per-agent ordering in run_experiment_conf.py
"""

import ast
import os
import random

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE          = os.path.dirname(os.path.abspath(__file__))
DATA_PATH     = os.path.join(BASE, '..', 'survey', 'confirmatory_data_clean.csv')
OUT_DIR       = BASE
PERSONAS_PATH = os.path.join(OUT_DIR, 'personas_conf.csv')
SAMPLE_PATH   = os.path.join(OUT_DIR, 'persona_conf_review_sample.txt')

# ---------------------------------------------------------------------------
# Numeracy correctness thresholds
# ---------------------------------------------------------------------------
Q17_CORRECT = 20     # red ball probability (%)
Q18_CORRECT = 33     # newspaper reader conditional probability (%)
Q18_TOL     = 1      # allow 33 or 34 due to rounding

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_float(val, fallback=None):
    """Convert val to float, returning fallback on failure or if NaN."""
    try:
        f = float(str(val).replace('%', '').strip())
        return f if not (f != f) else fallback  # f != f is True only for NaN
    except (ValueError, TypeError):
        return fallback


def parse_newssrc(raw):
    """Parse q10_newssrc stored as a Python-list string into a Python list."""
    if not raw or str(raw).strip() in ('', 'nan', 'None'):
        return []
    try:
        parsed = ast.literal_eval(str(raw))
        if isinstance(parsed, list):
            return [str(s).strip() for s in parsed if str(s).strip()]
    except Exception:
        pass
    # Fallback: strip brackets and split on commas
    s = str(raw).strip().strip('[]')
    return [x.strip().strip("'\"") for x in s.split(',') if x.strip()]


def fmt_list(items):
    """Return a natural-language comma-and list from a Python list."""
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def is_missing(val):
    """Return True if val is empty / NaN / 'prefer not to say' variant."""
    return str(val).strip().lower() in (
        '', 'nan', 'none', 'prefer not to say', 'prefer not to',
        'i do not feel close to any party'
    )


def lr_description(lr_val):
    """Return a natural-language description of a 0–10 LR score."""
    if lr_val <= 1:
        return "very left-wing"
    elif lr_val <= 3:
        return "left of centre"
    elif lr_val <= 4:
        return "slightly left of centre"
    elif lr_val == 5:
        return "centrist"
    elif lr_val <= 6:
        return "slightly right of centre"
    elif lr_val <= 8:
        return "right of centre"
    else:
        return "very right-wing"


def trust_qualifier(val):
    """Return a verbal qualifier for a 1–7 trust slider value."""
    if val <= 1:
        return "no"
    elif val <= 2:
        return "very little"
    elif val <= 3:
        return "little"
    elif val <= 4:
        return "moderate"
    elif val <= 5:
        return "fairly high"
    elif val <= 6:
        return "high"
    else:
        return "very high"


# ---------------------------------------------------------------------------
# Persona renderer
# ---------------------------------------------------------------------------

def build_persona(row):
    """
    Return a multi-paragraph first-person persona string for one participant.
    Encodes Q1–Q18 only (Q15 excluded). No outcome data.
    """
    paragraphs = []

    # ------------------------------------------------------------------
    # Paragraph 1 — Demographics
    # ------------------------------------------------------------------
    age       = str(row.get('q01_age',      '')).strip()
    gender    = str(row.get('q02_gender',   '')).strip()
    region    = str(row.get('q04_region',   '')).strip()
    education = str(row.get('q03_education', '')).strip()
    income    = str(row.get('q05_income',   '')).strip()

    gender_open = {
        'Man':        'I am a man',
        'Woman':      'I am a woman',
        'Non-binary': 'I am non-binary',
    }.get(gender, 'I am a person who identifies as ' + gender if not is_missing(gender) else 'I am a person')

    age_str    = f"in the {age} age group" if not is_missing(age) else "of unspecified age"
    region_str = f"living in {region}" if not is_missing(region) else "in the UK"

    demo = [f"{gender_open} {age_str}, {region_str}."]
    demo.append(
        f"My highest level of education is {education}."
        if not is_missing(education)
        else "I prefer not to say what my level of education is."
    )
    demo.append(
        f"My approximate annual household income before tax is {income}."
        if not is_missing(income)
        else "I prefer not to say what my household income is."
    )
    paragraphs.append(" ".join(demo))

    # ------------------------------------------------------------------
    # Paragraph 2 — Political profile
    # ------------------------------------------------------------------
    lr_raw   = safe_float(row.get('q06_lr'))
    party    = str(row.get('q07_party',    '')).strip()
    polint   = str(row.get('q08_polint',   '')).strip()
    newsfreq = str(row.get('q09_newsfreq', '')).strip()
    newssrcs = parse_newssrc(row.get('q10_newssrc'))

    pol = []
    if lr_raw is not None:
        pol.append(
            f"On a 0–10 left-right scale (0 = very left-wing, 10 = very right-wing), "
            f"I place myself at {lr_raw:.0f} out of 10, which I would describe as {lr_description(lr_raw)}."
        )
    else:
        pol.append("I prefer not to place myself on a left-right political scale.")

    if not is_missing(party):
        pol.append(f"I feel closest to the {party}.")
    else:
        pol.append("I do not feel close to any particular political party, or prefer not to say.")

    if not is_missing(polint):
        pol.append(f"I am {polint.lower()} in politics.")

    if not is_missing(newsfreq):
        pol.append(f"I follow news about politics and current affairs {newsfreq.lower()}.")

    if newssrcs:
        pol.append(f"My main news sources are: {fmt_list(newssrcs)}.")
    else:
        pol.append("I do not follow the news regularly or did not specify my news sources.")

    paragraphs.append(" ".join(pol))

    # ------------------------------------------------------------------
    # Paragraph 3 — Institutional trust, budget knowledge, media scepticism
    # ------------------------------------------------------------------
    tgov  = safe_float(row.get('q11_trust_gov'))
    tsci  = safe_float(row.get('q12_trust_sci'))
    budg  = str(row.get('q13_budgknow', '')).strip()
    scep  = str(row.get('q14_sceptic',  '')).strip()

    trust = []
    if tgov is not None:
        trust.append(
            f"I have {trust_qualifier(tgov)} trust in the UK government to tell the truth "
            f"({tgov:.0f} out of 7)."
        )
    if tsci is not None:
        trust.append(
            f"I have {trust_qualifier(tsci)} trust in scientists and scientific researchers "
            f"({tsci:.0f} out of 7)."
        )
    if not is_missing(budg):
        trust.append(
            f"I consider myself {budg.lower()} about how the UK government spends public money."
        )
    if not is_missing(scep):
        scep_l = scep.lower()
        if scep_l.startswith('strongly agree'):
            scep_sent = "I strongly agree that I tend to be sceptical of claims I see in the news or on social media."
        elif scep_l.startswith('agree'):
            scep_sent = "I agree that I tend to be sceptical of claims I see in the news or on social media."
        elif scep_l.startswith('strongly disagree'):
            scep_sent = "I strongly disagree that I tend to be sceptical of claims in the news or on social media — I generally trust what I read."
        elif scep_l.startswith('disagree'):
            scep_sent = "I disagree that I am especially sceptical of claims in the news or on social media."
        else:
            scep_sent = "I neither particularly agree nor disagree that I tend to be sceptical of news or social media claims."
        trust.append(scep_sent)

    if trust:
        paragraphs.append(" ".join(trust))

    # ------------------------------------------------------------------
    # Paragraph 4 — Parenting status (Q16)
    # ------------------------------------------------------------------
    children = str(row.get('q16_children', '')).strip()
    if children == 'Yes':
        paragraphs.append("I have children under the age of 18 currently living in my household.")
    elif children == 'No':
        paragraphs.append("I do not have children under the age of 18 currently living in my household.")
    else:
        paragraphs.append("I prefer not to say whether I have children under 18 in my household.")

    # ------------------------------------------------------------------
    # Paragraph 5 — Numeracy (Q17, Q18)
    # ------------------------------------------------------------------
    num_lines = []

    # Q17 — frequency / percentage question (correct = 20%)
    # Confirmatory data has q17_num1 (text entry); q17_num1_n not present.
    n17 = safe_float(row.get('q17_num1_n'))   # present in benchmark, absent in confirmatory
    if n17 is None:
        n17 = safe_float(row.get('q17_num1'))  # raw text entry (confirmatory path)
    if n17 is not None:
        correct17 = abs(n17 - Q17_CORRECT) == 0
        verdict17 = "which is correct" if correct17 else f"which is incorrect (the correct answer is 20%)"
        n17_disp = int(n17) if n17 == int(n17) else n17
        num_lines.append(
            f"When asked what percentage chance there is of picking a red ball from a bag of 100 "
            f"(20 red, 80 blue), I answered {n17_disp}% — {verdict17}."
        )
    else:
        num_lines.append(
            "I did not give a valid numeric answer to the first numeracy question "
            "(probability of picking a red ball)."
        )

    # Q18 — conditional probability (correct ≈ 33%)
    # Confirmatory data has q18_num2 (text entry); q18_num2_n not present.
    n18 = safe_float(row.get('q18_num2_n'))   # present in benchmark, absent in confirmatory
    if n18 is None:
        n18 = safe_float(row.get('q18_num2'))  # raw text entry (confirmatory path)
    if n18 is not None:
        correct18 = abs(n18 - Q18_CORRECT) <= Q18_TOL
        verdict18 = "which is correct" if correct18 else f"which is incorrect (the correct answer is approximately 33%)"
        n18_disp = int(n18) if n18 == int(n18) else n18
        num_lines.append(
            f"When asked a conditional probability question about the proportion of newspaper "
            f"readers who are under 30 in a hypothetical town, I answered {n18_disp}% — {verdict18}."
        )
    else:
        num_lines.append(
            "I did not give a valid numeric answer to the second numeracy question "
            "(conditional probability about newspaper readers)."
        )

    paragraphs.append(" ".join(num_lines))

    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------------------
# Stratified sample for review
# ---------------------------------------------------------------------------

def stratified_review_sample(df, personas_df, n_per_arm=10, seed=42):
    """
    Return up to n_per_arm row indices per condition, stratified by LR quintile,
    with at least 1 parent-household participant per arm.
    """
    rng = np.random.default_rng(seed)
    sample_indices = []

    df = df.copy()
    df['lr_n'] = df['q06_lr'].apply(safe_float)

    for cond in ['T', 'C']:
        sub = df[df['condition'] == cond].copy().reset_index()
        sub['orig_idx'] = sub['index']

        # Assign LR quintile (fill missing with median)
        lr_med = sub['lr_n'].median()
        sub['lr_filled'] = sub['lr_n'].fillna(lr_med)
        try:
            sub['quintile'] = pd.qcut(sub['lr_filled'], q=5, labels=False, duplicates='drop')
        except ValueError:
            sub['quintile'] = 0  # fallback if too few unique values

        picked = []
        for q in sorted(sub['quintile'].dropna().unique()):
            bucket = sub[sub['quintile'] == q]['orig_idx'].tolist()
            k = min(2, len(bucket))
            chosen = rng.choice(bucket, size=k, replace=False).tolist()
            picked.extend(chosen)

        picked = picked[:n_per_arm]

        # Ensure at least one parent in the arm
        parent_idxs = sub[sub['q16_children'] == 'Yes']['orig_idx'].tolist()
        has_parent = any(df.loc[i, 'q16_children'] == 'Yes' for i in picked if i < len(df))
        if not has_parent and parent_idxs:
            # Swap in a parent (replace the last picked)
            picked[-1] = int(rng.choice(parent_idxs, size=1)[0])

        sample_indices.extend(picked)

    return sample_indices[:20]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    random.seed(42)
    np.random.seed(42)

    df_raw = pd.read_csv(DATA_PATH, dtype=str)
    print(f"Loaded {len(df_raw)} participants from {DATA_PATH}")

    # Apply exclusion: attention check failures
    df = df_raw[df_raw['fail_either'] == '0'].copy().reset_index(drop=True)
    print(f"After fail_either==0 exclusion: N={len(df)} "
          f"(T={( df['condition']=='T').sum()}, C={(df['condition']=='C').sum()})")
    print(f"Claim order distribution:\n{df['claim_order'].value_counts().to_string()}")

    # Build all personas
    records = []
    for _, row in df.iterrows():
        pid         = str(row['PROLIFIC_PID']).strip()
        condition   = str(row['condition']).strip()
        claim_order = str(row['claim_order']).strip()
        persona     = build_persona(row)
        records.append({
            'PROLIFIC_PID': pid,
            'condition':    condition,
            'claim_order':  claim_order,
            'persona_text': persona,
        })

    personas_df = pd.DataFrame(records)
    personas_df.to_csv(PERSONAS_PATH, index=False)
    print(f"Wrote {len(personas_df)} personas → {PERSONAS_PATH}")

    # --- Build review sample ---
    sample_idxs = stratified_review_sample(df, personas_df, n_per_arm=10, seed=42)

    with open(SAMPLE_PATH, 'w', encoding='utf-8') as f:
        f.write("PERSONA REVIEW SAMPLE (Confirmatory Study)\n")
        f.write("20 agent personas (10 Treatment, 10 Control)\n")
        f.write("Stratified by LR quintile; ≥1 parent per arm\n")
        f.write(f"Total personas in dataset: {len(personas_df)}\n")
        f.write("=" * 72 + "\n\n")

        for rank, idx in enumerate(sample_idxs, 1):
            row  = df.iloc[idx]
            pid  = str(row['PROLIFIC_PID']).strip()
            cond = str(row['condition']).strip()
            lr   = row.get('q06_lr', 'N/A')
            age  = row.get('q01_age', 'N/A')
            gen  = row.get('q02_gender', 'N/A')
            par  = row.get('q16_children', 'N/A')
            cord = row.get('claim_order', 'N/A')

            ptext_match = personas_df.loc[
                personas_df['PROLIFIC_PID'] == pid, 'persona_text'
            ].values
            if len(ptext_match) == 0:
                continue
            ptext = ptext_match[0]

            arm_label = "TREATMENT" if cond == 'T' else "CONTROL"
            f.write(
                f"{'─' * 72}\n"
                f"Persona {rank:02d}  |  {arm_label}  |  "
                f"Order: {cord}  |  LR: {lr}  |  Age: {age}  |  Gender: {gen}  |  Children: {par}\n"
                f"{'─' * 72}\n\n"
            )
            f.write(ptext)
            f.write("\n\n")

    print(f"Wrote review sample ({len(sample_idxs)} personas) → {SAMPLE_PATH}")


if __name__ == '__main__':
    main()
