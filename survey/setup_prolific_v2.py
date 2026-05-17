#!/usr/bin/env python3
"""
Create a single fresh Prolific study for the GitHub Pages survey.
(MAS-Misinfo confirmatory run — Liao, Lim & Jankin 2026)

The new design uses ONE study (not T + C separately):
  - Cell assignment (condition + claim order) is done via SHA-256(PID + SALT)
    inside the GitHub Pages survey — so a single Prolific study URL works.
  - All previous study participants are excluded.

Output: phase2/survey/prolific_study_v2.json

Run: python3 setup_prolific_v2.py [--dry-run]
"""

import argparse
import json
import os
import random
import string
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

PROLIFIC_TOKEN   = os.environ["PROLIFIC_API_TOKEN"]
WORKSPACE_ID     = "628746a27972f34afac6d59d"   # TimeProject2
PROJECT_ID       = "69be600bc2e4094ee1fef635"   # HumanBench ERN_5773-Mar2026
PROLIFIC_BASE    = "https://api.prolific.com/api/v1"
PROLIFIC_HEADERS = {
    "Authorization": f"Token {PROLIFIC_TOKEN}",
    "Content-Type":  "application/json",
}

SURVEY_BASE_URL = "https://sjankin.com/mas-misinfo-survey/"

# All previous study IDs to exclude (pilots + main completed runs)
EXCLUDE_STUDY_IDS = [
    "69be6046b19bd192ecee98ff",   # Pilot Treatment (run 1)
    "69be6047fa89302f61937004",   # Pilot Control (run 1)
    "69be613c947faf25674d3ed7",   # Pilot Treatment (run 2)
    "69be613dcde6f4b2f73a56cb",   # Pilot Control (run 2)
    "69bf1371218058010f254d75",   # Main Treatment (completed, N~484)
    "69bf1373845b4e31aa1f0226",   # Main Control   (completed, N~484)
    "69c9a2702ee52c2caf28076f",   # Repair Pilot 1 (paused)
    "69eaa830cba71af8bd5c694a",   # Repair Pilot 2 (paused)
]

STUDY_DESCRIPTION = (
    "<p><b>About this study</b></p>"
    "<p>We are researchers at the University of Birmingham (School of Government) "
    "studying how people evaluate statements and claims they encounter online.</p>"
    "<p><b>What you will do:</b> You will read three short statements "
    "and answer questions about each one — rating how accurate each statement seems "
    "and how likely you would be to share it. You will also answer some background "
    "questions about yourself.</p>"
    "<p><b>Duration:</b> Approximately 10–12 minutes.</p>"
    "<p>Ethics reference: ERN_5773-Mar2026 (University of Birmingham).</p>"
    "<p>Contact: y.liao.1@bham.ac.uk</p>"
)


def make_code(n: int = 8) -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


def build_study_payload(completion_code: str, total_places: int) -> dict:
    survey_url = (
        f"{SURVEY_BASE_URL}"
        f"?PROLIFIC_PID={{{{%PROLIFIC_PID%}}}}"
        f"&STUDY_ID={{{{%STUDY_ID%}}}}"
        f"&SESSION_ID={{{{%SESSION_ID%}}}}"
    )
    return {
        "name":                    "How People Evaluate Online Statements",
        "internal_name":           "HumanBench_Confirmatory_v2",
        "description":             STUDY_DESCRIPTION,
        "external_study_url":      survey_url,
        "prolific_id_option":      "url_parameters",
        "completion_option":       "url",
        "completion_codes": [{
            "code":       completion_code,
            "code_type":  "COMPLETED",
            "actions":    [{"action": "AUTOMATICALLY_APPROVE"}],
        }],
        "total_available_places":  total_places,
        "estimated_completion_time": 10,       # minutes (revised up: 10–12 min per spec)
        "reward":                  150,        # pence (£1.50 ≈ £9/hr for 10 min)
        "device_compatibility":    ["desktop", "tablet"],
        "peripheral_requirements": [],
        "filters": [
            {
                "filter_id":       "current-country-of-residence",
                "selected_values": ["0"],      # 0 = United Kingdom
            },
            {
                "filter_id":       "age",
                "selected_range":  {"lower": 18, "upper": 100},
            },
        ],
        "workspace_id":      WORKSPACE_ID,
        "project":           PROJECT_ID,
        "study_type":        "SINGLE",
        "exclusion_studies": EXCLUDE_STUDY_IDS,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print payload without creating study")
    parser.add_argument("--places", type=int, default=1200,
                        help="Total participant slots (default 1200, targets ~1080 post-exclusion)")
    args = parser.parse_args()

    completion_code = make_code()
    payload = build_study_payload(completion_code, args.places)

    print("=== MAS-Misinfo Prolific Setup v2 ===")
    print(f"Survey URL:       {payload['external_study_url']}")
    print(f"Completion code:  {completion_code}")
    print(f"Completion URL:   https://app.prolific.com/submissions/complete?cc={completion_code}")
    print(f"Total places:     {args.places}")
    print(f"Reward:           {payload['reward']}p (£{payload['reward']/100:.2f})")
    print(f"Est. time:        {payload['estimated_completion_time']} min")
    print(f"Excluded studies: {len(EXCLUDE_STUDY_IDS)}")
    print()

    if args.dry_run:
        print("--- DRY RUN: payload ---")
        print(json.dumps(payload, indent=2))
        print("\nNo study created.")
        return

    print("Creating Prolific study (DRAFT)...")
    r = requests.post(
        f"{PROLIFIC_BASE}/studies/",
        headers=PROLIFIC_HEADERS,
        json=payload,
        timeout=30,
    )
    if not r.ok:
        print(f"ERROR {r.status_code}: {r.text[:500]}")
        sys.exit(1)

    study = r.json()
    study_id = study["id"]
    print(f"  Study created: {study_id}  (status={study.get('status','?')})")

    results = {
        "study_id":        study_id,
        "study_url":       f"https://app.prolific.com/researcher/workspaces/studies/{study_id}",
        "survey_url":      payload["external_study_url"],
        "completion_code": completion_code,
        "completion_url":  f"https://app.prolific.com/submissions/complete?cc={completion_code}",
        "total_places":    args.places,
        "reward_pence":    payload["reward"],
        "workspace_id":    WORKSPACE_ID,
        "project_id":      PROJECT_ID,
        "status":          study.get("status", "UNPUBLISHED"),
    }

    out = Path(__file__).parent / "prolific_study_v2.json"
    out.write_text(json.dumps(results, indent=2))

    print(f"\n=== Done ===")
    print(f"Study ID:         {study_id}")
    print(f"Prolific URL:     {results['study_url']}")
    print(f"Completion URL:   {results['completion_url']}")
    print(f"Saved to:         {out}")
    print(f"\nNext steps:")
    print(f"  1. Add ENDPOINT (Apps Script URL) to survey.js")
    print(f"  2. Add COMPLETION_URL to survey.js: {results['completion_url']}")
    print(f"  3. Push updated survey.js to GitHub Pages")
    print(f"  4. Review study on Prolific and publish: {results['study_url']}")


if __name__ == "__main__":
    main()
