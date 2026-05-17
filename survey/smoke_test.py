#!/usr/bin/env python3
"""
Smoke test for the MAS-Misinfo GitHub Pages + Google Apps Script pipeline.

Tests:
  T1  Page load  — GitHub Pages returns HTTP 200 with correct HTML
  T2  Cell hash  — SHA-256 cell assignment produces correct distribution
  T3  Auth block — wrong secret returns ok('auth_error')
  T4  PID block  — malformed PID (non-TEST_) returns ok('pid_error')
  T5  Duration   — too-short duration returns ok('duration_error')
  T6  Happy path — valid TEST_ payload returns ok('success') + Sheet row written
  T7  Dedup      — second POST with same PID returns ok('duplicate')

Usage:
    python3 smoke_test.py --endpoint https://script.google.com/macros/s/AKfycb.../exec

After run: manually verify in Google Sheet that one row appeared for TEST_SMOKE_001.
"""

import argparse
import hashlib
import json
import sys
import time

import requests

# ── Config ──────────────────────────────────────────────────────────────────

SURVEY_URL   = "https://sjankin.com/mas-misinfo-survey/"
SECRET       = "Xm9Kp4nL7qR2wT5s"   # must match Code.gs CONFIG.SECRET
TEST_PID     = "TEST_SMOKE_001"
SALT         = "3d7fa8b2e4c961f05a3d7b8e2c9f4a1d"  # must match survey.js SALT constant

# ── Cell-assignment replication ─────────────────────────────────────────────

CLAIM_ORDERS = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
CONDITIONS   = ["T", "C"]
CELLS        = [f"{c}_{o}" for o in CLAIM_ORDERS for c in CONDITIONS]   # 12 cells


def sha256_cell(pid: str) -> str:
    digest = hashlib.sha256((pid + SALT).encode()).hexdigest()
    idx    = int(digest[:8], 16) % 12
    return CELLS[idx]


# ── Minimal realistic survey payload ────────────────────────────────────────

def make_payload(pid: str, duration: int = 180) -> dict:
    cell  = sha256_cell(pid)
    cond  = cell.split("_")[0]
    order = cell.split("_")[1]
    now   = int(time.time())
    return {
        "secret":       SECRET,
        "prolific_pid": pid,
        "study_id":     "TEST_STUDY",
        "session_id":   "TEST_SESSION",
        "cell":         cell,
        "condition":    cond,
        "claim_order":  order,
        "ts_arrived":   now - duration,
        "ts_submitted": now,
        "duration_sec": duration,
        # Demographics
        "q01_age":      "25-34",
        "q02_gender":   "Female",
        "q03_education":"Undergraduate degree",
        "q04_region":   "London",
        "q05_income":   "£25,000–£34,999",
        "q06_lr":       5,
        "q07_party":    "Labour",
        "q08_polint":   "Sometimes",
        "q09_newsfreq": "Often",
        "q10_newssrc":  "BBC News website or app",
        "q11_trust_gov":4,
        "q12_trust_sci":6,
        "q13_budgknow": "Somewhat knowledgeable",
        "q14_sceptic":  "Agree",
        "q15_attn1":    "Agree",
        "q16_children": "No",
        "q17_num1":     20,
        "q18_num2":     33,
        # Outcomes
        "cred_pre_a":   3, "share_pre_a":  50,
        "cred_post_a":  2, "share_post_a": 20,
        "cred_pre_b":   3, "share_pre_b":  50,
        "cred_post_b":  2, "share_post_b": 30,
        "cred_pre_c":   4, "share_pre_c":  60,
        "cred_post_c":  2, "share_post_c": 10,
        "attn2":        2,
        "user_agent":   "SmokeTest/1.0",
        "screen_width": 1440,
    }


# ── Test helpers ─────────────────────────────────────────────────────────────

PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"
results = []


def check(name: str, ok: bool, detail: str = ""):
    symbol = PASS if ok else FAIL
    line   = f"  {symbol}  {name}"
    if detail:
        line += f"  [{detail}]"
    print(line)
    results.append((name, ok))


def post(endpoint: str, payload: dict) -> dict:
    r = requests.post(endpoint, json=payload, timeout=30)
    return r.json() if r.ok else {"status": f"http_{r.status_code}"}


# ── Tests ────────────────────────────────────────────────────────────────────

def t1_page_load():
    print("\nT1  Page load")
    r = requests.get(SURVEY_URL, timeout=15)
    check("HTTP 200",              r.status_code == 200, f"got {r.status_code}")
    check("Contains survey title", "University of Birmingham" in r.text,
          "title keyword not found")


def t2_cell_hash():
    print("\nT2  Cell hash distribution (N=1200 synthetic PIDs)")
    from collections import Counter
    counts = Counter(sha256_cell(f"TEST_SYNTH_{i:04d}") for i in range(1200))
    min_c, max_c = min(counts.values()), max(counts.values())
    expected = 1200 // 12   # = 100
    check("All 12 cells populated",  len(counts) == 12, f"got {len(counts)}")
    check("Balanced (max ≤ 2× min)", max_c <= 2 * min_c,
          f"range {min_c}–{max_c} per cell (expected ~{expected})")


def t3_auth_block(endpoint: str):
    print("\nT3  Auth block (wrong secret)")
    p = make_payload("TEST_AUTH_FAIL")
    p["secret"] = "WRONG_SECRET"
    resp = post(endpoint, p)
    check("Returns auth_error", resp.get("status") == "auth_error", str(resp))


def t4_pid_block(endpoint: str):
    print("\nT4  PID format block (non-TEST_, non-hex-24)")
    p = make_payload("TEST_PID_FAIL")
    p["prolific_pid"] = "invalid-pid-here"
    resp = post(endpoint, p)
    check("Returns pid_error", resp.get("status") == "pid_error", str(resp))


def t5_duration_block(endpoint: str):
    print("\nT5  Duration block (< 120 s)")
    p = make_payload("TEST_DUR_FAIL", duration=30)
    resp = post(endpoint, p)
    check("Returns duration_error", resp.get("status") == "duration_error", str(resp))


def t6_happy_path(endpoint: str):
    print(f"\nT6  Happy path  (PID={TEST_PID})")
    cell = sha256_cell(TEST_PID)
    print(f"      Assigned cell: {cell}")
    p    = make_payload(TEST_PID)
    resp = post(endpoint, p)
    check("Returns success", resp.get("status") == "success", str(resp))
    print(f"      → Verify in Google Sheet: one row with prolific_pid={TEST_PID}")


def t7_dedup(endpoint: str):
    print(f"\nT7  Deduplication  (same PID={TEST_PID})")
    p    = make_payload(TEST_PID)
    resp = post(endpoint, p)
    check("Returns duplicate", resp.get("status") == "duplicate", str(resp))


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True,
                        help="Apps Script web app URL (exec endpoint)")
    args = parser.parse_args()

    endpoint = args.endpoint.rstrip("/")
    print(f"=== MAS-Misinfo Smoke Test ===")
    print(f"Survey:   {SURVEY_URL}")
    print(f"Endpoint: {endpoint}")

    t1_page_load()
    t2_cell_hash()
    t3_auth_block(endpoint)
    t4_pid_block(endpoint)
    t5_duration_block(endpoint)
    t6_happy_path(endpoint)
    t7_dedup(endpoint)

    passed = sum(1 for _, ok in results if ok)
    total  = len(results)
    print(f"\n{'='*40}")
    print(f"Results: {passed}/{total} passed")
    if passed == total:
        print("ALL TESTS PASSED — plumbing is good.")
    else:
        failed = [n for n, ok in results if not ok]
        print(f"FAILED: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
