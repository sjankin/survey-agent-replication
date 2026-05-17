#!/usr/bin/env python3
"""
Post preregistration to OSF for MAS-Misinfo (Liao, Lim & Jankin 2026).

Workflow:
  1. Create private OSF project
  2. Add co-authors as contributors
  3. Upload preregistration PDF to project files
  4. Create draft registration (OSF Preregistration schema)
  5. Fill required schema fields
  6. Submit with 4-year embargo (private until lifted)

Run from:  phase2/preregistration/
"""

import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

# ── Config ─────────────────────────────────────────────────────────────────
ENV_PATH = Path(__file__).parent.parent / ".env"
load_dotenv(ENV_PATH)

TOKEN   = os.environ["OSF_token"]
BASE    = "https://api.osf.io/v2"
WB_BASE = "https://files.osf.io/v1"         # WaterButler file API
SCHEMA_ID   = "697b72f611a8e98484c6139b"     # OSF Preregistration (latest)
PDF_PATH    = Path(__file__).parent / "main.pdf"
RESULTS_PATH = Path(__file__).parent / "osf_registration.json"

EMBARGO_DATE = (datetime.utcnow() + timedelta(days=4*365)).strftime("%Y-%m-%dT00:00:00")

AUTH  = {"Authorization": f"Bearer {TOKEN}"}
JSONAPI = {**AUTH, "Content-Type": "application/vnd.api+json"}

# Study metadata (fills OSF Preregistration schema text fields)
STUDY_TITLE = (
    "Human Benchmarking of Survey-Grounded Multi-Agent LLM Simulations: "
    "A Pre-Registered RCT (UK Study)"
)
STUDY_DESCRIPTION = (
    "Pre-registered two-study RCT. Study 1 (confirmatory): N=1,080 UK adults recruited "
    "via Prolific in a 2 (treatment/control) × 6 (claim order) design. "
    "Participants evaluate three misinformation claims (UK science R&D spending, "
    "UK overseas aid spending, sugar and children's behaviour) before and after "
    "seeing factual corrections (treatment) or neutral fillers (control). "
    "Primary outcomes: credibility change for Claims A and B (direct correction); "
    "spillover to pre-credibility of the second claim in each participant's order. "
    "Primary HTE moderators: left-right self-placement, trust in government (Claims A/B), "
    "trust in scientists (Claims A/C), parenting status (Claim C only). "
    "Ethics reference: ERN_5773-Mar2026. Full preregistration PDF attached."
)
HYPOTHESES = (
    "H1a: Factual correction reduces credibility of Claim A (Science R&D) in the treatment arm. "
    "H1b: Factual correction reduces sharing intention for Claim A. "
    "H2a/b: Same for Claim B (Overseas Aid). "
    "H3: Correction of Claim A spills over to reduce pre-credibility of the second claim. "
    "H4–H8: Heterogeneous treatment effects by left-right placement, trust in government, "
    "trust in scientists, and parenting status. "
    "Full hypotheses in attached preregistration PDF."
)
DESIGN = (
    "Between-subjects randomised controlled trial. 12 cells: 2 conditions (treatment/control) "
    "× 6 claim orders (ABC/ACB/BAC/BCA/CAB/CBA). Cell assignment via SHA-256 hash of "
    "Prolific PID + fixed salt. Survey hosted on GitHub Pages with Google Apps Script backend. "
    "Full design in attached preregistration PDF."
)
SAMPLING = (
    "1,080 UK adult Prolific participants (post-exclusion target; 90 per cell). "
    "Overrecruitment: ~1,200. Minimum N: 720. Exclusion criteria: failed both attention "
    "checks (Q15 + post-claim check), duplicate PID, completion time < 120 s, missing "
    "primary outcomes, prior participation in scaled pilot. "
    "Power analysis in Appendix A of preregistration PDF."
)
ANALYSIS = (
    "Primary estimator: first-position ANCOVA (participants receiving the focal claim first). "
    "Secondary: pooled ANCOVA with claim-order fixed effects; DiD (post-pre) as sensitivity. "
    "Multiplicity: Holm-Bonferroni on primary family (cred + share for Claims A and B). "
    "HTE: OLS interaction models with pre-specified moderators. "
    "Full pre-analysis plan in attached preregistration PDF (ERN_5773-Mar2026)."
)

# ── Helpers ─────────────────────────────────────────────────────────────────

def check(r, label=""):
    if not r.ok:
        print(f"ERROR {label}: {r.status_code} {r.text[:300]}")
        sys.exit(1)
    return r.json()

def get(url, **kw):
    return requests.get(url, headers=AUTH, **kw)

def post(url, payload, **kw):
    return requests.post(url, headers=JSONAPI, json=payload, **kw)

def patch(url, payload, **kw):
    return requests.patch(url, headers=JSONAPI, json=payload, **kw)


# ── Step 1: Create project ───────────────────────────────────────────────────

def create_project():
    print("Creating OSF project…")
    payload = {
        "data": {
            "type": "nodes",
            "attributes": {
                "title":       STUDY_TITLE,
                "category":    "project",
                "public":      False,
                "description": STUDY_DESCRIPTION,
                "tags":        ["preregistration", "misinformation", "LLM", "RCT",
                                "Prolific", "UK", "multi-agent-simulation"]
            }
        }
    }
    r = post(f"{BASE}/nodes/", payload)
    d = check(r, "create_project")
    node_id  = d["data"]["id"]
    node_url = d["data"]["links"]["html"]
    print(f"  ✓ Project created: {node_url}  (id={node_id})")
    return node_id


# ── Step 2: Add contributors ─────────────────────────────────────────────────

def find_user_by_name(name_fragment):
    """Search OSF users by name; return first match id or None."""
    r = get(f"{BASE}/users/", params={"filter[full_name]": name_fragment})
    if not r.ok:
        return None
    results = r.json().get("data", [])
    if results:
        return results[0]["id"]
    return None

def add_contributor(node_id, user_id=None, full_name=None, email=None,
                    permission="write", bibliographic=True):
    """Add a registered user (by user_id) or unregistered user (by email)."""
    if user_id:
        payload = {
            "data": {
                "type": "contributors",
                "attributes": {
                    "permission":    permission,
                    "bibliographic": bibliographic,
                },
                "relationships": {
                    "users": {"data": {"type": "users", "id": user_id}}
                }
            }
        }
    else:
        # Unregistered contributor invitation
        payload = {
            "data": {
                "type": "contributors",
                "attributes": {
                    "permission":    permission,
                    "bibliographic": bibliographic,
                    "full_name":     full_name,
                    "email":         email,
                }
            }
        }
    r = post(f"{BASE}/nodes/{node_id}/contributors/", payload)
    if r.ok:
        print(f"  ✓ Contributor added: {full_name or user_id}")
    else:
        print(f"  ! Contributor add failed ({r.status_code}) for {full_name or user_id}: {r.text[:200]}")

def add_all_contributors(node_id):
    print("Adding contributors…")
    contributors = [
        {"full_name": "Author 1", "email": "author1@institution.ac.uk"},
        {"full_name": "Author 2", "email": "author2@institution.ac.uk"},
    ]
    for c in contributors:
        # Try to find by name first
        uid = find_user_by_name(c["full_name"])
        if uid:
            add_contributor(node_id, user_id=uid,
                            full_name=c["full_name"], permission="write")
        else:
            add_contributor(node_id, full_name=c["full_name"],
                            email=c["email"], permission="write")
        time.sleep(0.5)


# ── Step 3: Upload PDF ───────────────────────────────────────────────────────

def upload_pdf(node_id):
    print(f"Uploading preregistration PDF ({PDF_PATH.name})…")
    if not PDF_PATH.exists():
        print(f"  ! PDF not found at {PDF_PATH}")
        return None

    upload_url = (
        f"{WB_BASE}/resources/{node_id}/providers/osfstorage/"
        f"?kind=file&name={PDF_PATH.name}"
    )
    with open(PDF_PATH, "rb") as f:
        r = requests.put(
            upload_url,
            headers={**AUTH, "Content-Type": "application/octet-stream"},
            data=f,
        )
    if r.ok:
        file_id = r.json()["data"]["id"]
        print(f"  ✓ PDF uploaded (file id={file_id})")
        return file_id
    else:
        print(f"  ! Upload failed: {r.status_code} {r.text[:200]}")
        return None


# ── Step 4: Create draft registration ───────────────────────────────────────

def create_draft(node_id):
    print("Creating draft registration…")
    payload = {
        "data": {
            "type": "draft_registrations",
            "attributes": {
                "registration_metadata": {}
            },
            "relationships": {
                "registration_schema": {
                    "data": {
                        "type": "registration_schemas",
                        "id":   SCHEMA_ID
                    }
                }
            }
        }
    }
    r = post(f"{BASE}/nodes/{node_id}/draft_registrations/", payload)
    d = check(r, "create_draft")
    draft_id = d["data"]["id"]
    print(f"  ✓ Draft created (id={draft_id})")
    return draft_id, d["data"]


# ── Step 5: Inspect draft and fill required fields ───────────────────────────

def get_schema_blocks():
    """Return ordered list of (block_type, display_text) for atomic schema."""
    r = get(f"{BASE}/schemas/registrations/{SCHEMA_ID}/")
    blocks = r.json()["data"]["attributes"]["schema"]["blocks"]
    return blocks

def fill_draft(draft_id, draft_data):
    """
    For OSF atomic schema, registration_responses is a flat dict keyed by
    block index (as string). Inspect the draft's current responses structure,
    then fill in required text fields with study content.
    """
    print("Inspecting draft metadata structure…")

    # Get current draft to see response structure
    r = get(f"{BASE}/draft_registrations/{draft_id}/")
    if not r.ok:
        print(f"  ! Could not fetch draft: {r.status_code}")
        return

    draft = r.json()["data"]
    current_responses = draft["attributes"].get("registration_responses", {})
    print(f"  Current response keys: {list(current_responses.keys())[:10]}")

    # Fetch schema blocks to map index → block
    blocks = get_schema_blocks()
    input_blocks = [
        (i, b) for i, b in enumerate(blocks)
        if b["block_type"] in ("long-text-input", "short-text-input",
                                "single-select-input", "multi-select-input")
    ]
    print(f"  Schema has {len(input_blocks)} input blocks")

    # Build response mapping: for each input block, use index as key
    # and fill required text fields with study content
    # Map blocks to content based on their position and surrounding question-labels
    responses = {}

    # Walk through blocks identifying what each input corresponds to
    label = ""
    content_map = {
        "research question": HYPOTHESES,
        "hypothesis":        HYPOTHESES,
        "foreknowledge":     "",   # will select option
        "explanation":       "No data exists yet. Data collection begins after preregistration.",
        "study design":      DESIGN,
        "randomization":     "SHA-256 hash of Prolific PID + fixed salt maps to one of 12 cells (2 conditions × 6 claim orders).",
        "data collection":   SAMPLING,
        "sample size":       "Target N = 1,080 UK adults (post-exclusion). See preregistration PDF Appendix A for power analysis.",
        "stopping":          "See exclusion criteria in preregistration PDF. Minimum N = 720.",
        "measured variable": "Credibility (1–5 Likert) and sharing intention (0–100 slider) for each of 3 claims, measured pre- and post-correction. See preregistration PDF §3.4.",
        "manipulated":       "Factual correction vs neutral filler (between-subjects). Claim presentation order (6 permutations, counterbalanced).",
        "statistical":       ANALYSIS,
        "transformations":   "None pre-specified. Outcome variables used on original scale.",
        "inference":         "Holm-Bonferroni adjusted p < .05 for primary family of 4 tests. Full criteria in preregistration PDF §5.",
        "exclusion":         "E1: failed both attention checks. E2: duplicate PID. E3: completion time < 120 s. E4: missing primary outcomes. E5: prior pilot participation.",
        "missing":           "Participants missing any primary outcome excluded (E4). Moderator items treated as missing; main effects estimated on full sample.",
        "exploratory":       "HTE analyses for moderators Q6, Q11, Q12, Q13, Q14, Q16, Q17, Q18. Full list in preregistration PDF §5.",
        "other":             "Full preregistration document (23 pp) uploaded as PDF: main.pdf. Ethics reference: ERN_5773-Mar2026.",
    }

    for idx, block in enumerate(blocks):
        bt = block["block_type"]
        dt = block.get("display_text", "").lower().strip()

        if bt == "question-label":
            label = dt
            continue

        if bt == "long-text-input":
            key = str(idx)
            # Match label to content
            matched = ""
            for keyword, text in content_map.items():
                if keyword in label:
                    matched = text
                    break
            if not matched:
                matched = f"See attached preregistration PDF (main.pdf). Ethics ref: ERN_5773-Mar2026."
            responses[key] = matched

        elif bt == "short-text-input":
            responses[str(idx)] = STUDY_TITLE if "title" in label else ""

        elif bt == "single-select-input":
            # "foreknowledge" question: pick "Data does not yet exist"
            responses[str(idx)] = ""  # leave for select-input-option

        elif bt == "multi-select-input":
            responses[str(idx)] = []  # leave blank; will be valid for optional

        label = dt  # carry forward for next block

    # Patch the draft with responses
    payload = {
        "data": {
            "id":   draft_id,
            "type": "draft_registrations",
            "attributes": {
                "registration_responses": responses
            }
        }
    }
    r = patch(f"{BASE}/draft_registrations/{draft_id}/", payload)
    if r.ok:
        print(f"  ✓ Draft metadata filled ({len(responses)} fields)")
    else:
        print(f"  ! Fill failed: {r.status_code} {r.text[:400]}")


# ── Step 6: Submit with embargo ──────────────────────────────────────────────

def submit_registration(node_id, draft_id):
    print(f"Submitting registration with embargo until {EMBARGO_DATE[:10]}…")
    payload = {
        "data": {
            "type": "registrations",
            "attributes": {
                "draft_registration": draft_id,
                "registration_choice": "embargo",
                "lift_embargo":        EMBARGO_DATE,
            }
        }
    }
    r = post(f"{BASE}/nodes/{node_id}/registrations/", payload)
    if r.ok:
        d = r.json()["data"]
        reg_id  = d["id"]
        reg_url = d["links"].get("html", f"https://osf.io/{reg_id}/")
        print(f"  ✓ Registration submitted!")
        print(f"  ✓ URL:     {reg_url}")
        print(f"  ✓ ID:      {reg_id}")
        print(f"  ✓ Embargo: {EMBARGO_DATE[:10]}")
        return d
    else:
        print(f"  ! Submit failed: {r.status_code}")
        print(r.text[:600])
        return None


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("OSF Preregistration: MAS-Misinfo (Liao, Lim & Jankin 2026)")
    print("=" * 60)

    results = {}

    # 1. Create project
    node_id = create_project()
    results["node_id"]  = node_id
    results["node_url"] = f"https://osf.io/{node_id}/"
    time.sleep(1)

    # 2. Add contributors
    add_all_contributors(node_id)
    time.sleep(1)

    # 3. Upload PDF
    file_id = upload_pdf(node_id)
    results["file_id"] = file_id
    time.sleep(1)

    # 4. Create draft registration
    draft_id, draft_data = create_draft(node_id)
    results["draft_id"] = draft_id
    time.sleep(1)

    # 5. Fill draft fields
    fill_draft(draft_id, draft_data)
    time.sleep(1)

    # 6. Submit with embargo
    reg = submit_registration(node_id, draft_id)
    if reg:
        results["registration_id"]  = reg["id"]
        results["registration_url"] = reg["links"].get("html", f"https://osf.io/{reg['id']}/")
        results["embargo_end"]      = EMBARGO_DATE[:10]

    # Save results
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")
    print("\n=== DONE ===")
    if "registration_url" in results:
        print(f"Registration: {results['registration_url']}")
    print(f"Project:      {results['node_url']}")


if __name__ == "__main__":
    main()
