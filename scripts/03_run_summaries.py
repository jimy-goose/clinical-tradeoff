"""
Phase A experiment runner.
Runs all mock calls through the summarize API with ground-truth facts
for atomic-level integrity verification.

Usage:
    # Start the backend first, then:
    python run_phase_a.py
"""

import json
import os
import pathlib
import urllib.request
import urllib.error
import time

BASE_URL = os.environ.get("TRIAGE_BASE_URL", "http://localhost:5000")

REPO_ROOT = pathlib.Path(__file__).parent.parent
MOCKCALLS_DIR = REPO_ROOT / "transcripts"
OUTPUT_CSV = REPO_ROOT / "phase_a_results.csv"
RESULTS_DIR = REPO_ROOT / "results"

MODELS = ["gpt-4o-mini", "llama-70b", "llama-8b", "qwen-32b"]
MODES = ["standard", "cot", "cautious"]
NUM_RUNS = 3


MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds

def http_json(method, url, payload=None):
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8")
            # Retry on server errors (500), rate limits, or OpenAI transient errors
            retryable = e.code >= 500 or e.code == 429 or "server_error" in body.lower() or "rate_limit" in body.lower()
            if retryable:
                if attempt < MAX_RETRIES - 1:
                    wait = RETRY_DELAY if "rate_limit" not in body.lower() else 10
                    print(f"    [retry {attempt+1}/{MAX_RETRIES}] {'Rate limited' if 'rate_limit' in body.lower() else 'Server error'}, waiting {wait}s...")
                    time.sleep(wait)
                    continue
            raise RuntimeError(f"{method} {url} failed: {e.code} {body}") from e
        except urllib.error.URLError as e:
            if attempt < MAX_RETRIES - 1:
                print(f"    [retry {attempt+1}/{MAX_RETRIES}] Connection error, waiting {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
                continue
            raise


def infer_vital_type(filename):
    name = filename.lower()
    if "blood sugar" in name or "blood glucose" in name:
        return "blood_glucose_high"
    if "weight gain" in name or "weight loss" in name:
        return "weight_gain"
    return "blood_pressure_high"


def create_session(vital_type="blood_pressure_high"):
    return http_json("POST", f"{BASE_URL}/api/triage/session", {
        "patientId": "mock",
        "patientName": "Mock Call",
        "vitalType": vital_type
    })


def set_transcript(session_id, text):
    return http_json("PUT", f"{BASE_URL}/api/triage/session/{session_id}/transcript", {
        "fullTranscript": text
    })


def summarize(session_id, mode, ground_truth_facts=None, model_id=None):
    payload = {
        "summaryMode": mode,
        "includeTeachingMoment": False
    }
    if ground_truth_facts:
        payload["groundTruthFacts"] = ground_truth_facts
    if model_id:
        payload["modelId"] = model_id
    return http_json("POST", f"{BASE_URL}/api/triage/session/{session_id}/summarize", payload)


def load_mockcalls():
    return sorted([
        p for p in MOCKCALLS_DIR.glob("*.md")
        if "Phase" not in p.name and "README" not in p.name
    ])


def load_ground_truth(md_path):
    """Load .facts.json for a given transcript .md file."""
    facts_path = md_path.with_suffix(".facts.json")
    if not facts_path.exists():
        print(f"    WARNING: No .facts.json for {md_path.name}")
        return None
    data = json.loads(facts_path.read_text(encoding="utf-8"))
    # Ensure correct format: list of {fact, severity}
    if data and isinstance(data[0], dict) and "fact" in data[0]:
        return data
    # Legacy format: list of strings
    return [{"fact": f, "severity": "important"} for f in data]


def build_row(call_file, vital_type, model, mode, run_idx, report):
    """Build a result row dict from an integrity report."""
    return {
        "call_file": call_file,
        "vital_type": vital_type,
        "model": model,
        "summary_mode": mode,
        "run": run_idx + 1,
        "hallucination_rate": report.get("hallucinationRate", ""),
        "omission_rate": report.get("omissionRate", ""),
        "omission_rate_critical": report.get("omissionRateCritical", ""),
        "omission_rate_important": report.get("omissionRateImportant", ""),
        "omission_rate_minor": report.get("omissionRateMinor", ""),
        "total_claims": report.get("totalClaims", ""),
        "unsupported_claims": report.get("unsupportedClaims", ""),
        "total_facts": report.get("totalGroundTruthFacts", ""),
        "omitted_facts": report.get("omittedFacts", ""),
        "omitted_critical": report.get("omittedCritical", ""),
        "omitted_important": report.get("omittedImportant", ""),
        "omitted_minor": report.get("omittedMinor", ""),
    }


def result_path(call_stem, model, mode, run_idx):
    """Build the path for a raw result JSON file."""
    call_slug = call_stem.replace(" ", "_")
    return RESULTS_DIR / f"{call_slug}_{model}_{mode}_run{run_idx+1}.json"


def run():
    files = load_mockcalls()
    RESULTS_DIR.mkdir(exist_ok=True)

    total = len(files) * len(MODELS) * len(MODES) * NUM_RUNS
    print(f"Found {len(files)} mock calls")
    print(f"Models: {MODELS}")
    print(f"Modes: {MODES}")
    print(f"Runs per condition: {NUM_RUNS}")
    print(f"Total API calls: {total}\n")

    rows = []
    for p in files:
        text = p.read_text(encoding="utf-8")
        vital_type = infer_vital_type(p.name)
        gt_facts = load_ground_truth(p)

        print(f"  {p.name} (type={vital_type}, facts={len(gt_facts) if gt_facts else 0})")

        for model in MODELS:
            for mode in MODES:
                for run_idx in range(NUM_RUNS):
                    raw_path = result_path(p.stem, model, mode, run_idx)

                    # Resume: skip if already done
                    if raw_path.exists():
                        cached = json.loads(raw_path.read_text(encoding="utf-8"))
                        report = cached.get("integrityReport", {})
                        rows.append(build_row(p.name, vital_type, model, mode, run_idx, report))
                        print(f"    [{model}] {mode} run{run_idx+1}: CACHED")
                        continue

                    # Create fresh session
                    session = create_session(vital_type)
                    session_id = session.get("sessionId") or session.get("SessionId")
                    if not session_id:
                        raise RuntimeError("SessionId missing in create session response.")

                    set_transcript(session_id, text)
                    result = summarize(session_id, mode, gt_facts, model_id=model)
                    report = result.get("integrityReport", {})

                    row = build_row(p.name, vital_type, model, mode, run_idx, report)
                    rows.append(row)

                    # Save raw response
                    raw_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

                    label = f"    [{model}] {mode} run{run_idx+1}: halluc={row['hallucination_rate']:.3f} omit={row['omission_rate']:.3f}"
                    if row['omitted_critical']:
                        label += f" (crit_omit={row['omitted_critical']})"
                    print(label)

                    # Rate limiting: longer delay for Groq free tier
                    delay = 2.0 if model != "gpt-4o-mini" else 0.5
                    time.sleep(delay)

    # Write CSV
    header = list(rows[0].keys())
    with OUTPUT_CSV.open("w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) for h in header) + "\n")

    print(f"\nWrote {OUTPUT_CSV} ({len(rows)} rows)")


if __name__ == "__main__":
    run()
