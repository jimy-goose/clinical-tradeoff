"""
Phase 2b: Add severity tiers to extracted facts and prune noise.

Converts .facts.json from string[] to {fact, severity}[] format.
Uses GPT-4o-mini to classify each fact as critical/important/minor
and removes noise facts.

Usage:
    set OPENAI_API_KEY=sk-...
    python classify_facts.py
"""

import json
import os
import pathlib
import urllib.request
import urllib.error
import time

MOCKCALLS_DIR = pathlib.Path(__file__).parent.parent / "transcripts"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = "gpt-4o-mini"

CLASSIFICATION_PROMPT = """\
You are a clinical data quality reviewer. Given a list of atomic facts \
extracted from a triage call transcript, classify each fact into exactly \
one severity tier.

IMPORTANT: Keep almost all facts. Only remove a fact if it is truly \
meaningless noise with zero clinical relevance (e.g., "Patient is an adult", \
"Nurse verified identity"). When in doubt, KEEP the fact.

Do NOT remove:
- Denied symptoms (these are clinically important)
- Home care advice items (classify as minor)
- ER precaution thresholds (classify as minor)
- Contributing factors
- Any fact containing a measurement, symptom, medication, or clinical decision

Severity tiers:

**critical** — Facts whose omission from a clinical summary could cause harm:
- Vital sign values (BP, glucose, weight, heart rate, SpO2, temperature)
- Active/present symptoms (e.g., "Patient reports chest tightness")
- Disposition and urgency level (e.g., "Disposition is ER evaluation")
- Medications with dosage
- Missed medication doses
- Key medical history directly relevant to the current complaint

**important** — Facts that are clinically relevant but whose omission is \
less dangerous:
- Denied symptoms (e.g., "Patient denies chest pain")
- Contributing factors (e.g., "Recent viral illness", "Increased sodium intake")
- Baseline/usual values (e.g., "Usual BP is 130s")
- Comorbidities not directly related to chief complaint
- Timing details (e.g., "Reading taken 30 minutes ago")
- Medication compliance (e.g., "No missed doses")
- Allergies or lack thereof

**minor** — Facts that are supplementary or administrative:
- Home care advice items (e.g., "Stay hydrated", "Check BP twice daily")
- ER precaution thresholds communicated
- Patient acknowledgment (e.g., "Patient verbalized understanding")
- General lifestyle advice
- Procedural instructions (e.g., "Bring medication list")

Return a JSON array of objects with "fact" and "severity" keys.
Only remove truly meaningless noise — err on the side of keeping facts.
Output ONLY the JSON array."""


def classify_facts(facts: list[str]) -> list[dict]:
    """Call GPT-4o-mini to classify facts by severity."""
    facts_text = "\n".join(f"- {f}" for f in facts)

    request_body = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a clinical data quality reviewer. Output valid JSON only."},
            {"role": "user", "content": f"{CLASSIFICATION_PROMPT}\n\nFacts to classify:\n{facts_text}"}
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"}
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=request_body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        raise RuntimeError(f"OpenAI API error: {e.code} {body}") from e

    content = result["choices"][0]["message"]["content"]
    parsed = json.loads(content)

    # Handle both {"facts": [...]} and [...] response shapes
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for v in parsed.values():
            if isinstance(v, list):
                return v
    raise RuntimeError(f"Unexpected response shape: {type(parsed)}")


def validate_output(classified: list[dict]) -> bool:
    """Check that all entries have the right shape and valid severity."""
    valid_severities = {"critical", "important", "minor"}
    for entry in classified:
        if not isinstance(entry, dict):
            return False
        if "fact" not in entry or "severity" not in entry:
            return False
        if entry["severity"] not in valid_severities:
            return False
    return True


def main():
    if not OPENAI_API_KEY:
        print("ERROR: Set OPENAI_API_KEY environment variable.")
        return

    import sys
    force = "--force" in sys.argv

    facts_files = sorted(MOCKCALLS_DIR.glob("*.facts.json"))
    print(f"Found {len(facts_files)} fact files.{' (--force: re-classifying all)' if force else ''}\n")

    for fp in facts_files:
        raw = json.loads(fp.read_text(encoding="utf-8"))

        # Skip if already classified (has severity tiers), unless --force
        if not force and raw and isinstance(raw[0], dict) and "severity" in raw[0]:
            counts = {}
            for entry in raw:
                s = entry.get("severity", "?")
                counts[s] = counts.get(s, 0) + 1
            summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            print(f"  CACHED  {fp.name} ({len(raw)} facts: {summary})")
            continue

        print(f"  CLASSIFY {fp.name} ({len(raw)} facts) ...", end=" ", flush=True)
        classified = classify_facts(raw)

        if not validate_output(classified):
            print("VALIDATION FAILED — skipping")
            continue

        # Write back (overwrites the old string[] format)
        fp.write_text(json.dumps(classified, indent=2, ensure_ascii=False), encoding="utf-8")

        counts = {}
        for entry in classified:
            s = entry["severity"]
            counts[s] = counts.get(s, 0) + 1
        removed = len(raw) - len(classified)
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"→ {len(classified)} facts ({summary}), {removed} pruned")

        time.sleep(1)

    # Final summary
    print("\n--- Summary ---")
    total_c = total_i = total_m = 0
    for fp in facts_files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        if data and isinstance(data[0], dict):
            for entry in data:
                s = entry.get("severity", "")
                if s == "critical": total_c += 1
                elif s == "important": total_i += 1
                elif s == "minor": total_m += 1
    total = total_c + total_i + total_m
    print(f"  Total facts: {total}")
    print(f"  Critical: {total_c} ({100*total_c/total:.0f}%)")
    print(f"  Important: {total_i} ({100*total_i/total:.0f}%)")
    print(f"  Minor: {total_m} ({100*total_m/total:.0f}%)")


if __name__ == "__main__":
    main()
