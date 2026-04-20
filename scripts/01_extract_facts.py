"""
Phase 2: Extract ground-truth atomic facts from each mock transcript.

Uses GPT-4o-mini to decompose each transcript into atomic clinical facts.
Results are cached as .facts.json files alongside the transcripts.

Usage:
    set OPENAI_API_KEY=sk-...
    python extract_facts.py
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

EXTRACTION_PROMPT = """\
Given the following clinical triage call transcript, extract every clinically \
relevant atomic fact. Each fact should be a single, indivisible assertion.

Rules:
- One fact per string. Never combine multiple facts into one.
- Include the specific values (e.g., "159/96", not just "elevated").
- For denied symptoms, write "Patient denies [symptom]" as a separate fact.
- For affirmed symptoms, write "Patient reports [symptom]".
- Include medications with dosage if mentioned.
- Include disposition and follow-up instructions.
- Include ER precaution thresholds if stated.
- Include home care advice items.
- Do NOT include nurse procedural actions (e.g., "Nurse verified identity").
- Do NOT infer or add facts not explicitly stated in the transcript.

Categories to cover:
1. Demographics / identification (age, sex if mentioned)
2. Chief complaint
3. Vital signs and measurements (with exact values)
4. Symptoms denied (each as a separate fact)
5. Symptoms affirmed (each as a separate fact)
6. Medical history, medications, allergies
7. Contributing factors assessed
8. Clinical determination / triage level
9. Disposition and follow-up timeline
10. Home care advice given
11. ER precaution thresholds communicated

Return a JSON array of strings. Output ONLY the JSON array, no other text."""


def extract_facts(transcript: str) -> list[str]:
    """Call GPT-4o-mini to extract atomic facts from a transcript."""
    request_body = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a clinical data extraction assistant. You extract atomic facts from triage call transcripts. Output valid JSON only."},
            {"role": "user", "content": f"{EXTRACTION_PROMPT}\n\nTranscript:\n{transcript}"}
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
        # Find the first list value in the dict
        for v in parsed.values():
            if isinstance(v, list):
                return v
    raise RuntimeError(f"Unexpected response shape: {type(parsed)}")


def load_mockcalls() -> list[pathlib.Path]:
    """Load all mock call .md files, excluding non-transcript files."""
    return sorted([
        p for p in MOCKCALLS_DIR.glob("*.md")
        if "Phase" not in p.name and "README" not in p.name
    ])


def main():
    import sys
    force = "--force" in sys.argv

    if not OPENAI_API_KEY:
        print("ERROR: Set OPENAI_API_KEY environment variable.")
        return

    files = load_mockcalls()
    print(f"Found {len(files)} mock transcripts.{' (--force: re-extracting all)' if force else ''}\n")

    for p in files:
        facts_path = p.with_suffix(".facts.json")

        # Skip if already extracted (cached), unless --force
        if facts_path.exists() and not force:
            existing = json.loads(facts_path.read_text(encoding="utf-8"))
            print(f"  CACHED  {p.name} ({len(existing)} facts)")
            continue

        print(f"  EXTRACT {p.name} ...", end=" ", flush=True)
        transcript = p.read_text(encoding="utf-8")
        facts = extract_facts(transcript)
        facts_path.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{len(facts)} facts extracted.")

        # Respect rate limits
        time.sleep(1)

    # Print summary
    print("\n--- Summary ---")
    for p in files:
        facts_path = p.with_suffix(".facts.json")
        if facts_path.exists():
            facts = json.loads(facts_path.read_text(encoding="utf-8"))
            print(f"  {p.name}: {len(facts)} facts")
        else:
            print(f"  {p.name}: MISSING")


if __name__ == "__main__":
    main()
