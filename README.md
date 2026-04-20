# The Clinical Safety-Utility Trade-off

Code and data for the LING 581 research project:
**"The Clinical Safety-Utility Trade-off: Does Cautious Prompting Reduce Hallucination at the Cost of Omission?"**
James Goaslind, Brigham Young University, Winter 2026.

## Overview

This repository tests whether instructing an LLM to be more cautious in clinical summarization reduces hallucination at the cost of increased omission. We evaluate three prompting strategies (standard, chain-of-thought, cautious) across four LLMs (GPT-4o-mini, Llama 3.3 70B, Llama 3.1 8B, Qwen3 32B) on 20 mock triage call transcripts, using an atomic-fact decomposition pipeline inspired by HALoGEN.

## Repository Layout

```
clinical-tradeoff/
├── transcripts/              20 mock triage call transcripts (.md)
│                             and ground-truth atomic facts (.facts.json)
├── scripts/
│   ├── 01_extract_facts.py   Stage 1: extract atomic facts from transcripts
│   ├── 02_classify_facts.py  Severity-tag each fact (critical/important/minor)
│   ├── 03_run_summaries.py   Stage 2: generate 720 summaries across 12 conditions
│   └── 04_analyze.py         Stages 3-5: claim decomposition, hallucination
│                             and omission detection, statistical tests, figures
├── results/                  All 720 pre-generated summary JSONs with integrity reports
├── figures/                  Figures referenced in the paper (.png)
└── phase_a_results.csv       Aggregated metrics (one row per model x mode x run)
```

## Reproducing the Paper

The analysis stage is fully self-contained. Everything in the paper's Results section can be regenerated from the committed `results/` and `phase_a_results.csv`:

```bash
pip install -r requirements.txt
python scripts/04_analyze.py
```

This prints the Friedman / Wilcoxon / Cohen's *d* statistics used in Tables 2--4 and writes the figures to `figures/`.

## Regenerating From Scratch

Re-running summary generation (`03_run_summaries.py`) requires the TriageBackend HTTP service from the companion HealthRelay application, which is not part of this repository. The 720 raw summary JSONs in `results/` are provided so the analysis is reproducible without it.

`01_extract_facts.py` and `02_classify_facts.py` call OpenAI directly and can be re-run independently:

```bash
export OPENAI_API_KEY=sk-...
python scripts/01_extract_facts.py
python scripts/02_classify_facts.py
```

## Environment Variables

| Variable | Used by | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | `01_extract_facts.py`, `02_classify_facts.py` | Atomic fact extraction and severity classification |
| `TRIAGE_BASE_URL` | `03_run_summaries.py` | HTTP endpoint for the summary backend (default `http://localhost:5000`) |

No API keys are committed to this repository. `.env` files are ignored.

## Citation

If you use this work, please cite the paper (forthcoming) and the HALoGEN framework it builds on:

> Ravichander, A., Ghela, S., Wadden, D., and Choi, Y. (2025). HALoGEN: Fantastic LLM Hallucinations and Where to Find Them. *Proceedings of ACL 2025*, 1402--1425.
