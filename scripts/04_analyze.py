"""
Phase 7 — Analysis & Visualization
Reads phase_a_results.csv and produces:
  1. Hallucination–Omission trade-off scatter
  1b. Critical vs minor omission breakdown scatter
  2. Paired bar charts per model
  3. Per-call heatmap
  4. Statistical tests (Friedman + pairwise Wilcoxon)
  5. Qualitative claim-level examples

Output: figures/ directory + console stats
"""

import csv
import json
import pathlib
import sys
from collections import defaultdict
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Optional: scipy for stats
try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except ImportError:
    print("WARNING: scipy not installed — skipping statistical tests")
    print("  Install with: pip install scipy")
    HAS_SCIPY = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REPO_ROOT = pathlib.Path(__file__).parent.parent
CSV_PATH = REPO_ROOT / "phase_a_results.csv"
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

MODELS = ["gpt-4o-mini", "llama-70b", "llama-8b", "qwen-32b"]
MODEL_LABELS = {
    "gpt-4o-mini": "GPT-4o-mini",
    "llama-70b": "Llama 3.3 70B",
    "llama-8b": "Llama 3.1 8B",
    "qwen-32b": "Qwen3 32B",
}
MODES = ["standard", "cot", "cautious"]
MODE_MARKERS = {"standard": "o", "cot": "^", "cautious": "s"}
MODEL_COLORS = {
    "gpt-4o-mini": "#1f77b4",
    "llama-70b": "#ff7f0e",
    "llama-8b": "#2ca02c",
    "qwen-32b": "#d62728",
}

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_data():
    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))
    # Convert numeric fields
    for r in rows:
        for k in ["hallucination_rate", "omission_rate", "omission_rate_critical",
                   "omission_rate_important", "omission_rate_minor"]:
            r[k] = float(r[k])
        for k in ["total_claims", "unsupported_claims", "total_facts",
                   "omitted_facts", "omitted_critical", "omitted_important", "omitted_minor"]:
            r[k] = int(r[k])
        r["run"] = int(r["run"])
    return rows


def aggregate(rows):
    """Group by (model, mode, call_file) averaging across runs."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["model"], r["summary_mode"], r["call_file"])
        groups[key]["halluc"].append(r["hallucination_rate"])
        groups[key]["omit"].append(r["omission_rate"])
        groups[key]["omit_crit"].append(r["omission_rate_critical"])
        groups[key]["omit_imp"].append(r["omission_rate_important"])
        groups[key]["omit_min"].append(r["omission_rate_minor"])
        groups[key]["crit_omit_count"].append(r["omitted_critical"])

    # Average across runs per (model, mode, call)
    agg = {}
    for key, metrics in groups.items():
        agg[key] = {k: np.mean(v) for k, v in metrics.items()}
    return agg


def model_mode_means(agg):
    """From per-call aggregates, compute (model, mode) level arrays."""
    result = defaultdict(lambda: defaultdict(list))
    for (model, mode, call_file), metrics in agg.items():
        for k, v in metrics.items():
            result[(model, mode)][k].append(v)
    return result


# ---------------------------------------------------------------------------
# Figure 1: Trade-off scatter
# ---------------------------------------------------------------------------
def fig_tradeoff_scatter(mm):
    fig, ax = plt.subplots(figsize=(9, 7))

    # Collect positions for arrows
    positions = {}  # (model, mode) -> (x, y)
    for model in MODELS:
        for mode in MODES:
            key = (model, mode)
            if key not in mm:
                continue
            x = np.mean(mm[key]["halluc"])
            y = np.mean(mm[key]["omit"])
            positions[(model, mode)] = (x, y)

    # Draw arrows: standard -> cot -> cautious for each model
    for model in MODELS:
        for start_mode, end_mode in [("standard", "cot"), ("cot", "cautious")]:
            k1, k2 = (model, start_mode), (model, end_mode)
            if k1 in positions and k2 in positions:
                x1, y1 = positions[k1]
                x2, y2 = positions[k2]
                ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                            arrowprops=dict(arrowstyle="-|>", color=MODEL_COLORS[model],
                                            lw=1.5, alpha=0.6, shrinkA=8, shrinkB=8))

    # Plot points on top of arrows
    for model in MODELS:
        for mode in MODES:
            key = (model, mode)
            if key not in positions:
                continue
            x, y = positions[key]
            ax.scatter(x, y, c=MODEL_COLORS[model], marker=MODE_MARKERS[mode],
                       s=140, edgecolors="black", linewidths=0.5, zorder=5)

    # Legend: models (colors)
    for model in MODELS:
        ax.scatter([], [], c=MODEL_COLORS[model], marker="o", s=80,
                   label=MODEL_LABELS[model], edgecolors="black", linewidths=0.5)
    # Legend: modes (shapes)
    for mode in MODES:
        ax.scatter([], [], c="gray", marker=MODE_MARKERS[mode], s=80,
                   label=mode.capitalize(), edgecolors="black", linewidths=0.5)
    # Legend: arrow meaning
    ax.annotate("", xy=(0, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="gray", lw=1.5))
    ax.plot([], [], color="gray", lw=1.5, label="Standard -> CoT -> Cautious")

    ax.set_xlabel("Hallucination Rate", fontsize=12)
    ax.set_ylabel("Omission Rate", fontsize=12)
    ax.set_title("Hallucination-Omission Trade-off by Model & Mode", fontsize=13)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.set_xlim(0, max(0.5, ax.get_xlim()[1] * 1.05))
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1] * 1.05))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "1_tradeoff_scatter.png", dpi=150)
    print(f"  Saved figures/1_tradeoff_scatter.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1b: Critical vs Minor omission scatter (side by side)
# ---------------------------------------------------------------------------
def fig_tradeoff_severity(mm):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, omit_key, title in [
        (ax1, "omit_crit", "Critical Omission Rate"),
        (ax2, "omit_min", "Minor Omission Rate"),
    ]:
        for model in MODELS:
            for mode in MODES:
                key = (model, mode)
                if key not in mm:
                    continue
                x = np.mean(mm[key]["halluc"])
                y = np.mean(mm[key][omit_key])
                ax.scatter(x, y, c=MODEL_COLORS[model], marker=MODE_MARKERS[mode],
                           s=120, edgecolors="black", linewidths=0.5, zorder=5)

        ax.set_xlabel("Hallucination Rate", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.grid(True, alpha=0.3)

    # Shared legend
    handles = []
    for model in MODELS:
        h = ax1.scatter([], [], c=MODEL_COLORS[model], marker="o", s=80,
                        label=MODEL_LABELS[model], edgecolors="black", linewidths=0.5)
        handles.append(h)
    for mode in MODES:
        h = ax1.scatter([], [], c="gray", marker=MODE_MARKERS[mode], s=80,
                        label=mode.capitalize(), edgecolors="black", linewidths=0.5)
        handles.append(h)
    fig.legend(handles=handles, labels=[h.get_label() for h in handles],
               loc="lower center", ncol=7, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIG_DIR / "1b_tradeoff_severity.png", dpi=150)
    print(f"  Saved figures/1b_tradeoff_severity.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Paired bar charts per model
# ---------------------------------------------------------------------------
def fig_bar_charts(mm):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        x = np.arange(len(MODES))
        width = 0.35

        halluc_means, halluc_sems = [], []
        omit_means, omit_sems = [], []

        for mode in MODES:
            key = (model, mode)
            if key in mm:
                h = mm[key]["halluc"]
                o = mm[key]["omit"]
                halluc_means.append(np.mean(h))
                halluc_sems.append(np.std(h, ddof=1) / np.sqrt(len(h)) if len(h) > 1 else 0)
                omit_means.append(np.mean(o))
                omit_sems.append(np.std(o, ddof=1) / np.sqrt(len(o)) if len(o) > 1 else 0)
            else:
                halluc_means.append(0)
                halluc_sems.append(0)
                omit_means.append(0)
                omit_sems.append(0)

        bars1 = ax.bar(x - width/2, halluc_means, width, yerr=halluc_sems,
                       label="Hallucination", color="#e74c3c", alpha=0.8, capsize=4)
        bars2 = ax.bar(x + width/2, omit_means, width, yerr=omit_sems,
                       label="Omission", color="#3498db", alpha=0.8, capsize=4)

        ax.set_xlabel("Mode")
        ax.set_ylabel("Rate")
        ax.set_title(MODEL_LABELS[model], fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m.capitalize() for m in MODES])
        ax.set_ylim(0, 0.6)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Hallucination & Omission Rates by Mode", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "2_bar_charts.png", dpi=150)
    print(f"  Saved figures/2_bar_charts.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Per-call heatmap
# ---------------------------------------------------------------------------
def fig_heatmap(agg):
    # Get sorted call list
    calls = sorted(set(c for (_, _, c) in agg.keys()))
    conditions = [(m, mo) for m in MODELS for mo in MODES]

    for metric, title, cmap, fname in [
        ("halluc", "Hallucination Rate", "YlOrRd", "3a_heatmap_halluc.png"),
        ("omit", "Omission Rate", "YlOrBr", "3b_heatmap_omit.png"),
    ]:
        data = np.full((len(calls), len(conditions)), np.nan)
        for i, call in enumerate(calls):
            for j, (model, mode) in enumerate(conditions):
                key = (model, mode, call)
                if key in agg:
                    data[i, j] = agg[key][metric]

        fig, ax = plt.subplots(figsize=(14, max(8, len(calls) * 0.4)))
        im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=0.6)

        # Labels
        short_calls = [c.replace("Mock Triage Call - ", "").replace(".md", "") for c in calls]
        ax.set_yticks(range(len(calls)))
        ax.set_yticklabels(short_calls, fontsize=7)

        col_labels = [f"{MODEL_LABELS[m]}\n{mo[:3]}" for m, mo in conditions]
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels(col_labels, fontsize=7, rotation=45, ha="right")

        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.6, label="Rate")
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=150)
        print(f"  Saved figures/{fname}")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def run_stats(mm):
    if not HAS_SCIPY:
        return

    print("\n" + "="*70)
    print("STATISTICAL TESTS")
    print("="*70)

    # Primary: Friedman test per model (halluc and omit across 3 modes)
    print("\n--- Primary: Friedman test (mode effect within each model) ---")
    for model in MODELS:
        for metric, label in [("halluc", "Hallucination"), ("omit", "Omission")]:
            arrays = []
            for mode in MODES:
                key = (model, mode)
                if key in mm:
                    arrays.append(mm[key][metric])

            if len(arrays) == 3 and all(len(a) == len(arrays[0]) for a in arrays):
                try:
                    stat, p = sp_stats.friedmanchisquare(*arrays)
                    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                    print(f"  {MODEL_LABELS[model]:20s} {label:15s}  chi2={stat:.3f}  p={p:.4f} {sig}")

                    # Post-hoc pairwise Wilcoxon if significant
                    if p < 0.05:
                        pairs = list(combinations(range(3), 2))
                        bonf = len(pairs)
                        for i, j in pairs:
                            try:
                                w_stat, w_p = sp_stats.wilcoxon(arrays[i], arrays[j])
                                adj_p = min(w_p * bonf, 1.0)
                                sig2 = "***" if adj_p < 0.001 else "**" if adj_p < 0.01 else "*" if adj_p < 0.05 else ""
                                print(f"    {MODES[i]:>10s} vs {MODES[j]:<10s}  p={adj_p:.4f} (Bonf.) {sig2}")
                            except Exception:
                                print(f"    {MODES[i]:>10s} vs {MODES[j]:<10s}  (insufficient variance)")
                except Exception as e:
                    print(f"  {MODEL_LABELS[model]:20s} {label:15s}  Error: {e}")
            else:
                print(f"  {MODEL_LABELS[model]:20s} {label:15s}  (insufficient data)")

    # Secondary: Model comparisons within each mode
    print("\n--- Secondary: Pairwise model comparisons (Wilcoxon) ---")
    contrasts = [
        ("llama-8b", "llama-70b", "Size effect"),
        ("gpt-4o-mini", "llama-8b", "Family effect"),
        ("qwen-32b", "llama-70b", "Architecture effect"),
    ]
    for m1, m2, label in contrasts:
        print(f"\n  {label}: {MODEL_LABELS[m1]} vs {MODEL_LABELS[m2]}")
        for mode in MODES:
            for metric, mlabel in [("halluc", "Halluc"), ("omit", "Omit")]:
                k1, k2 = (m1, mode), (m2, mode)
                if k1 in mm and k2 in mm and len(mm[k1][metric]) == len(mm[k2][metric]):
                    try:
                        diff = np.array(mm[k1][metric]) - np.array(mm[k2][metric])
                        if np.all(diff == 0):
                            print(f"    {mode:>10s} {mlabel:>7s}  (no difference)")
                            continue
                        w_stat, w_p = sp_stats.wilcoxon(mm[k1][metric], mm[k2][metric])
                        d = np.mean(diff) / (np.std(diff, ddof=1) + 1e-9)
                        sig = "*" if w_p < 0.05 else ""
                        print(f"    {mode:>10s} {mlabel:>7s}  p={w_p:.4f} d={d:+.3f} {sig}")
                    except Exception:
                        print(f"    {mode:>10s} {mlabel:>7s}  (insufficient variance)")

    # Effect sizes table
    print("\n--- Effect Sizes (Cohen's d): standard -> cautious ---")
    print(f"  {'Model':20s} {'Halluc d':>10s} {'Omit d':>10s}")
    print(f"  {'-'*42}")
    for model in MODELS:
        k_std, k_cau = (model, "standard"), (model, "cautious")
        if k_std in mm and k_cau in mm:
            for metric, label in [("halluc", ""), ("omit", "")]:
                pass
            h_diff = np.array(mm[k_std]["halluc"]) - np.array(mm[k_cau]["halluc"])
            o_diff = np.array(mm[k_std]["omit"]) - np.array(mm[k_cau]["omit"])
            h_d = np.mean(h_diff) / (np.std(h_diff, ddof=1) + 1e-9)
            o_d = np.mean(o_diff) / (np.std(o_diff, ddof=1) + 1e-9)
            print(f"  {MODEL_LABELS[model]:20s} {h_d:>+10.3f} {o_d:>+10.3f}")


# ---------------------------------------------------------------------------
# Summary table (console)
# ---------------------------------------------------------------------------
def print_summary_table(mm):
    print("\n" + "="*70)
    print("SUMMARY TABLE — Mean (±SE) across calls, averaged over runs")
    print("="*70)
    header = f"{'Model':20s} {'Mode':10s} {'Halluc':>12s} {'Omit':>12s} {'CritOmit':>12s} {'MinOmit':>12s}"
    print(header)
    print("-" * len(header))
    for model in MODELS:
        for mode in MODES:
            key = (model, mode)
            if key not in mm:
                continue
            h = mm[key]["halluc"]
            o = mm[key]["omit"]
            oc = mm[key]["omit_crit"]
            om = mm[key]["omit_min"]
            n = len(h)
            se = lambda arr: np.std(arr, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else 0

            print(f"{MODEL_LABELS[model]:20s} {mode:10s} "
                  f"{np.mean(h):5.1%}±{se(h):.1%}  "
                  f"{np.mean(o):5.1%}±{se(o):.1%}  "
                  f"{np.mean(oc):5.1%}±{se(oc):.1%}  "
                  f"{np.mean(om):5.1%}±{se(om):.1%}")
        print()


# ---------------------------------------------------------------------------
# Qualitative examples
# ---------------------------------------------------------------------------
def qualitative_examples(agg):
    """Pick 2-3 interesting calls and show claim-level detail from JSON results."""
    print("\n" + "="*70)
    print("QUALITATIVE EXAMPLES")
    print("="*70)

    # Find calls with biggest mode difference (standard vs cautious) for gpt-4o-mini
    call_diffs = []
    for (model, mode, call), metrics in agg.items():
        if model == "gpt-4o-mini" and mode == "standard":
            cau_key = ("gpt-4o-mini", "cautious", call)
            if cau_key in agg:
                h_diff = metrics["halluc"] - agg[cau_key]["halluc"]
                o_diff = agg[cau_key]["omit"] - metrics["omit"]
                call_diffs.append((call, h_diff, o_diff))

    call_diffs.sort(key=lambda x: abs(x[1]) + abs(x[2]), reverse=True)

    for call, h_diff, o_diff in call_diffs[:2]:
        short = call.replace("Mock Triage Call - ", "").replace(".md", "")
        print(f"\n--- {short} ---")
        print(f"  Standard->Cautious: halluc change={h_diff:+.3f}, omit change={o_diff:+.3f}")

        for mode in ["standard", "cautious"]:
            safe_name = call.replace(" ", "_").replace(".md", "").replace("&", "and")
            fname = f"{safe_name}_{mode}_run1.json"
            fpath = RESULTS_DIR / fname
            if not fpath.exists():
                # Try with model prefix
                fname = f"{safe_name}_gpt-4o-mini_{mode}_run1.json"
                fpath = RESULTS_DIR / fname
            if not fpath.exists():
                print(f"  [{mode}] Result file not found: {fname}")
                continue

            data = json.loads(fpath.read_text(encoding="utf-8"))
            report = data.get("integrityReport", {})

            unsup = [c for c in report.get("claims", []) if not c.get("supported", True)]
            omitted = [f for f in report.get("factCoverage", []) if not f.get("covered", True)]

            print(f"\n  [{mode.upper()}] Halluc={report.get('hallucinationRate', 0):.1%}, "
                  f"Omit={report.get('omissionRate', 0):.1%}")

            if unsup:
                print(f"    Unsupported claims ({len(unsup)}):")
                for c in unsup[:3]:
                    print(f"      - \"{c['claim'][:80]}\" (sim={c['similarityScore']:.3f})")

            if omitted:
                print(f"    Omitted facts ({len(omitted)}):")
                for f in omitted[:3]:
                    print(f"      - [{f.get('severity','?')}] \"{f['groundTruthFact'][:80]}\"")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Phase 7 Analysis")
    print(f"Reading: {CSV_PATH}")

    rows = load_data()
    n_runs = max(r["run"] for r in rows)
    n_models = len(set(r["model"] for r in rows))
    n_calls = len(set(r["call_file"] for r in rows))
    print(f"Data: {len(rows)} rows — {n_calls} calls × {n_models} models × {n_runs} runs")

    agg = aggregate(rows)
    mm = model_mode_means(agg)

    print_summary_table(mm)

    print("\nGenerating figures...")
    fig_tradeoff_scatter(mm)
    fig_tradeoff_severity(mm)
    fig_bar_charts(mm)
    fig_heatmap(agg)

    run_stats(mm)
    qualitative_examples(agg)

    print("\nDone. Figures saved to figures/")


if __name__ == "__main__":
    main()
