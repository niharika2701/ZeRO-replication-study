"""
ZeRO experiment analysis
Run after run_all.sh completes.
Produces: results/summary_table.csv  +  results/memory_chart.png
"""

import json
import glob
import os
import csv

# ── 1. Load all results ───────────────────────────────────────────────────────

results = []
for f in sorted(glob.glob("results/*_metrics.json")):
    with open(f) as fh:
        results.append(json.load(fh))

if not results:
    print("No results found. Run run_all.sh first.")
    exit(1)

# ── 2. Print console table ─────────────────────────────────────────────────────

ORDER = ["baseline", "stage1", "stage2", "stage3"]
results_ordered = sorted(results, key=lambda r: ORDER.index(r["config"]))

baseline = next((r for r in results_ordered if r["config"] == "baseline"), None)

print("\n" + "="*80)
print(f"{'Config':<12} {'Peak mem':>10} {'vs baseline':>12} {'Samples/s':>11} {'Loss':>8}")
print("-"*80)
for r in results_ordered:
    mem     = r["peak_gpu_memory_gb"]
    sps     = r["avg_samples_per_sec"]
    loss    = r["final_train_loss"]
    if baseline and baseline["peak_gpu_memory_gb"] > 0:
        reduction = baseline["peak_gpu_memory_gb"] / mem
        red_str   = f"{reduction:.1f}x less"
    else:
        red_str = "—"
    print(f"{r['config']:<12} {mem:>8.2f}GB {red_str:>12} {sps:>10.1f} {loss:>8.4f}")
print("="*80)

# ── 3. Save CSV ────────────────────────────────────────────────────────────────

csv_path = "results/summary_table.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "config","peak_gpu_memory_gb","avg_samples_per_sec","final_train_loss",
        "num_gpus","batch_size_per_gpu","block_size","num_steps"
    ])
    writer.writeheader()
    writer.writerows(results_ordered)

print(f"\nCSV saved: {csv_path}")

# ── 4. Theoretical predictions from paper ─────────────────────────────────────
# For GPT-2 Medium (345M params), Adam, fp16, Nd GPUs:
# Baseline: 16 * Psi bytes total = 16 * 345e6 / 1e9 = 5.52 GB (model states only)
# Stage 1:  (4 + K/Nd) * Psi   -- K=12, Nd=num_gpus
# Stage 2:  (2 + 14/Nd) * Psi
# Stage 3:  16/Nd * Psi

Psi    = 345e6  # GPT-2 Medium params
K      = 12     # Adam optimizer memory multiplier
num_gpus = results_ordered[0].get("num_gpus", 2) if results_ordered else 2

theory = {
    "baseline": (2 + 2 + K) * Psi / 1e9,
    "stage1":   (2*Psi + 2*Psi + K*Psi/num_gpus) / 1e9,
    "stage2":   (2*Psi + (2 + K)*Psi/num_gpus) / 1e9,
    "stage3":   (2 + 2 + K) * Psi / num_gpus / 1e9,
}

print("\nTheoretical model-state memory (paper formulas):")
print(f"  {'Config':<10} {'Theory (GB)':>12} {'Measured (GB)':>14}")
print("  " + "-"*38)
for r in results_ordered:
    cfg     = r["config"]
    pred    = theory.get(cfg, 0)
    meas    = r["peak_gpu_memory_gb"]
    print(f"  {cfg:<10} {pred:>11.2f}  {meas:>13.2f}")
print()
print("Note: measured includes activations + framework overhead;")
print("      theory is model-state memory only. Gap is expected.")

# ── 5. Plot (requires matplotlib) ─────────────────────────────────────────────

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    configs  = [r["config"] for r in results_ordered]
    mem      = [r["peak_gpu_memory_gb"] for r in results_ordered]
    theory_v = [theory.get(c, 0) for c in configs]
    sps      = [r["avg_samples_per_sec"] for r in results_ordered]

    x     = np.arange(len(configs))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("ZeRO experiment — GPT-2 Medium on WikiText-103", fontsize=13)

    # Memory chart
    bars1 = ax1.bar(x - width/2, mem, width, label="Measured", color="#534AB7", alpha=0.85)
    bars2 = ax1.bar(x + width/2, theory_v, width, label="Theory (model states)", color="#1D9E75", alpha=0.6)
    ax1.set_xlabel("ZeRO Config")
    ax1.set_ylabel("Peak GPU Memory (GB)")
    ax1.set_title("Memory per GPU")
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs)
    ax1.legend()
    ax1.bar_label(bars1, fmt="%.1f", padding=3, fontsize=9)

    # Annotate paper's claimed reduction ratios
    if len(mem) >= 4 and mem[0] > 0:
        for i, (cfg, m) in enumerate(zip(configs[1:], mem[1:]), 1):
            ratio = mem[0] / m if m > 0 else 0
            ax1.text(i, m + 0.3, f"{ratio:.1f}x", ha="center", fontsize=9, color="#534AB7")

    # Throughput chart
    ax2.bar(configs, sps, color="#D85A30", alpha=0.85)
    ax2.set_xlabel("ZeRO Config")
    ax2.set_ylabel("Samples / second")
    ax2.set_title("Training throughput")
    for i, v in enumerate(sps):
        ax2.text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=9)

    plt.tight_layout()
    out = "results/zero_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Chart saved: {out}")

except ImportError:
    print("matplotlib not available — skipping chart. Install with: pip install matplotlib")
