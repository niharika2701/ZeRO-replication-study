# ZeRO Experiment — DS 677

Replicates the memory reduction claims from "ZeRO: Memory Optimizations Toward Training
Trillion Parameter Models" (Rajbhandari et al., 2020) at small scale using GPT-2 Medium
and WikiText-103 on Wulver's A100 GPUs.

---

## Project structure

```
zero_project/
├── configs/
│   ├── ds_baseline.json   # plain fp16 DDP, no ZeRO
│   ├── ds_stage1.json     # ZeRO Stage 1: optimizer state partitioning
│   ├── ds_stage2.json     # ZeRO Stage 2: + gradient partitioning
│   └── ds_stage3.json     # ZeRO Stage 3: + parameter partitioning
├── scripts/
│   ├── train.py           # main training script (same code, config switches behavior)
│   └── analyze.py         # reads results JSONs, prints table, saves chart
├── results/               # auto-created; holds *_metrics.json and charts
├── logs/                  # SLURM .out / .err files
├── run_all.sh             # SLURM batch script — runs all 4 experiments
└── README.md              # this file
```

---

## One-time setup on Wulver

SSH in, then:

```bash
# Load modules
module load GCC/13.1.0
module load CUDA/12.1.1
module load Python/3.10.8-GCCcore-12.2.0

# Create virtual env (only do this once)
python -m venv $HOME/venvs/zero_env
source $HOME/venvs/zero_env/bin/activate

# Install dependencies
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install deepspeed transformers datasets accelerate
pip install matplotlib  # for the analysis charts

# Verify DeepSpeed sees CUDA
ds_report
```

Clone or SCP this project to Wulver:

```bash
# From your Mac:
scp -r zero_project/ nj349@wulver.njit.edu:~/zero_project/
```

---

## Running

### Option A — Full SLURM job (recommended)

```bash
cd ~/zero_project
chmod +x run_all.sh
sbatch run_all.sh
```

Monitor:
```bash
squeue -u nj349
tail -f logs/<JOBID>_zero.out
```

### Option B — Interactive (for testing, single GPU)

```bash
srun --partition=gpu --gres=gpu:a100:1 --time=01:00:00 --pty bash
source $HOME/venvs/zero_env/bin/activate
cd ~/zero_project

# Baseline
torchrun --nproc_per_node=1 scripts/train.py --config baseline

# Stage 1
torchrun --nproc_per_node=1 scripts/train.py --config stage1
```

### After runs complete — analyze

```bash
python scripts/analyze.py
```

Outputs:
- `results/summary_table.csv`  — copy into your report
- `results/zero_comparison.png` — memory + throughput bar charts

---

## What to expect (2 x A100, GPT-2 Medium, 345M params)

| Config   | Est. peak memory | vs. baseline |
|----------|-----------------|--------------|
| Baseline | ~18–22 GB       | 1x           |
| Stage 1  | ~13–16 GB       | ~1.4x less   |
| Stage 2  | ~8–12 GB        | ~2x less     |
| Stage 3  | ~5–8 GB         | ~3–4x less   |

Exact numbers depend on batch size, sequence length, and framework overhead on top
of model-state memory. The trend will match the paper's direction even if absolute
numbers differ because the paper uses much larger models on many more GPUs.

---

## Connecting to the paper

| Paper claim                  | Where you see it                              |
|------------------------------|-----------------------------------------------|
| 4x reduction at Stage 1      | baseline_mem / stage1_mem in summary table    |
| 8x reduction at Stage 2      | baseline_mem / stage2_mem                     |
| Nd x reduction at Stage 3    | Nd = num_gpus; check stage3 vs. baseline      |
| No communication overhead S1+S2 | throughput barely changes S0→S2            |
| 1.5x comm overhead at S3     | possible slight throughput drop at Stage 3    |
| Convergence unaffected       | final_train_loss should be similar across all |

---

## Report checklist

- [ ] Section 1: architecture — explain ZeRO-DP 3 stages + ZeRO-R (activation partitioning,
      constant buffers, memory defrag)
- [ ] Section 2: innovations — compare to MP (cross-node comm issue), PP (convergence issue),
      CPU offload (PCI-E bottleneck). ZeRO's key insight: partition not replicate.
- [ ] Section 3: demo — show the notebook/script, explain input (WikiText-103 tokens),
      output (perplexity / loss), all steps to reproduce
- [ ] Section 4: results — paste summary_table.csv, include zero_comparison.png,
      compare to paper's theoretical predictions
- [ ] Section 5: future work — ZeRO-Infinity (NVMe), ZeRO++ (quantized comms),
      application to multimodal models (LLaVA, Flamingo scale), federated learning

---

## Troubleshooting

**OOM at baseline:** Reduce BATCH_SIZE in train.py (try 2 or 1), or reduce BLOCK_SIZE to 256.

**deepspeed not found:** Make sure you activated the venv before running sbatch.

**Stage 3 hangs:** Known issue on some NCCL versions. Add `NCCL_DEBUG=INFO` to run_all.sh
to diagnose. Also try setting `stage3_param_persistence_threshold` higher (1e7).

**Module load errors:** Run `module avail Python` and `module avail CUDA` on Wulver
to check exact available module names — they sometimes update.
