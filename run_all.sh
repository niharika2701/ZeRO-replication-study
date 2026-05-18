#!/bin/bash -l
#SBATCH --job-name=zero_experiment
#SBATCH --account=2026-spring-ds-642-bader-nj349
#SBATCH --partition=course_gpu
#SBATCH --qos=course
#SBATCH --time=02:00:00
#SBATCH --output=%x.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100_10g:1

# ── Environment setup ─────────────────────────────────────────────────────────
module purge
module load easybuild GCCcore/13.3.0
module load Python/3.12.3

source $HOME/venvs/zero_env/bin/activate

# Single MIG slice — torchrun with 1 GPU
export MASTER_ADDR=localhost
export MASTER_PORT=29500
export NUM_GPUS=1

# ── Logging helpers ───────────────────────────────────────────────────────────
mkdir -p logs results

log() { echo "[$(date '+%H:%M:%S')] $*"; }

run_experiment() {
    local config=$1
    log "===== Starting: $config ====="

    torchrun \
        --nproc_per_node=$NUM_GPUS \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        scripts/train.py \
        --config $config

    log "===== Done: $config ====="
    echo ""
}

# ── Run all four experiments ──────────────────────────────────────────────────
log "Node: $(hostname)"
log "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
log "Python: $(python --version)"
log "DeepSpeed: $(python -c 'import deepspeed; print(deepspeed.__version__)')"
echo ""

run_experiment baseline
run_experiment stage1
run_experiment stage2
run_experiment stage3

# ── Summarize results ─────────────────────────────────────────────────────────
log "All experiments complete. Collecting results ..."

python - <<'EOF'
import json, os, glob

results = []
for f in sorted(glob.glob("results/*_metrics.json")):
    with open(f) as fh:
        results.append(json.load(fh))

print("\n" + "="*65)
print(f"{'Config':<12} {'Peak mem (GB)':>14} {'Samples/sec':>12} {'Train loss':>11}")
print("-"*65)
for r in results:
    print(f"{r['config']:<12} {r['peak_gpu_memory_gb']:>14.2f} "
          f"{r['avg_samples_per_sec']:>12.1f} {r['final_train_loss']:>11.4f}")
print("="*65)
EOF