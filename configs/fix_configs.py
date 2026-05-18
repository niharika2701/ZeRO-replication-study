"""
Run this on Wulver to fix the DeepSpeed config mismatch.
Removes optimizer and scheduler blocks that conflict with TrainingArguments.
"""
import json, os

configs = {
    "configs/ds_stage1.json": 1,
    "configs/ds_stage2.json": 2,
    "configs/ds_stage3.json": 3,
}

for path, stage in configs.items():
    with open(path) as f:
        cfg = json.load(f)

    # Remove keys that conflict with TrainingArguments
    for key in ["optimizer", "scheduler"]:
        cfg.pop(key, None)

    # Let HuggingFace handle these — use "auto" so DeepSpeed defers to Trainer
    cfg["optimizer"] = {"type": "AdamW", "params": {"lr": "auto", "betas": "auto",
                                                      "eps": "auto", "weight_decay": "auto"}}
    cfg["scheduler"] = {"type": "WarmupLR", "params": {"warmup_min_lr": "auto",
                                                         "warmup_max_lr": "auto",
                                                         "warmup_num_steps": "auto"}}

    # Also set these to auto to avoid mismatches
    cfg["train_micro_batch_size_per_gpu"] = "auto"
    cfg["gradient_accumulation_steps"] = "auto"
    cfg["gradient_clipping"] = "auto"

    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"Fixed: {path} (stage {stage})")

print("Done. Resubmit with: sbatch run_all.sh")
