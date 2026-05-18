"""
ZeRO experiment: fine-tune GPT-2 Medium on WikiText-103
Runs identically for baseline (DDP) and ZeRO stages 1/2/3.
Only the --deepspeed config JSON changes between runs.

Usage:
    # Baseline (no ZeRO)
    torchrun --nproc_per_node=NUM_GPUS train.py --config baseline

    # ZeRO Stage 1
    torchrun --nproc_per_node=NUM_GPUS train.py --config stage1

    # ZeRO Stage 2
    torchrun --nproc_per_node=NUM_GPUS train.py --config stage2

    # ZeRO Stage 3
    torchrun --nproc_per_node=NUM_GPUS train.py --config stage3
"""

import os
import time
import json
import argparse
import logging
import torch
from dataclasses import dataclass, field
from typing import Optional

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME      = "gpt2-medium"       # 345M params — same architecture as paper
DATASET_NAME    = "wikitext"
DATASET_CONFIG  = "wikitext-103-raw-v1"
BLOCK_SIZE      = 256                 # reduced for 10GB MIG slice; paper uses 1024
NUM_TRAIN_STEPS = 300                 # short run for benchmarking; increase for real training
BATCH_SIZE      = 2                   # conservative for 10GB; ZeRO stages will free headroom

DS_CONFIG_MAP = {
    "baseline": None,                              # plain DDP, no DeepSpeed
    "stage1":   "configs/ds_stage1.json",
    "stage2":   "configs/ds_stage2.json",
    "stage3":   "configs/ds_stage3.json",
}

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_gpu_memory_gb() -> float:
    """Peak allocated GPU memory in GB for the current process."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 3)


def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


class ThroughputCallback:
    """
    Plugs into HuggingFace Trainer via a custom subclass.
    Records samples/sec over the last N steps.
    """
    def __init__(self, log_every: int = 50):
        self.log_every = log_every
        self.step_times = []
        self.t0 = None
        self.samples_per_step = None

    def on_step_begin(self):
        self.t0 = time.perf_counter()

    def on_step_end(self, step: int, batch_size: int):
        if self.t0 is None:
            return
        elapsed = time.perf_counter() - self.t0
        self.step_times.append(elapsed)
        self.samples_per_step = batch_size
        if step % self.log_every == 0 and len(self.step_times) > 10:
            avg = sum(self.step_times[-50:]) / len(self.step_times[-50:])
            sps = batch_size / avg
            logger.info(f"Step {step} | throughput: {sps:.1f} samples/sec")

    def average_throughput(self) -> float:
        if not self.step_times or self.samples_per_step is None:
            return 0.0
        # ignore first 10 warm-up steps
        times = self.step_times[10:]
        if not times:
            return 0.0
        return self.samples_per_step / (sum(times) / len(times))


class MeasuredTrainer(Trainer):
    """Trainer subclass that hooks throughput measurement."""

    def __init__(self, *args, throughput_cb: ThroughputCallback, **kwargs):
        super().__init__(*args, **kwargs)
        self.throughput_cb = throughput_cb

    def training_step(self, model, inputs):
        self.throughput_cb.on_step_begin()
        loss = super().training_step(model, inputs)
        batch_size = inputs["input_ids"].shape[0]
        self.throughput_cb.on_step_end(self.state.global_step, batch_size)
        return loss


# ── Dataset ───────────────────────────────────────────────────────────────────

def build_dataset(tokenizer):
    logger.info("Loading WikiText-103 ...")
    raw = load_dataset(DATASET_NAME, DATASET_CONFIG, trust_remote_code=True)

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=False)

    def group_texts(examples):
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total = len(concatenated["input_ids"])
        total = (total // BLOCK_SIZE) * BLOCK_SIZE
        result = {
            k: [v[i : i + BLOCK_SIZE] for i in range(0, total, BLOCK_SIZE)]
            for k, v in concatenated.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized = raw.map(tokenize, batched=True, remove_columns=["text"],
                        desc="Tokenizing")
    grouped  = tokenized.map(group_texts, batched=True, desc="Grouping")
    return grouped["train"], grouped["validation"]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=DS_CONFIG_MAP.keys(), default="baseline")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    ds_config_path = DS_CONFIG_MAP[args.config]
    label          = args.config
    output_dir     = args.output_dir or f"{RESULTS_DIR}/{label}"

    is_main = (not torch.distributed.is_initialized()) or (torch.distributed.get_rank() == 0)

    if is_main:
        logger.info(f"=== ZeRO experiment: {label} ===")
        logger.info(f"Model: {MODEL_NAME}")
        logger.info(f"DeepSpeed config: {ds_config_path or 'None (baseline DDP)'}")

    # Load tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # For Stage 3 the model must be initialized inside the DeepSpeed context.
    # HuggingFace Trainer handles this automatically when deepspeed= is set.
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    train_dataset, eval_dataset = build_dataset(tokenizer)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    reset_peak_memory()
    throughput_cb = ThroughputCallback(log_every=50)

    training_args = TrainingArguments(
        output_dir            = output_dir,
        max_steps             = NUM_TRAIN_STEPS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        gradient_accumulation_steps = 1,
        evaluation_strategy   = "steps",
        eval_steps            = 200,
        logging_steps         = 50,
        save_steps            = NUM_TRAIN_STEPS,   # save once at end
        fp16                  = True,              # mixed precision, same as paper
        learning_rate         = 5e-5,
        warmup_steps          = 50,
        report_to             = "none",
        deepspeed             = ds_config_path,    # None = plain DDP
        dataloader_num_workers= 4,
    )

    trainer = MeasuredTrainer(
        model           = model,
        args            = training_args,
        train_dataset   = train_dataset,
        eval_dataset    = eval_dataset,
        data_collator   = data_collator,
        throughput_cb   = throughput_cb,
    )

    train_result = trainer.train()

    peak_mem_gb  = get_gpu_memory_gb()
    avg_sps      = throughput_cb.average_throughput()
    train_loss   = train_result.training_loss

    if is_main:
        metrics = {
            "config"            : label,
            "model"             : MODEL_NAME,
            "peak_gpu_memory_gb": round(peak_mem_gb, 2),
            "avg_samples_per_sec": round(avg_sps, 2),
            "final_train_loss"  : round(train_loss, 4),
            "num_gpus"          : torch.cuda.device_count(),
            "batch_size_per_gpu": BATCH_SIZE,
            "block_size"        : BLOCK_SIZE,
            "num_steps"         : NUM_TRAIN_STEPS,
        }

        out_path = f"{RESULTS_DIR}/{label}_metrics.json"
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logger.info("=" * 50)
        logger.info(f"Config            : {label}")
        logger.info(f"Peak GPU memory   : {peak_mem_gb:.2f} GB")
        logger.info(f"Throughput        : {avg_sps:.1f} samples/sec")
        logger.info(f"Final train loss  : {train_loss:.4f}")
        logger.info(f"Results saved to  : {out_path}")
        logger.info("=" * 50)


if __name__ == "__main__":
    main()