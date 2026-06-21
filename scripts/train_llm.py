#!/usr/bin/env python3
"""
scripts/train_llm.py — QLoRA SFT training for the Vietnamese Legal LLM.

Reads configs/train_llm.yaml and fine-tunes a causal LM (Qwen2.5-14B-Instruct
or any compatible model) using Hugging Face PEFT + TRL SFTTrainer.

Usage:
    python scripts/train_llm.py --config configs/train_llm.yaml
    python scripts/train_llm.py --config configs/train_llm.yaml --dry-run

Requirements:
    pip install transformers>=4.40 peft>=0.10 trl>=0.8 datasets accelerate bitsandbytes
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch

# Add repo root to sys.path so training.common is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.common.dataset_loader import load_jsonl_dataset
from training.common.utils import load_yaml_config, log_gpu_memory, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QLoRA SFT for Vietnamese Legal LLM")
    p.add_argument(
        "--config",
        default="configs/train_llm.yaml",
        help="Path to training YAML config (default: configs/train_llm.yaml)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and dataset without loading the model or training",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _torch_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(name, torch.bfloat16)


def build_bnb_config(cfg: dict):
    from transformers import BitsAndBytesConfig

    q = cfg.get("quantization", {})
    return BitsAndBytesConfig(
        load_in_4bit=q.get("load_in_4bit", True),
        bnb_4bit_compute_dtype=_torch_dtype(q.get("bnb_4bit_compute_dtype", "bfloat16")),
        bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=q.get("bnb_4bit_use_double_quant", True),
    )


def build_lora_config(cfg: dict):
    from peft import LoraConfig, TaskType

    lora = cfg.get("lora", {})
    return LoraConfig(
        r=lora.get("r", 16),
        lora_alpha=lora.get("alpha", 32),
        lora_dropout=lora.get("dropout", 0.05),
        bias=lora.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )


def build_training_args(cfg: dict):
    from transformers import TrainingArguments

    t = cfg.get("training", {})
    ev = cfg.get("evaluation", {})
    lg = cfg.get("logging", {})

    return TrainingArguments(
        output_dir=t.get("output_dir", "checkpoints/legal-llm"),
        num_train_epochs=int(t.get("num_train_epochs", 3)),
        per_device_train_batch_size=int(t.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(t.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(t.get("gradient_accumulation_steps", 16)),
        gradient_checkpointing=bool(t.get("gradient_checkpointing", True)),
        learning_rate=float(t.get("learning_rate", 2e-5)),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(t.get("warmup_ratio", 0.05)),
        weight_decay=float(t.get("weight_decay", 0.01)),
        max_grad_norm=float(t.get("max_grad_norm", 1.0)),
        optim=t.get("optim", "paged_adamw_8bit"),
        fp16=bool(t.get("fp16", False)),
        bf16=bool(t.get("bf16", True)),
        dataloader_num_workers=int(t.get("dataloader_num_workers", 0)),
        remove_unused_columns=bool(t.get("remove_unused_columns", False)),
        group_by_length=bool(t.get("group_by_length", True)),
        eval_strategy=ev.get("eval_strategy", "epoch"),
        save_strategy=ev.get("save_strategy", "epoch"),
        load_best_model_at_end=bool(ev.get("load_best_model_at_end", True)),
        metric_for_best_model=ev.get("metric_for_best_model", "eval_loss"),
        greater_is_better=bool(ev.get("greater_is_better", False)),
        save_total_limit=int(ev.get("save_total_limit", 2)),
        logging_steps=int(lg.get("logging_steps", 10)),
        report_to=lg.get("report_to", "none"),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    setup_logging()
    cfg = load_yaml_config(args.config)
    logger.info("Config loaded from %s", args.config)

    model_cfg = cfg.get("model", {})
    model_name: str = model_cfg.get("name", "Qwen/Qwen2.5-14B-Instruct")
    tok_cfg = cfg.get("tokenizer", {})
    data_cfg = cfg.get("data", {})
    max_seq_len: int = int(tok_cfg.get("max_seq_length", 8192))
    train_path: str = data_cfg.get("train_file", "data/llm/train.jsonl")
    val_path: str = data_cfg.get("val_file", "data/llm/val.jsonl")

    # ── Tokenizer ──────────────────────────────────────────────────────────
    logger.info("Loading tokenizer: %s", model_name)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        padding_side=tok_cfg.get("padding_side", "right"),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Datasets ───────────────────────────────────────────────────────────
    logger.info("Loading training data: %s", train_path)
    train_dataset = load_jsonl_dataset(train_path, tokenizer, max_seq_len)
    logger.info("Loading validation data: %s", val_path)
    val_dataset = load_jsonl_dataset(val_path, tokenizer, max_seq_len)
    logger.info("Train: %d examples | Val: %d examples", len(train_dataset), len(val_dataset))

    if args.dry_run:
        logger.info("Dry-run complete — config and datasets are valid.")
        if len(train_dataset) > 0:
            logger.info("First example (first 300 chars): %s", train_dataset[0]["text"][:300])
        return

    # ── Model (4-bit QLoRA) ────────────────────────────────────────────────
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM

    bnb_config = build_bnb_config(cfg)
    torch_dtype = _torch_dtype(model_cfg.get("torch_dtype", "bfloat16"))

    logger.info("Loading base model %s (4-bit quantised) …", model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch_dtype,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        device_map="auto",
    )
    log_gpu_memory()

    use_gc = cfg.get("training", {}).get("gradient_checkpointing", True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=use_gc)
    model = get_peft_model(model, build_lora_config(cfg))
    model.print_trainable_parameters()

    # ── Training ───────────────────────────────────────────────────────────
    from trl import SFTTrainer

    training_args = build_training_args(cfg)
    os.makedirs(training_args.output_dir, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        max_seq_length=max_seq_len,
        dataset_text_field="text",
        packing=data_cfg.get("packing", False),
    )

    logger.info("Starting SFT training …")
    trainer.train()
    logger.info("Training complete.")

    # ── Save adapter ───────────────────────────────────────────────────────
    out_dir = training_args.output_dir
    logger.info("Saving LoRA adapter to %s …", out_dir)
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    logger.info("Done. Adapter saved to %s", out_dir)


if __name__ == "__main__":
    main()
