#!/usr/bin/env python3
"""
training/llm/evaluate_llm.py — Evaluate a fine-tuned Vietnamese Legal LLM.

Loads a base model + LoRA adapter (or a merged model), runs greedy/sampling
inference on a validation JSONL file, then computes all legal-specific metrics
(format accuracy, context adherence, refusal accuracy, citation accuracy,
hallucination flags) and writes a JSON report.

Usage:
    python training/llm/evaluate_llm.py \\
        --model  checkpoints/legal-qwen14b \\
        --data   data/llm/val.jsonl \\
        --config configs/model.yaml \\
        --output outputs/eval_results.json

    # Limit to first 50 examples for a quick smoke-test:
    python training/llm/evaluate_llm.py \\
        --model checkpoints/legal-qwen14b --data data/llm/val.jsonl \\
        --max-samples 50
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from training.common.dataset_loader import read_jsonl
from training.common.metrics import aggregate_metrics
from training.common.utils import load_yaml_config, log_gpu_memory, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate fine-tuned Vietnamese Legal LLM")
    p.add_argument(
        "--model",
        required=True,
        help="Path to LoRA adapter checkpoint directory",
    )
    p.add_argument(
        "--base-model",
        default=None,
        help="Base model name/path (overrides config base_model.name)",
    )
    p.add_argument("--data", required=True, help="Path to validation JSONL file")
    p.add_argument(
        "--config",
        default="configs/model.yaml",
        help="Inference config YAML (default: configs/model.yaml)",
    )
    p.add_argument(
        "--output",
        default="outputs/eval_results.json",
        help="Output JSON report path (default: outputs/eval_results.json)",
    )
    p.add_argument(
        "--system-prompt",
        default="prompts/system_prompt.txt",
        help="System prompt text file to inject (default: prompts/system_prompt.txt)",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Evaluate only the first N examples (useful for quick tests)",
    )
    p.add_argument(
        "--no-adapter",
        action="store_true",
        help="Skip loading the LoRA adapter and evaluate the base model only",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_model_and_tokenizer(args: argparse.Namespace, cfg: dict):
    """
    Load base model + optional LoRA adapter, apply 4-bit quantisation,
    and return (model, tokenizer).
    """
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    base_model_name = (
        args.base_model
        or cfg.get("base_model", {}).get("name")
    )
    if not base_model_name:
        raise ValueError(
            "Provide --base-model or set base_model.name in the inference config"
        )

    q = cfg.get("quantization", {})
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    compute_dtype = dtype_map.get(q.get("bnb_4bit_compute_dtype", "bfloat16"), torch.bfloat16)
    torch_dtype = dtype_map.get(
        cfg.get("base_model", {}).get("torch_dtype", "bfloat16"), torch.bfloat16
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=q.get("load_in_4bit", True),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=q.get("bnb_4bit_use_double_quant", True),
    )

    logger.info("Loading base model: %s", base_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb,
        torch_dtype=torch_dtype,
        trust_remote_code=cfg.get("base_model", {}).get("trust_remote_code", True),
        device_map="auto",
    )

    adapter_path = args.model
    if not args.no_adapter and Path(adapter_path).exists():
        logger.info("Loading LoRA adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
    elif not args.no_adapter:
        logger.warning(
            "Adapter path %s not found — evaluating base model only", adapter_path
        )

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
        trust_remote_code=cfg.get("base_model", {}).get("trust_remote_code", True),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log_gpu_memory()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def run_inference(model, tokenizer, messages: list, gen_cfg: dict) -> str:
    """Apply chat template to the prompt messages and generate a response."""
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 1024)),
            temperature=float(gen_cfg.get("temperature", 0.1)),
            top_p=float(gen_cfg.get("top_p", 0.8)),
            do_sample=bool(gen_cfg.get("do_sample", True)),
            repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.1)),
            pad_token_id=tokenizer.pad_token_id,
        )
    # Strip the prompt tokens; decode only the generated part
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _extract_context_from_user_message(user_content: str) -> str:
    """Pull the context text out of a formatted user message."""
    if "CONTEXT:" in user_content and "QUESTION:" in user_content:
        return user_content.split("QUESTION:")[0].replace("CONTEXT:", "").strip()
    return ""


def build_prediction_record(record: dict, answer: str) -> dict:
    """Construct the dict used by the metrics module."""
    messages = record.get("messages", [])
    user_content = next(
        (m["content"] for m in messages if m["role"] == "user"), ""
    )
    gold = next(
        (m["content"] for m in messages if m["role"] == "assistant"), ""
    )
    return {
        "answer": answer,
        "context": _extract_context_from_user_message(user_content),
        "case_type": record.get("case_type", "unknown"),
        "expected": gold,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    setup_logging()

    cfg = load_yaml_config(args.config)
    gen_cfg = cfg.get("generation", {})

    sys_prompt = ""
    sp_path = Path(args.system_prompt)
    if sp_path.exists():
        sys_prompt = sp_path.read_text(encoding="utf-8").strip()
        logger.info("System prompt loaded from %s (%d chars)", args.system_prompt, len(sys_prompt))
    else:
        logger.warning("System prompt file not found: %s", args.system_prompt)

    logger.info("Reading evaluation data from %s", args.data)
    records = read_jsonl(args.data)
    if args.max_samples:
        records = records[: args.max_samples]
        logger.info("Truncated to %d examples (--max-samples)", args.max_samples)
    logger.info("Evaluating on %d examples", len(records))

    model, tokenizer = load_model_and_tokenizer(args, cfg)
    model.eval()

    predictions = []
    for i, record in enumerate(records):
        messages = list(record.get("messages", []))

        # Inject current system prompt (overrides training-time system message)
        if sys_prompt:
            messages = [m for m in messages if m["role"] != "system"]
            messages = [{"role": "system", "content": sys_prompt}] + messages

        # Feed only the system + user turns to the model (no gold assistant turn)
        prompt_messages = [m for m in messages if m["role"] != "assistant"]

        answer = run_inference(model, tokenizer, prompt_messages, gen_cfg)
        predictions.append(build_prediction_record(record, answer))

        if (i + 1) % 10 == 0 or (i + 1) == len(records):
            logger.info("Progress: %d / %d", i + 1, len(records))

    # ── Metrics ────────────────────────────────────────────────────────────
    metrics = aggregate_metrics(predictions)
    logger.info(
        "Results — format: %.3f | adherence: %.3f | refusal: %.3f | citation: %.3f | halluc: %.3f",
        metrics["format"]["format_accuracy"],
        metrics["context_adherence"]["context_adherence"],
        metrics["refusal"]["refusal_accuracy"],
        metrics["citation"]["citation_accuracy"],
        metrics["hallucination"]["hallucination_rate"],
    )

    # ── Write report ───────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Strip per_example lists from citation metric to keep the report concise
    compact_metrics = {k: v for k, v in metrics.items()}
    if "citation" in compact_metrics:
        compact_citation = {
            k: v for k, v in compact_metrics["citation"].items() if k != "per_example"
        }
        compact_metrics["citation"] = compact_citation

    report = {
        "metrics": compact_metrics,
        "predictions": [
            {k: v for k, v in p.items() if k != "expected"}
            for p in predictions
        ],
    }
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Report saved to %s", args.output)


if __name__ == "__main__":
    main()
