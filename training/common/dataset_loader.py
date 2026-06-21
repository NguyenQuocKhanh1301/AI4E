"""
training/common/dataset_loader.py — JSONL dataset loader for legal LLM fine-tuning.

Expected JSONL schema (one JSON object per line):

    {
      "messages": [
        {"role": "system",    "content": "..."},
        {"role": "user",      "content": "CONTEXT:\\n...\\n\\nQUESTION:\\n..."},
        {"role": "assistant", "content": "[Cảnh báo]\\n...\\n\\n[Căn cứ]\\n...\\n\\n[Phân tích]\\n...\\n\\n[Kết luận]\\n..."}
      ],
      "case_type": "enough_context|insufficient_context|noisy_context"
    }

The "case_type" field is optional metadata used during evaluation; it is
preserved in the HF Dataset but is not part of the model's input/output.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from __future__ import annotations


from datasets import Dataset

logger = logging.getLogger(__name__)


def load_jsonl_dataset(
    path: str,
    tokenizer: Any,
    max_seq_length: int = 8192,
) -> Dataset:
    """
    Read a JSONL file, validate each record, apply the tokenizer's chat
    template, filter overlength sequences, and return a HF Dataset.

    Each example in the returned dataset has:
        text      — full formatted conversation string
        case_type — original case_type label (or "unknown")
    """
    records = read_jsonl(path)
    valid = [r for r in records if _validate_record(r)]
    dropped = len(records) - len(valid)
    if dropped:
        logger.warning("Dropped %d invalid / malformed records from %s", dropped, path)

    examples: List[Dict[str, str]] = []
    skipped_long = 0
    for record in valid:
        text = apply_chat_template(record["messages"], tokenizer)
        token_ids = tokenizer(text, truncation=False)["input_ids"]
        if len(token_ids) > max_seq_length:
            skipped_long += 1
            logger.debug(
                "Skipping example with %d tokens (max %d)", len(token_ids), max_seq_length
            )
            continue
        examples.append(
            {
                "text": text,
                "case_type": record.get("case_type", "unknown"),
            }
        )

    if skipped_long:
        logger.warning("Skipped %d overlength examples from %s", skipped_long, path)
    logger.info("Loaded %d examples from %s", len(examples), path)
    return Dataset.from_list(examples)


def apply_chat_template(messages: List[Dict[str, str]], tokenizer: Any) -> str:
    """
    Apply the tokenizer's built-in chat template when available.
    Falls back to a simple role-bracketed format for tokenizers without one.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    # Fallback: plain text with role markers
    parts = []
    for msg in messages:
        role = msg["role"].upper()
        parts.append(f"<|{role}|>\n{msg['content']}")
    parts.append(f"<|END|>")
    return "\n".join(parts)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSONL file and return a list of parsed dicts."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    records: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON at %s line %d: %s", path, lineno, exc)
    return records


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _validate_record(record: Dict[str, Any]) -> bool:
    """Return True only if the record has a well-formed messages list."""
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    roles = {m.get("role") for m in messages}
    if not {"user", "assistant"}.issubset(roles):
        return False
    for msg in messages:
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            return False
    return True



def load_json_rows(path: str | Path) -> list[dict[str, Any]]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"Expected a JSON array of objects in {path}")
    return value


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            rows.append(value)
    return rows
