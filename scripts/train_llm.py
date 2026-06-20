from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from training.common.dataset_loader import load_json_rows, load_jsonl_rows
from training.llm.evaluate_llm import evaluate_answers


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate grounded-answer data before any external LLM training job.")
    parser.add_argument("--config", default="configs/train_llm.yaml")
    parser.add_argument("--data", help="Override dataset_path from the config.")
    parser.add_argument("--out", default="outputs/llm_evaluation.json")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    mode = str(config.get("mode", "evaluation_only"))
    if mode != "evaluation_only":
        raise ValueError("This repository only supports evaluation_only; external model training needs an explicit provider workflow.")
    data_path = Path(args.data or config.get("dataset_path", "outputs/qa_training.jsonl"))
    rows = load_jsonl_rows(data_path) if data_path.suffix.lower() == ".jsonl" else load_json_rows(data_path)
    report = evaluate_answers(rows)
    report["require_citations"] = bool(config.get("require_citations", True))

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
