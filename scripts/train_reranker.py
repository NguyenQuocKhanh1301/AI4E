from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from training.common.dataset_loader import load_json_rows, load_jsonl_rows
from training.common.utils import set_seed
from training.reranker.prepare_pairs import prepare_pairs
from training.reranker.train_cross_encoder import train_cross_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a cross-encoder reranker from labelled JSON/JSONL data.")
    parser.add_argument("--config", default="configs/train_reranker.yaml")
    parser.add_argument("--data", required=True, help="Prepared pairs or rows containing question + contexts.")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    rows = load_jsonl_rows(args.data) if Path(args.data).suffix.lower() == ".jsonl" else load_json_rows(args.data)
    pairs = rows if rows and {"query", "document", "label"}.issubset(rows[0]) else prepare_pairs(rows)
    if not pairs:
        raise ValueError("No labelled reranker pairs were found.")

    set_seed(int(config.get("seed", 42)))
    train_cross_encoder(
        pairs,
        model_name=str(config.get("model_name", "BAAI/bge-reranker-v2-m3")),
        output_dir=str(config.get("output_dir", "outputs/models/reranker")),
        epochs=int(config.get("epochs", 1)),
        batch_size=int(config.get("batch_size", 16)),
    )


if __name__ == "__main__":
    main()
