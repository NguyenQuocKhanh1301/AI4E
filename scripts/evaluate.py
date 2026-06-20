from __future__ import annotations

import argparse
import json
from pathlib import Path

from r2ai_retriever.hybrid import HybridRetriever
from training.common.dataset_loader import load_json_rows
from training.common.metrics import recall_at_k, reciprocal_rank


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval against a small gold benchmark.")
    parser.add_argument("--benchmark", default="data/benchmarks/retrieval_smoke.json")
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out", default="outputs/retrieval_benchmark.json")
    args = parser.parse_args()

    retriever = HybridRetriever.from_bm25_dir(args.index_dir)
    rows = []
    for item in load_json_rows(args.benchmark):
        results = retriever.search(item["question"], top_k=args.top_k, candidate_k=max(50, args.top_k * 8))
        ranked = [str((row.get("metadata") or {}).get("doc_number") or "") for row in results]
        relevant = set(item["relevant_doc_numbers"])
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "ranked_doc_numbers": ranked,
                "recall_at_k": recall_at_k(ranked, relevant, args.top_k),
                "reciprocal_rank": reciprocal_rank(ranked, relevant),
            }
        )
    report = {
        "questions": len(rows),
        "recall_at_k": sum(row["recall_at_k"] for row in rows) / max(len(rows), 1),
        "mrr": sum(row["reciprocal_rank"] for row in rows) / max(len(rows), 1),
        "rows": rows,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ["questions", "recall_at_k", "mrr"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
