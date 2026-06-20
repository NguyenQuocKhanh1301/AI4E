from __future__ import annotations

import argparse
import json
import sys

from r2ai_retriever.hybrid import HybridRetriever


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Run one local retrieval query.")
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--candidate-k", type=int, default=80)
    parser.add_argument("--include-expired", action="store_true")
    args = parser.parse_args()

    retriever = HybridRetriever.from_bm25_dir(args.index_dir)
    results = retriever.search(
        args.query,
        top_k=args.top_k,
        candidate_k=max(args.candidate_k, args.top_k),
        include_expired=args.include_expired,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
