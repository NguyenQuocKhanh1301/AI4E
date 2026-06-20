from __future__ import annotations

import argparse

from r2ai_retriever.bm25 import build_bm25_from_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the local legal retrieval indexes.")
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--bm25-index-dir", required=True)
    parser.add_argument("--chroma-dir")
    parser.add_argument("--collection", default="r2ai_legal_chunks")
    parser.add_argument("--model", default="BAAI/bge-m3")
    args = parser.parse_args()

    count = build_bm25_from_jsonl(args.chunks, args.bm25_index_dir)
    print(f"bm25_indexed_chunks={count}")
    if args.chroma_dir:
        from r2ai_retriever.dense_chroma import build_chroma

        dense_count = build_chroma(args.chunks, args.chroma_dir, args.collection, args.model)
        print(f"dense_indexed_chunks={dense_count}")


if __name__ == "__main__":
    main()
