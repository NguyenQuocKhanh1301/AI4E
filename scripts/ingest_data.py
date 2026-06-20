from __future__ import annotations

import argparse

from r2ai_retriever.corpus import prepare_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare validated legal chunks from detail JSON files.")
    parser.add_argument("--detail-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds")
    parser.add_argument("--allow-missing-seeds", action="store_true")
    args = parser.parse_args()
    count = prepare_corpus(
        args.detail_dir,
        None,
        args.out,
        seed_path=args.seeds,
        strict_seeds=not args.allow_missing_seeds,
    )
    print(f"chunks={count}")


if __name__ == "__main__":
    main()
