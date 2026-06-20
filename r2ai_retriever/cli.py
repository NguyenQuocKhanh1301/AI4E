from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bm25 import build_bm25_from_jsonl
from .corpus import prepare_corpus
from .hybrid import HybridRetriever
from .io_utils import read_json, write_jsonl
from .question_analysis import analyze_questions, render_markdown


def _retriever_from_args(args: argparse.Namespace) -> HybridRetriever:
    dense_search = None
    if getattr(args, "dense_persist_dir", None):
        from .dense_chroma import ChromaSearcher

        searcher = ChromaSearcher(args.dense_persist_dir, args.dense_collection, args.dense_model)
        dense_search = searcher.search
    return HybridRetriever.from_bm25_dir(args.index_dir, dense_search=dense_search)


def cmd_inspect_questions(args: argparse.Namespace) -> None:
    data = read_json(args.questions)
    print(f"questions={len(data)}")
    for row in data[: args.limit]:
        print(f"{row['id']}: {row['question']}")


def cmd_prepare(args: argparse.Namespace) -> None:
    n = prepare_corpus(
        args.detail_dir,
        args.articles_json,
        args.out,
        seed_path=args.seeds,
        strict_seeds=not args.allow_missing_seeds,
    )
    print(f"chunks={n}")
    print(f"out={args.out}")


def cmd_build_bm25(args: argparse.Namespace) -> None:
    n = build_bm25_from_jsonl(args.chunks, args.index_dir)
    print(f"indexed_chunks={n}")
    print(f"index_dir={args.index_dir}")


def cmd_search(args: argparse.Namespace) -> None:
    retriever = _retriever_from_args(args)
    results = retriever.search(
        args.query,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        include_expired=True if args.include_expired else None,
    )
    for row in results:
        meta = row.get("metadata") or {}
        print(f"[{row['rank']}] {row.get('rerank_score', row.get('score')):.4f} {row['citation']}")
        print(f"    {meta.get('doc_title') or meta.get('doc_id')}")
        print(f"    {row['snippet']}")
        if meta.get("url"):
            print(f"    {meta['url']}")


def cmd_retrieve_questions(args: argparse.Namespace) -> None:
    retriever = _retriever_from_args(args)
    questions = read_json(args.questions)
    rows = []
    for q in questions:
        results = retriever.search(
            q["question"],
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            include_expired=True if args.include_expired else None,
        )
        rows.append({"id": q["id"], "question": q["question"], "contexts": results})
    write_jsonl(args.out, rows)
    print(f"questions={len(rows)}")
    print(f"out={args.out}")


def cmd_analyze_questions(args: argparse.Namespace) -> None:
    questions = read_json(args.questions)
    report = analyze_questions(questions, top_terms=args.top_terms)
    text = render_markdown(report)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"out={args.out}")


def cmd_build_chroma(args: argparse.Namespace) -> None:
    from .dense_chroma import build_chroma

    n = build_chroma(args.chunks, args.persist_dir, args.collection, args.model, args.batch_size)
    print(f"dense_indexed_chunks={n}")
    print(f"persist_dir={args.persist_dir}")


def cmd_search_chroma(args: argparse.Namespace) -> None:
    from .dense_chroma import search_chroma

    results = search_chroma(args.query, args.persist_dir, args.collection, args.model, args.top_k)
    for row in results:
        print(f"[{row['rank']}] {row['dense_score']:.4f} {row['citation']}")
        print(f"    {row['text'][:700]}")


def cmd_crawl_vbpl(args: argparse.Namespace) -> None:
    from .vbpl_crawler import crawl_seeds

    report = crawl_seeds(args.seeds, args.out_dir, args.limit)
    print(f"crawl_total={report['total']}")
    print(f"crawl_ok={report['ok']}")
    print(f"out_dir={args.out_dir}")


def cmd_crawl_chinhphu(args: argparse.Namespace) -> None:
    from .chinhphu_crawler import crawl_seeds

    report = crawl_seeds(args.seeds, args.out_dir, args.limit)
    print(f"crawl_total={report['total']}")
    print(f"crawl_ok={report['ok']}")
    print(f"out_dir={args.out_dir}")


def cmd_enrich_pdf(args: argparse.Namespace) -> None:
    from .pdf_enricher import enrich_detail_dir

    report = enrich_detail_dir(args.detail_dir, args.files_dir, args.limit, download=not args.no_download)
    print(f"pdf_total={report['total']}")
    print(f"pdf_ok={report['ok']}")
    print(f"pdf_empty={report['empty']}")
    print(f"pdf_error={report['error']}")
    print(f"files_dir={args.files_dir}")


def cmd_audit_corpus(args: argparse.Namespace) -> None:
    from .corpus_audit import audit_detail_dir

    report = audit_detail_dir(args.detail_dir, args.out, args.seeds)
    print(f"detail_total={report['total']}")
    print(f"content_ready={report['content_ready']}")
    print(f"needs_text={report['needs_text']}")
    if args.out:
        print(f"out={args.out}")


def cmd_enrich_vbpl_gateway(args: argparse.Namespace) -> None:
    from .vbpl_gateway import enrich_detail_dir

    report = enrich_detail_dir(
        seed_path=args.seeds,
        detail_dir=args.detail_dir,
        out_dir=args.out_dir,
        limit=args.limit,
        missing_only=not args.all,
    )
    print(f"enrich_total={report['total']}")
    print(f"enrich_ok={report['ok']}")
    print(f"skipped_has_content={report['skipped_has_content']}")
    print(f"not_found={report['not_found']}")
    print(f"invalid_content={report['invalid_content']}")
    print(f"error={report['error']}")
    print(f"out_dir={report['out_dir']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="r2ai-retriever")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("inspect-questions")
    p.add_argument("--questions", required=True)
    p.add_argument("--limit", type=int, default=5)
    p.set_defaults(func=cmd_inspect_questions)

    p = sub.add_parser("prepare")
    p.add_argument("--detail-dir")
    p.add_argument("--articles-json")
    p.add_argument("--seeds", help="Only include these document numbers and verify that every seed produced chunks.")
    p.add_argument("--allow-missing-seeds", action="store_true")
    p.add_argument("--out", default=str(Path("data") / "processed" / "law_chunks.jsonl"))
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("build-bm25")
    p.add_argument("--chunks", required=True)
    p.add_argument("--index-dir", default=str(Path("data") / "indexes" / "bm25"))
    p.set_defaults(func=cmd_build_bm25)

    p = sub.add_parser("search")
    p.add_argument("--index-dir", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--candidate-k", type=int, default=50)
    p.add_argument("--dense-persist-dir")
    p.add_argument("--dense-collection", default="r2ai_legal_chunks")
    p.add_argument("--dense-model", default="BAAI/bge-m3")
    p.add_argument("--include-expired", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("retrieve-questions")
    p.add_argument("--index-dir", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--out", default=str(Path("outputs") / "retrieval_contexts.jsonl"))
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--candidate-k", type=int, default=60)
    p.add_argument("--dense-persist-dir")
    p.add_argument("--dense-collection", default="r2ai_legal_chunks")
    p.add_argument("--dense-model", default="BAAI/bge-m3")
    p.add_argument("--include-expired", action="store_true")
    p.set_defaults(func=cmd_retrieve_questions)

    p = sub.add_parser("analyze-questions")
    p.add_argument("--questions", required=True)
    p.add_argument("--out", default=str(Path("outputs") / "question_topic_report.md"))
    p.add_argument("--top-terms", type=int, default=40)
    p.set_defaults(func=cmd_analyze_questions)

    p = sub.add_parser("build-chroma")
    p.add_argument("--chunks", required=True)
    p.add_argument("--persist-dir", default=str(Path("data") / "indexes" / "chroma"))
    p.add_argument("--collection", default="r2ai_legal_chunks")
    p.add_argument("--model", default="BAAI/bge-m3")
    p.add_argument("--batch-size", type=int, default=64)
    p.set_defaults(func=cmd_build_chroma)

    p = sub.add_parser("search-chroma")
    p.add_argument("--persist-dir", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--collection", default="r2ai_legal_chunks")
    p.add_argument("--model", default="BAAI/bge-m3")
    p.add_argument("--top-k", type=int, default=8)
    p.set_defaults(func=cmd_search_chroma)

    p = sub.add_parser("crawl-vbpl")
    p.add_argument("--seeds", default=str(Path("data") / "seeds" / "sme_vbpl_seeds.json"))
    p.add_argument("--out-dir", default=str(Path("data") / "raw" / "vbpl"))
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_crawl_vbpl)

    p = sub.add_parser("crawl-chinhphu")
    p.add_argument("--seeds", default=str(Path("data") / "seeds" / "sme_vbpl_seeds.json"))
    p.add_argument("--out-dir", default=str(Path("data") / "raw" / "chinhphu"))
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_crawl_chinhphu)

    p = sub.add_parser("enrich-pdf")
    p.add_argument("--detail-dir", default=str(Path("data") / "raw" / "chinhphu" / "json"))
    p.add_argument("--files-dir", default=str(Path("data") / "raw" / "chinhphu" / "files"))
    p.add_argument("--limit", type=int)
    p.add_argument("--no-download", action="store_true")
    p.set_defaults(func=cmd_enrich_pdf)

    p = sub.add_parser("audit-corpus")
    p.add_argument("--detail-dir", default=str(Path("data") / "raw" / "chinhphu" / "json"))
    p.add_argument("--out", default=str(Path("outputs") / "corpus_audit.json"))
    p.add_argument("--seeds")
    p.set_defaults(func=cmd_audit_corpus)

    p = sub.add_parser("enrich-vbpl-gateway")
    p.add_argument("--seeds", default=str(Path("data") / "seeds" / "sme_vbpl_seeds.json"))
    p.add_argument("--detail-dir", default=str(Path("data") / "raw" / "chinhphu" / "json"))
    p.add_argument("--out-dir")
    p.add_argument("--limit", type=int)
    p.add_argument("--all", action="store_true", help="Refresh documents even when local content already exists.")
    p.set_defaults(func=cmd_enrich_vbpl_gateway)
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
