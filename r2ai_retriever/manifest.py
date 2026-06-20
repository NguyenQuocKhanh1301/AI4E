from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .io_utils import write_json


CORPUS_SCHEMA_VERSION = "2.0"
INDEX_SCHEMA_VERSION = "1.0"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_records(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    records = []
    for value in sorted((Path(path) for path in paths), key=lambda path: str(path)):
        records.append({"path": str(value), "bytes": value.stat().st_size, "sha256": sha256_file(value)})
    return records


def write_corpus_manifest(
    corpus_path: str | Path,
    count: int,
    source_paths: Iterable[str | Path],
    seed_path: str | Path | None,
) -> Path:
    corpus = Path(corpus_path)
    manifest_path = corpus.with_suffix(corpus.suffix + ".manifest.json")
    payload = {
        "kind": "r2ai_legal_corpus",
        "schema_version": CORPUS_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus": {"path": str(corpus), "chunks": count, "bytes": corpus.stat().st_size, "sha256": sha256_file(corpus)},
        "seed": ({"path": str(seed_path), "sha256": sha256_file(seed_path)} if seed_path else None),
        "sources": file_records(source_paths),
    }
    write_json(manifest_path, payload)
    return manifest_path


def write_index_manifest(index_dir: str | Path, chunks_path: str | Path, count: int, index_type: str) -> Path:
    directory = Path(index_dir)
    manifest_path = directory / "index_manifest.json"
    write_json(
        manifest_path,
        {
            "kind": "r2ai_legal_index",
            "schema_version": INDEX_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "index_type": index_type,
            "chunks": count,
            "source": {"path": str(chunks_path), "sha256": sha256_file(chunks_path)},
        },
    )
    return manifest_path
