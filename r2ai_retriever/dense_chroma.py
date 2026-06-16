from __future__ import annotations

import json
from typing import Any

from .io_utils import read_jsonl


def _require_optional():
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Dense retrieval cần cài optional dependencies: "
            "pip install sentence-transformers chromadb"
        ) from exc
    return chromadb, SentenceTransformer


def _flat_metadata(row: dict[str, Any]) -> dict[str, str | int | float | bool | None]:
    meta = dict(row.get("metadata") or {})
    flat: dict[str, str | int | float | bool | None] = {
        "chunk_id": row["chunk_id"],
        "citation": row.get("citation") or "",
    }
    for key, value in meta.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            flat[key] = value
        else:
            flat[key] = json.dumps(value, ensure_ascii=False)
    return flat


def build_chroma(
    chunks_path: str,
    persist_dir: str,
    collection_name: str = "r2ai_legal_chunks",
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 64,
) -> int:
    chromadb, SentenceTransformer = _require_optional()
    rows = list(read_jsonl(chunks_path))
    model = SentenceTransformer(model_name)
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [row["text"] for row in batch]
        vectors = model.encode(texts, normalize_embeddings=True).tolist()
        collection.upsert(
            ids=[row["chunk_id"] for row in batch],
            documents=texts,
            embeddings=vectors,
            metadatas=[_flat_metadata(row) for row in batch],
        )
    return len(rows)


def search_chroma(
    query: str,
    persist_dir: str,
    collection_name: str = "r2ai_legal_chunks",
    model_name: str = "BAAI/bge-m3",
    top_k: int = 8,
) -> list[dict[str, Any]]:
    chromadb, SentenceTransformer = _require_optional()
    model = SentenceTransformer(model_name)
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    vector = model.encode([query], normalize_embeddings=True).tolist()[0]
    result = collection.query(query_embeddings=[vector], n_results=top_k, include=["documents", "metadatas", "distances"])

    rows = []
    ids = result.get("ids", [[]])[0]
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    for rank, (chunk_id, text, meta, distance) in enumerate(zip(ids, docs, metas, distances), start=1):
        rows.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "text": text,
                "citation": meta.get("citation") if meta else "",
                "metadata": meta or {},
                "dense_distance": distance,
                "dense_score": 1.0 - float(distance),
            }
        )
    return rows

