from __future__ import annotations

import json
from typing import Any

from .io_utils import read_jsonl
from .manifest import sha256_file, write_index_manifest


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
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            flat[key] = value
        else:
            flat[key] = json.dumps(value, ensure_ascii=False)
    return flat


def _delete_stale_vectors(collection: Any, desired_ids: set[str], batch_size: int) -> int:
    existing_ids = set(collection.get(include=[]).get("ids") or [])
    stale_ids = sorted(existing_ids - desired_ids)
    for start in range(0, len(stale_ids), batch_size):
        collection.delete(ids=stale_ids[start : start + batch_size])
    return len(stale_ids)


def build_chroma(
    chunks_path: str,
    persist_dir: str,
    collection_name: str = "r2ai_legal_chunks",
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 64,
) -> int:
    chromadb, SentenceTransformer = _require_optional()
    rows = list(read_jsonl(chunks_path))
    client = chromadb.PersistentClient(path=persist_dir)
    source_hash = sha256_file(chunks_path)
    try:
        collection = client.get_collection(collection_name)
    except chromadb.errors.NotFoundError:
        collection = client.create_collection(
            collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": model_name, "source_sha256": source_hash},
        )
    else:
        existing_model = (collection.metadata or {}).get("embedding_model")
        if existing_model and existing_model != model_name:
            raise RuntimeError(
                f"Collection {collection_name!r} was built with {existing_model!r}; "
                f"use a new collection or recreate it before switching to {model_name!r}."
            )

    desired_ids = {str(row["chunk_id"]) for row in rows}
    _delete_stale_vectors(collection, desired_ids, batch_size)

    model = SentenceTransformer(model_name)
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
    collection.modify(
        metadata={
            **(collection.metadata or {}),
            "hnsw:space": "cosine",
            "embedding_model": model_name,
            "source_sha256": source_hash,
        }
    )
    write_index_manifest(persist_dir, chunks_path, len(rows), f"chroma:{collection_name}:{model_name}")
    return len(rows)


class ChromaSearcher:
    def __init__(
        self,
        persist_dir: str,
        collection_name: str = "r2ai_legal_chunks",
        model_name: str = "BAAI/bge-m3",
    ) -> None:
        chromadb, SentenceTransformer = _require_optional()
        client = chromadb.PersistentClient(path=persist_dir)
        self.collection = client.get_collection(collection_name)
        existing_model = (self.collection.metadata or {}).get("embedding_model")
        if existing_model and existing_model != model_name:
            raise RuntimeError(
                f"Collection {collection_name!r} was built with {existing_model!r}; "
                f"query it with that model instead of {model_name!r}."
            )
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        vector = self.model.encode([query], normalize_embeddings=True).tolist()[0]
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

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


def search_chroma(
    query: str,
    persist_dir: str,
    collection_name: str = "r2ai_legal_chunks",
    model_name: str = "BAAI/bge-m3",
    top_k: int = 8,
) -> list[dict[str, Any]]:
    return ChromaSearcher(persist_dir, collection_name, model_name).search(query, top_k)
