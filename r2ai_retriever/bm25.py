from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io_utils import read_jsonl, write_jsonl
from .manifest import write_index_manifest
from .schema import LegalChunk
from .text import compact_snippet, expand_query, tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: list[dict[str, Any]] = []
        self.doc_len: list[int] = []
        self.avgdl = 0.0
        self.inverted: dict[str, list[tuple[int, int]]] = {}
        self.df: dict[str, int] = {}

    def build(self, chunks: list[LegalChunk]) -> None:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.docs = []
        self.doc_len = []
        for doc_idx, chunk in enumerate(chunks):
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self.doc_len.append(len(tokens))
            self.docs.append(chunk.to_dict())
            for token, tf in counts.items():
                postings[token].append((doc_idx, tf))
        self.inverted = dict(postings)
        self.df = {token: len(rows) for token, rows in self.inverted.items()}
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)

    def _idf(self, token: str) -> float:
        n = len(self.docs)
        df = self.df.get(token, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10, expand: bool = True) -> list[dict[str, Any]]:
        query_text = expand_query(query) if expand else query
        scores: dict[int, float] = defaultdict(float)
        for token in tokenize(query_text):
            idf = self._idf(token)
            for doc_idx, tf in self.inverted.get(token, []):
                dl = self.doc_len[doc_idx] or 1
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                scores[doc_idx] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results = []
        for rank, (doc_idx, score) in enumerate(ranked, start=1):
            doc = dict(self.docs[doc_idx])
            doc["rank"] = rank
            doc["score"] = score
            doc["snippet"] = compact_snippet(doc["text"])
            results.append(doc)
        return results

    def save(self, index_dir: str | Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        with (index_dir / "bm25.pkl").open("wb") as f:
            pickle.dump(
                {
                    "k1": self.k1,
                    "b": self.b,
                    "docs": self.docs,
                    "doc_len": self.doc_len,
                    "avgdl": self.avgdl,
                    "inverted": self.inverted,
                    "df": self.df,
                },
                f,
            )
        write_jsonl(index_dir / "docs.jsonl", self.docs)

    @classmethod
    def load(cls, index_dir: str | Path) -> "BM25Index":
        with (Path(index_dir) / "bm25.pkl").open("rb") as f:
            data = pickle.load(f)
        idx = cls(k1=data["k1"], b=data["b"])
        idx.docs = data["docs"]
        idx.doc_len = data["doc_len"]
        idx.avgdl = data["avgdl"]
        idx.inverted = data["inverted"]
        idx.df = data["df"]
        return idx


def build_bm25_from_jsonl(chunks_path: str, index_dir: str) -> int:
    chunks = [LegalChunk.from_dict(row) for row in read_jsonl(chunks_path)]
    index = BM25Index()
    index.build(chunks)
    index.save(index_dir)
    write_index_manifest(index_dir, chunks_path, len(chunks), "bm25")
    return len(chunks)
