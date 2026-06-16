from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class LegalMetadata:
    source: str = "local"
    doc_id: str = ""
    url: str | None = None
    doc_number: str = ""
    doc_title: str = ""
    doc_type: str = ""
    issuing_agency: str = ""
    issued_date: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    effective_status: str = ""
    chapter: str | None = None
    section: str | None = None
    article: str | None = None
    clause: str | None = None
    point: str | None = None
    hierarchy_path: str = ""
    relation_summary: dict[str, list[str]] = field(default_factory=dict)
    source_updated_at: str | None = None
    crawled_at: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LegalChunk:
    chunk_id: str
    text: str
    citation: str
    metadata: LegalMetadata

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "citation": self.citation,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LegalChunk":
        meta = dict(data.get("metadata") or {})
        known = {field.name for field in LegalMetadata.__dataclass_fields__.values()}
        extra = {k: meta.pop(k) for k in list(meta) if k not in known}
        if extra:
            meta.setdefault("extra", {}).update(extra)
        return cls(
            chunk_id=str(data["chunk_id"]),
            text=str(data["text"]),
            citation=str(data.get("citation") or ""),
            metadata=LegalMetadata(**meta),
        )

