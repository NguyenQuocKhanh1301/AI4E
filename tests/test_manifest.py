import json

from r2ai_retriever.manifest import INDEX_SCHEMA_VERSION, sha256_file, write_index_manifest


def test_index_manifest_records_source_hash(tmp_path) -> None:
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text('{"chunk_id":"x","text":"Điều 1"}\n', encoding="utf-8")
    index_dir = tmp_path / "index"
    index_dir.mkdir()

    path = write_index_manifest(index_dir, chunks, 1, "bm25")
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == INDEX_SCHEMA_VERSION
    assert manifest["chunks"] == 1
    assert manifest["source"]["sha256"] == sha256_file(chunks)
