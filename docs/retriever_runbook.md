# Retriever Runbook

Vai của bạn trong team:

- Cung cấp dữ liệu truy vấn sạch, có citation và metadata hiệu lực.
- Đảm bảo mỗi context đủ nhỏ để LLM đọc, nhưng đủ header để không mất ngữ cảnh.
- Tối ưu recall trước, precision sau bằng rerank.
- Bàn giao cho QA module dạng `question -> contexts[]`.

## Luồng Local

```powershell
python -m r2ai_retriever.cli analyze-questions --questions .\R2AIStage1DATA.json --out .\outputs\question_topic_report.md
python -m r2ai_retriever.cli prepare --detail-dir .\path\to\legal_json --out .\data\processed\law_chunks.jsonl
python -m r2ai_retriever.cli build-bm25 --chunks .\data\processed\law_chunks.jsonl --index-dir .\data\indexes\bm25
python -m r2ai_retriever.cli retrieve-questions --index-dir .\data\indexes\bm25 --questions .\R2AIStage1DATA.json --out .\outputs\retrieval_contexts.jsonl
```

## Luồng đã chốt cho branch AI4E_Nhat

```powershell
python -m r2ai_retriever.cli crawl-chinhphu --seeds .\data\seeds\sme_vbpl_seeds.json --out-dir .\data\raw\chinhphu
python -m r2ai_retriever.cli enrich-vbpl-gateway --seeds .\data\seeds\sme_vbpl_seeds.json --detail-dir .\data\raw\chinhphu\json
python -m r2ai_retriever.cli audit-corpus --detail-dir .\data\raw\chinhphu\json --seeds .\data\seeds\sme_vbpl_seeds.json --out .\outputs\corpus_audit.json
python -m r2ai_retriever.cli prepare --detail-dir .\data\raw\chinhphu\json --out .\data\processed\law_chunks.chinhphu.jsonl
python -m r2ai_retriever.cli build-bm25 --chunks .\data\processed\law_chunks.chinhphu.jsonl --index-dir .\data\indexes\bm25_chinhphu
python -m r2ai_retriever.cli retrieve-questions --index-dir .\data\indexes\bm25_chinhphu --questions .\R2AIStage1DATA.json --out .\outputs\retrieval_contexts.bm25_chinhphu.jsonl --top-k 8 --candidate-k 80
```

Kết quả kiểm chứng local:

- `corpus_audit`: 37/37 văn bản seed có text, `needs_text=0`.
- `prepare`: 24,674 chunks.
- `build-bm25`: 24,674 chunks đã index.
- `retrieve-questions`: 2,000 câu hỏi đã có `contexts`.
- Dense/Chroma là optional vì máy hiện chưa có `chromadb` và `sentence-transformers`; cài dependency trước khi build dense.

## Contract Với Module QA

Mỗi dòng trong `outputs/retrieval_contexts.jsonl`:

```json
{
  "id": 1,
  "question": "...",
  "contexts": [
    {
      "chunk_id": "vbpl:...",
      "text": "...",
      "citation": "...",
      "metadata": {"doc_id": "...", "effective_status": "Còn hiệu lực"},
      "rank": 1,
      "rerank_score": 12.34
    }
  ]
}
```

QA nên bắt buộc LLM:

- Chỉ trả lời dựa trên `contexts`.
- Nêu citation theo `citation` và `url` nếu có.
- Nếu context thiếu căn cứ, trả lời là chưa đủ dữ liệu thay vì bịa.

## Nâng Cấp Hybrid

1. Build BM25 như baseline.
2. Encode cùng `law_chunks.jsonl` bằng `BAAI/bge-m3` hoặc model tiếng Việt tốt hơn.
3. Lưu vector vào ChromaDB/Milvus với `chunk_id` là khóa chính.
4. Khi query: BM25 top 80 + dense top 80.
5. Merge bằng RRF, rerank top 50, trả top 8 cho QA.

## Checklist Chất Lượng

- Chunk có `doc_number`, `doc_title`, `article`, `effective_status`.
- Văn bản hết hiệu lực không bị ưu tiên nếu có văn bản thay thế còn hiệu lực.
- Câu hỏi có từ viết tắt như SME/BHXH/GTGT vẫn truy được nhờ query expansion.
- Ít nhất 3 context đầu phải cùng chủ đề câu hỏi.
- Với câu hỏi xử phạt, ưu tiên nghị định xử phạt và điều/khoản quy định biện pháp khắc phục.
