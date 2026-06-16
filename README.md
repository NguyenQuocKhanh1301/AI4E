# R2AI Retriever Workspace

Pipeline local cho vai Retriever trong bài toán R2AI Legal Assistant:

1. Chuẩn hóa dữ liệu văn bản pháp luật từ JSON/HTML.
2. Tách cấu trúc `Văn bản -> Chương -> Mục -> Điều -> Khoản -> Điểm`.
3. Sinh chunk giàu metadata để truy vấn và trích dẫn.
4. Build BM25 index chạy được ngay bằng Python chuẩn.
5. Tùy chọn thêm dense embedding/rerank để thành Hybrid Search.

## Quickstart

```powershell
python -m r2ai_retriever.cli inspect-questions --questions .\R2AIStage1DATA.json
python -m r2ai_retriever.cli prepare --detail-dir .\_mentor_day2_reference\R2AI_VBPL\filtered\json --out .\data\processed\law_chunks.jsonl
python -m r2ai_retriever.cli build-bm25 --chunks .\data\processed\law_chunks.jsonl --index-dir .\data\indexes\bm25
python -m r2ai_retriever.cli search --index-dir .\data\indexes\bm25 --query "Doanh nghiệp nhỏ và vừa được hỗ trợ gì về thuế và đất đai?"
python -m r2ai_retriever.cli retrieve-questions --index-dir .\data\indexes\bm25 --questions .\R2AIStage1DATA.json --out .\outputs\retrieval_contexts.jsonl
```

## Corpus SME hiện tại

Pipeline local đã được chạy trên seed SME trong `data/seeds/sme_vbpl_seeds.json`:

```powershell
python -m r2ai_retriever.cli crawl-chinhphu --seeds .\data\seeds\sme_vbpl_seeds.json --out-dir .\data\raw\chinhphu
python -m r2ai_retriever.cli enrich-vbpl-gateway --seeds .\data\seeds\sme_vbpl_seeds.json --detail-dir .\data\raw\chinhphu\json
python -m r2ai_retriever.cli audit-corpus --detail-dir .\data\raw\chinhphu\json --seeds .\data\seeds\sme_vbpl_seeds.json --out .\outputs\corpus_audit.json
python -m r2ai_retriever.cli prepare --detail-dir .\data\raw\chinhphu\json --out .\data\processed\law_chunks.chinhphu.jsonl
python -m r2ai_retriever.cli build-bm25 --chunks .\data\processed\law_chunks.chinhphu.jsonl --index-dir .\data\indexes\bm25_chinhphu
python -m r2ai_retriever.cli retrieve-questions --index-dir .\data\indexes\bm25_chinhphu --questions .\R2AIStage1DATA.json --out .\outputs\retrieval_contexts.bm25_chinhphu.jsonl --top-k 8 --candidate-k 80
```

Kết quả gần nhất:

- 37 văn bản seed SME theo các nhóm: SME support, đăng ký kinh doanh/đầu tư, thuế-hóa đơn, kế toán, lao động-BHXH, đấu thầu, thương mại/SHTT/dữ liệu cá nhân, xử phạt, hải quan-xuất nhập khẩu.
- Audit corpus: `content_ready=37`, `needs_text=0`.
- Chunk/index: `24,674` chunks theo Điều/Khoản/Điểm.
- Retrieval output: `2,000` câu hỏi trong `outputs/retrieval_contexts.bm25_chinhphu.jsonl`.
- `78/2021/TT-BTC` đã được thay bằng `32/2025/TT-BTC` vì VBPL ghi nhận 78/2021 hết hiệu lực toàn bộ và chỉ có PDF/HTML rỗng; 32/2025 còn hiệu lực từ 2025-06-01 cho cùng chủ đề hóa đơn, chứng từ.

Nếu chưa có corpus chính thức của nhóm, lệnh `prepare` ở trên dùng thư mục JSON local lấy từ repo mentor chỉ như dữ liệu thử nghiệm. Khi nhóm crawl từ nguồn chính thống, thay `--detail-dir` bằng thư mục JSON của nhóm.

## Cấu trúc chính

- `r2ai_retriever/schema.py`: dataclass metadata/chunk thống nhất.
- `r2ai_retriever/law_parser.py`: bóc HTML pháp luật thành Điều/Khoản/Điểm.
- `r2ai_retriever/corpus.py`: đọc JSON nguồn và xuất `law_chunks.jsonl`.
- `r2ai_retriever/bm25.py`: BM25 thuần Python, lưu/load index.
- `r2ai_retriever/dense_chroma.py`: optional dense index bằng `sentence-transformers` + ChromaDB.
- `r2ai_retriever/hybrid.py`: query expansion, rerank nhẹ và RRF.
- `docs/metadata_schema.md`: schema metadata đề xuất để bàn giao cho team.
- `docs/source_strategy.md`: phạm vi dữ liệu SME và thứ tự ưu tiên crawl.

## Gợi ý nâng cấp hybrid

Baseline này cố ý không bắt buộc dependency nặng. Khi sẵn sàng nâng cấp:

- Embedding: `BAAI/bge-m3`, `AITeamVN/Vietnamese_Embedding`, hoặc model tiếng Việt nội bộ.
- Vector DB: ChromaDB cho prototype, Milvus/Qdrant cho scale.
- Rerank: `BAAI/bge-reranker-v2-m3` hoặc cross-encoder tiếng Việt nếu có.
- Merge: Reciprocal Rank Fusion giữa BM25 và dense, sau đó rerank top 50.

Lệnh optional khi đã cài dense dependencies:

```powershell
pip install sentence-transformers chromadb
python -m r2ai_retriever.cli build-chroma --chunks .\data\processed\law_chunks.jsonl --persist-dir .\data\indexes\chroma --model BAAI/bge-m3
python -m r2ai_retriever.cli search-chroma --persist-dir .\data\indexes\chroma --query "doanh nghiệp nhỏ và vừa được hỗ trợ thuế gì?"
```
