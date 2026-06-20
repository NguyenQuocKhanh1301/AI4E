# R2AI Retriever Workspace

Pipeline local cho vai Retriever trong bài toán R2AI Legal Assistant:

1. Chuẩn hóa dữ liệu văn bản pháp luật từ JSON/HTML.
2. Tách cấu trúc `Văn bản -> Chương -> Mục -> Điều -> Khoản -> Điểm`.
3. Sinh chunk giàu metadata để truy vấn và trích dẫn.
4. Build BM25 index chạy được ngay bằng Python chuẩn.
5. Tùy chọn thêm dense embedding/rerank để thành Hybrid Search.

## Cài đặt và kiểm tra

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
```

## Corpus SME hiện tại

Pipeline local đã được chạy trên seed SME trong `data/seeds/sme_vbpl_seeds.json`:

```powershell
python -m r2ai_retriever.cli crawl-chinhphu --seeds .\data\seeds\sme_vbpl_seeds.json --out-dir .\data\raw\chinhphu
python -m r2ai_retriever.cli enrich-vbpl-gateway --seeds .\data\seeds\sme_vbpl_seeds.json --detail-dir .\data\raw\chinhphu\json
python -m r2ai_retriever.cli enrich-pdf --detail-dir .\data\raw\chinhphu\json --files-dir .\data\raw\chinhphu\files
python -m r2ai_retriever.cli audit-corpus --detail-dir .\data\raw\chinhphu\json --seeds .\data\seeds\sme_vbpl_seeds.json --out .\outputs\corpus_audit.json
python -m r2ai_retriever.cli prepare --detail-dir .\data\raw\chinhphu\json --seeds .\data\seeds\sme_vbpl_seeds.json --out .\data\processed\law_chunks.chinhphu.jsonl
python -m r2ai_retriever.cli build-bm25 --chunks .\data\processed\law_chunks.chinhphu.jsonl --index-dir .\data\indexes\bm25_chinhphu
python -m r2ai_retriever.cli retrieve-questions --index-dir .\data\indexes\bm25_chinhphu --questions .\R2AIStage1DATA.json --out .\outputs\retrieval_contexts.bm25_chinhphu.jsonl --top-k 8 --candidate-k 80
```

Seed chính chỉ chứa văn bản hiện hành/thay thế mới nhất. Văn bản cũ được tách sang
`data/seeds/historical_vbpl_seeds.json` để phục vụ câu hỏi lịch sử và không làm giảm độ chính xác mặc định.
Mỗi lần build corpus/index đều sinh manifest có phiên bản schema và SHA-256 nguồn để phát hiện dữ liệu lệch phiên bản.

Các quality gate hiện bắt buộc:

- Nội dung phải có cấu trúc Điều và không chứa script/CSS/footer của trang nguồn.
- Candidate phải khớp chính xác số hiệu khi seed đã có số hiệu.
- `prepare --seeds` dừng với lỗi nếu bất kỳ seed nào không sinh được chunk hợp lệ.
- Chunk dài được chia ở tối đa 1.800 ký tự và giữ lại tiêu đề Điều/Khoản làm ngữ cảnh.
- PDF scan không có text phải được OCR hoặc thay bằng nguồn toàn văn chính thức; pipeline không còn coi độ dài HTML là bằng chứng nội dung hợp lệ.
- Truy vấn mặc định loại văn bản hết hiệu lực toàn bộ; câu hỏi lịch sử, số hiệu được nêu rõ, hoặc `--include-expired` vẫn có thể lấy văn bản cũ.

Riêng `125/2020/NĐ-CP`, pipeline dùng toàn văn hợp nhất chính thức `15/VBHN-BTC` thay cho trang đính chính/PDF scan không có text. Dữ liệu thô, corpus, index và output được bỏ qua bởi Git; chỉ seed, mã nguồn và benchmark được quản lý phiên bản.

## Chạy API trả lời có căn cứ

```powershell
Copy-Item .env.example .env
$env:R2AI_INDEX_DIR="data/indexes/bm25_chinhphu"
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Các endpoint: `GET /health`, `POST /retrieve`, `POST /answer`. Nếu không cấu hình khóa LLM, API dùng chế độ extractive fallback local; nếu có `R2AI_LLM_API_KEY`, pipeline dùng endpoint OpenAI-compatible trong `.env`.

## Đánh giá retrieval

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --benchmark .\data\benchmarks\retrieval_smoke.json --index-dir .\data\indexes\bm25_chinhphu --out .\outputs\retrieval_benchmark.json
.\.venv\Scripts\python.exe -m scripts.test_query --index-dir .\data\indexes\bm25_chinhphu --query "Doanh nghiệp nhỏ và vừa được hỗ trợ gì?"
```

Benchmark smoke hiện có 8 câu hỏi và kiểm tra Recall@K/MRR theo số hiệu văn bản. Đây là regression gate nhỏ, không thay thế bộ đánh giá nghiệp vụ đầy đủ.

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
python -m pip install -e ".[dense]"
python -m r2ai_retriever.cli build-chroma --chunks .\data\processed\law_chunks.jsonl --persist-dir .\data\indexes\chroma --model BAAI/bge-m3
python -m r2ai_retriever.cli search-chroma --persist-dir .\data\indexes\chroma --query "doanh nghiệp nhỏ và vừa được hỗ trợ thuế gì?"
```

Để chạy hybrid thật sự (BM25 + Chroma + RRF), truyền thêm `--dense-persist-dir` cho lệnh `search` hoặc `retrieve-questions`. Chroma đồng bộ theo `chunk_id`, xóa vector không còn trong corpus và từ chối truy vấn bằng embedding model khác model đã dùng để build collection.
