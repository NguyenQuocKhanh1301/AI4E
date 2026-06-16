# Metadata Schema Cho Legal Chunks

Mỗi chunk nên là một dòng JSONL. Trường bắt buộc:

```json
{
  "chunk_id": "vbpl:175155:dieu:2:khoan:4",
  "text": "Điều 2. Hiệu lực thi hành...",
  "citation": "Thông tư 10/2025/TT-BGTVT, Điều 2 khoản 4",
  "metadata": {
    "source": "vbpl.vn",
    "doc_id": "175155",
    "url": "https://vbpl.vn/van-ban/chi-tiet/--175155",
    "doc_number": "10/2025/TT-BGTVT",
    "doc_title": "Thông tư số 10/2025/TT-BGTVT...",
    "doc_type": "Thông tư",
    "issuing_agency": "Bộ Giao thông vận tải",
    "issued_date": "2025-02-14",
    "effective_from": "2025-08-20",
    "effective_to": null,
    "effective_status": "Còn hiệu lực",
    "chapter": null,
    "section": null,
    "article": "2",
    "clause": "4",
    "point": null,
    "hierarchy_path": "Văn bản > Điều 2 > Khoản 4",
    "relation_summary": {
      "amends": [],
      "replaces": ["120768"],
      "based_on": ["70811", "15062"]
    },
    "source_updated_at": "2026-03-17T12:29:56",
    "crawled_at": "2026-06-10T12:03:49"
  }
}
```

Nguyên tắc:

- `chunk_id` phải ổn định, có thể tái tạo từ nguồn.
- `text` chứa đủ header để LLM hiểu ngữ cảnh khi một chunk đứng riêng.
- `citation` là chuỗi ngắn dùng trực tiếp trong câu trả lời.
- Hiệu lực đặt ở mức chunk để xử lý văn bản có hiệu lực một phần.
- Lưu quan hệ sửa đổi/thay thế/căn cứ để rerank ưu tiên văn bản hợp nhất hoặc còn hiệu lực.

