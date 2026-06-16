# Chiến Lược Dữ Liệu Cho Chủ Đề SME

Ưu tiên nguồn chính thống, còn hiệu lực:

1. `vbpl.vn`: văn bản pháp luật, metadata hiệu lực, quan hệ sửa đổi/thay thế.
2. `thuvienphapluat.vn`: dùng để đối soát, không nên là nguồn duy nhất nếu thiếu bản chính thức.
3. Cổng Bộ/Kế hoạch và Đầu tư, Tài chính, Lao động, Bảo hiểm xã hội, Thuế, Hải quan.
4. Công báo hoặc cổng Chính phủ khi cần xác minh văn bản gốc.

Nhóm chủ đề nên crawl trước:

- Luật Doanh nghiệp, đăng ký kinh doanh, hộ kinh doanh.
- Luật Hỗ trợ doanh nghiệp nhỏ và vừa, nghị định/thông tư hướng dẫn.
- Thuế GTGT, TNDN, TNCN, quản lý thuế, hóa đơn điện tử.
- Kế toán, báo cáo tài chính, chuẩn mực/chế độ kế toán SME.
- Lao động, BHXH, công đoàn, an toàn lao động.
- Đấu thầu, hỗ trợ đổi mới sáng tạo, quỹ phát triển SME, tín dụng/bảo lãnh.
- Sở hữu trí tuệ, thương mại điện tử, bảo vệ người tiêu dùng, dữ liệu cá nhân.
- Hải quan, xuất nhập khẩu, xuất xứ hàng hóa nếu câu hỏi liên quan sản xuất/thương mại.

Chiến thuật mở rộng:

- Bắt đầu từ 2.000 câu hỏi mẫu để trích keyword và mapping chủ đề.
- Với mỗi câu hỏi, truy vấn BM25 vào catalog tên văn bản để lấy danh sách văn bản ứng viên.
- Crawl văn bản gốc + văn bản sửa đổi/thay thế + văn bản được dẫn chiếu trong phần căn cứ.
- Loại trừ văn bản hết hiệu lực trừ khi nó được hỏi về giai đoạn lịch sử.

