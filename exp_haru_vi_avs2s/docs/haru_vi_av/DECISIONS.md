# Quyết định triển khai

| Quyết định | Căn cứ và bước kiểm tra |
| --- | --- |
| Dùng VIVOS test có transcript cho codec smoke | Đã xác nhận ngày 06/12/2026. Lấy tối đa 10 mẫu ban đầu theo vòng người nói, giữ split gốc. |
| So offline và streaming bằng raw latent mean | Cùng checkpoint, input đã pad, trạng thái mới cho từng clip và trim theo số sample gốc. Ghi sai số thật và nghe cả hai WAV. |
| Giữ đường realtime Haru gốc | Mốc đầu thêm probe và forward riêng. Điểm gắn AV khi tích hợp là raw latent người dùng trước `embed`. |
| Bản nháp trainer chỉ xác minh dịch khung | Thử parity trên checkpoint thật trước khi dùng loss. Chờ xác minh tham số hóa MeanFlow trước khi train audio head. |
| Tái sử dụng checkout và AV1 cục bộ | Kiểm tra CTC/attention decoder bằng tokenizer gốc. Dùng môi trường độc lập với Haru vì phiên bản Transformers khác nhau. |
| Chạy kiểm tra CPU trước | Job trả phí, tải corpus hoặc checkpoint lớn cần phê duyệt riêng. |
| Lượt train đầu là smoke test B1 trên QA tổng hợp | Đã chốt một job L4, ngân sách tối đa 1 USD, timeout 600 giây. Kiểm tra parity trước, rồi đúng một bước Text CE cho toàn bộ `user_audio_proj` nếu đạt. |
| Ngưỡng B1 cho pilot BF16 | Trên cùng prompt và các stream cố định, yêu cầu relative RMS của hidden và logits tại vị trí có nhãn đều ≤ 0,08, cosine nhỏ nhất theo khung ≥ 0,99. Ghi top-1 agreement để xem chênh do xếp hạng. Đây là ngưỡng kiểm tra kỹ thuật của pilot. |
