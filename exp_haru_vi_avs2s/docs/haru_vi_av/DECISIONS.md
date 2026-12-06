# Quyết định triển khai

| Quyết định | Căn cứ và bước kiểm tra |
| --- | --- |
| Dùng VIVOS test có transcript cho codec smoke | Đã xác nhận ngày 06/12/2026. Lấy tối đa 10 mẫu ban đầu theo vòng người nói, giữ split gốc. |
| So offline và streaming bằng raw latent mean | Cùng checkpoint, input đã pad, trạng thái mới cho từng clip và trim theo số sample gốc. Ghi sai số thật và nghe cả hai WAV. |
| Giữ đường realtime Haru gốc | Mốc đầu thêm probe và forward riêng. Điểm gắn AV khi tích hợp là raw latent người dùng trước `embed`. |
| Bản nháp trainer chỉ xác minh dịch khung | Thử parity trên checkpoint thật trước khi dùng loss. Chờ xác minh tham số hóa MeanFlow trước khi train audio head. |
| Tái sử dụng checkout và AV1 cục bộ | Kiểm tra CTC/attention decoder bằng tokenizer gốc. Dùng môi trường độc lập với Haru vì phiên bản Transformers khác nhau. |
| Chạy kiểm tra CPU trước | Job trả phí, tải corpus hoặc checkpoint lớn cần phê duyệt riêng. |
