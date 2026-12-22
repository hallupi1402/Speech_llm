# 06 · Nhật ký E3 tới bước 5.000

Nguồn là [metrics Modal](../../../artifacts/modal-handoff-2026-12-19/E3/metrics.jsonl) và [metrics RunPod](../../../artifacts/runpod-handoff-2026-12-22/E3/metrics.jsonl). RunPod khôi phục checkpoint 3.000, khởi động lại luồng dữ liệu và ghi train từ 3.025. Bảng chỉ dùng hai lần bàn giao này, tách khỏi các pilot và thí nghiệm cũ.

| Nền tảng | Step | train_loss | WER validation |
|---|---:|---:|---:|
| Modal | 500 | 5.842 | — |
| Modal | 1000 | 4.913 | — |
| Modal | 1500 | 4.569 | — |
| Modal | 2000 | 4.343 | 118.09% |
| Modal | 2500 | 4.338 | 133.12% |
| Modal | 2700 | 4.441 | 106.26% |
| Modal | 3000 | 4.288 | 161.32% |
| RunPod | 3500 | 4.217 | — |
| RunPod | 4000 | 3.904 | 118.19% |
| RunPod | 4500 | 3.830 | — |
| RunPod | 5000 | 3.770 | — |

Dấu — nghĩa là thiếu trường tương ứng. Không xếp hạng checkpoint khi chưa xác nhận cùng số mẫu và điều kiện giải mã. Ở 5.000, token NLL là 3,742. Bộ đếm 40.036.552 frame tương ứng 8.007 frame/update, khoảng 320 giây ở 25 fps. Đây là lượng đã xử lý, có thể lặp sau resume.

**Đính chính** — Lệnh RunPod không đặt --stop-at-step 5000. Theo lịch 2.000, sau 4.000 lần eval kế tiếp là 6.000. Trainer được dừng thủ công sau khi lưu checkpoint 5.000. Không có bằng chứng validation 5.000 đã bắt đầu như ghi trong README bàn giao cũ.

## 20 câu cố định

Cả năm file [Modal](../../../artifacts/modal-handoff-2026-12-19/E3/validation_samples/) và [RunPod](../../../artifacts/runpod-handoff-2026-12-22/E3/validation_samples/step_004000.jsonl) có cùng thứ tự và cùng 20 cặp sample_id, ref. Việc khớp nhãn với nội dung MP4 vẫn cần nghe từng clip.

| Step | Tổng từ ref | Tổng từ hyp | Câu hyp dài hơn ref |
|---:|---:|---:|---:|
| 2000 | 342 | 375 | 6/20 |
| 2500 | 342 | 494 | 11/20 |
| 2700 | 342 | 299 | 3/20 |
| 3000 | 342 | 621 | 11/20 |
| 4000 | 342 | 408 | 6/20 |

Ở bước 4.000, mẫu hCHejT3zeSs_00048_000000_17_-1.00 có 22 từ chuẩn và 29 từ dự đoán. Hyp lặp “các bạn có một cái điều mà”. Chỉ 6 câu dài hơn ref nhưng tổng số từ vẫn tăng 66. Độ dài tổng không đo được số lỗi thay từ.

Loss giảm khi biết tiền tố đúng. WER dao động khi decoder dùng từ vừa sinh. Chưa thể quy toàn bộ lỗi cho EOS hay kết luận video không hữu ích. Ưu tiên [đo EOS](../pipeline/05-danh-gia.md) và tách lỗi chèn, xóa, thay trên cùng validation trước khi sửa model.
