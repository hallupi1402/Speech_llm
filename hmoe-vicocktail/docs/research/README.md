# E3 · Chuyển H-MoE sang nhận dạng tiếng Việt

Mục tiêu là chép lời người xuất hiện trong video khi âm thanh có thể lẫn người khác. Dự án dùng dữ liệu, tokenizer và benchmark ViCocktail, thay FFN trong decoder bằng H-MoE theo MoHAVE. Trọng tâm hiện tại là E3.

**Mốc bàn giao** — E3 đã lưu đến bước 5.000/120.000, vẫn đóng băng encoder. Validation gần nhất ở bước 4.000 có WER 118,19%. Chưa có điểm test cuối. Muốn chạy tiếp, đọc mục 07 trước.

| Chủ đề | Câu hỏi chính |
|---|---|
| [01 · Thiết kế nghiên cứu](01-thiet-ke.md) | Phần nào kế thừa, phần nào tự làm, E3 chứng minh được gì? |
| [02 · Dữ liệu](pipeline/02-du-lieu.md) | Một MP4 và transcript trở thành batch thế nào? |
| [03 · Kiến trúc](pipeline/03-kien-truc.md) | Nạp trọng số nào, router chọn expert ra sao? |
| [04 · Loss và lịch train](pipeline/04-huan-luyen.md) | 64 câu tạo một update thế nào, đọc log nào? |
| [05 · Đánh giá](pipeline/05-danh-gia.md) | Beam search, WER, EOS và chín tập test hoạt động ra sao? |
| [06 · Nhật ký E3](runs/06-ket-qua.md) | Modal và RunPod đã chạy đến đâu, lỗi nào quan sát được? |
| [07 · Checkpoint](runs/07-resume.md) | Cần giữ gì, tiếp tục thế nào, khi nào được tắt máy? |
| [08 · Compute](runs/08-gpu.md) | Chuyển sang Kaggle cần đo và sửa gì? |
| [09 · Kaggle pilot handoff](runs/09-kaggle-pilot-handoff.md) | Agent tiếp theo cần đọc gì và kiểm tra version 2 tới step 5.002 thế nào? |

Đọc [proposal](../Vietnamese_MoHAVE_Proposal.md) để hiểu ý tưởng ban đầu, [thiết kế code](../CODEBASE_DESIGN.md) để tra module và [config](../../configs/experiments.yaml) để xem giá trị đang dùng. Khi tái hiện một lần chạy cũ, ưu tiên snapshot đi kèm checkpoint. Các đường dẫn artifacts bên dưới trỏ tới dữ liệu local, có thể thiếu trên máy mới.
