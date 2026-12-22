# 08 · Tài nguyên và kế hoạch Kaggle

RunPod A40 chạy 3.000 → 5.000 trong khoảng 10 giờ, trung bình 18 giây/update tính cả chuẩn bị và validation. Một số lần nvidia-smi báo 16.499 MiB đang dùng. Đây là số tại thời điểm quan sát, chưa phải peak. GPU có lúc rảnh khi CPU bận. Cần đo thời gian xử lý clip trước khi kết luận điểm nghẽn.

| Phương án | GPU dùng | Batch/GPU | Accumulation | Câu/update | Trạng thái |
|---|---:|---:|---:|---:|---|
| RunPod A40 | 1 | 4 | 16 | 64 | Đã chạy khi đóng băng encoder |
| Kaggle T4 | 1 | 1 | 64 | 64 | Đề xuất pilot |
| Kaggle T4 ×2 | 2 | 1 | 32 | 64 | Đã thêm DDP, chờ pilot |

[Trainer](../../../src/vicocktail_mohave/train.py#L195) đưa model lên một thiết bị. DDP thường tạo một bản model trên mỗi GPU nên từng T4 phải chứa được phần trạng thái và activation của mình. Cần chia stream không trùng, đồng bộ gradient và số token, quản lý RNG và con trỏ từng tiến trình, dành việc ghi checkpoint cho rank 0. Hai trainer độc lập có thể ghi đè kết quả.

## Pilot đề xuất

1. Đo một T4 trong thư mục riêng khi đóng băng và mở encoder. Với profile-only mặc định, trainer mở encoder sau bước đầu. Cần điều chỉnh profiler để đo riêng nhiều bước đóng băng.
2. Ghi peak allocated/reserved, thời gian dữ liệu, thời gian toàn update, frame/update và RAM hệ thống. Profile rút gọn buffer và bỏ pool nhiễu. Đo thêm đoạn resume ngắn trên bản sao.
3. Với checkpoint 7,7 GB, latest + best + file tạm có thể đạt 23,1 GB, vượt mức 20 GB của /kaggle/working. Đặt cache ngoài output và bố trí chỗ lưu best riêng trước khi chạy dài.
4. Chọn mốc dừng có thời gian dự phòng cho eval và xuất file. Lưu mỗi 500 bước chỉ giúp phục hồi nếu checkpoint còn truy cập được sau phiên.

Xem [giới hạn notebook](https://www.kaggle.com/docs/notebooks) và [quota GPU](https://www.kaggle.com/docs/efficient-gpu-usage). Chưa có số đo T4 cho checkpoint 5.000.

## Chạy E3 trên Kaggle

Import [notebook Kaggle](../../../scripts/kaggle_e3.ipynb), chọn **Settings → Accelerator → GPU T4 ×2** và bật **Internet** để cài dependencies và stream ViCocktail. Tạo hai input riêng tư rồi gắn qua **Add Input**. Input code chứa [kaggle-e3-code.tar.gz](../../../artifacts/kaggle-e3/kaggle-e3-code.tar.gz). Input checkpoint giữ cấu trúc E3/latest.pt, E3/metrics.jsonl và E3/validation_samples/ từ bộ bàn giao step 5.000. Có thể đặt archive HF cache ở cùng cấp E3. Sao chép đúng đường dẫn hiển thị trong panel Input vào CODE_ARCHIVE và CHECKPOINT_INPUT.

Để mặc định STOP_STEP = 5002 và MODE = "pilot" cho lần đầu. Notebook chạy hai update thực, giữ augmentation và đầy đủ Adam state. Log cần có rank 0 trên cuda:0, rank 1 trên cuda:1, step 5002 và hai giá trị peak_reserved_mib_by_rank. Hai update giúp kiểm tra restore và ghi checkpoint. Cần quan sát thêm nhiều batch có clip dài để đánh giá dư địa VRAM.

[Launcher](../../../scripts/kaggle_e3.sh) gọi torch.distributed.run với --standalone --nproc-per-node=2. Batch mỗi T4 là 1, accumulation 32 và AMP FP16. Effective batch danh nghĩa là 64. Gradient CE dùng tổng số token của cả hai rank để chuẩn hóa. Loss router vẫn được tính trong từng microbatch nên đổi batch vật lý có thể đổi gradient. Hai worker đọc cùng thứ tự stream rồi lấy mỗi worker một mẫu khác nhau trong từng cặp. Cách này giữ được validation split và tránh trùng mẫu giữa hai rank trong cùng lượt. Nó vẫn đọc hàng từ cùng nguồn ở cả hai worker nên tốc độ không nhất thiết tăng gấp đôi.

Lần chuyển từ checkpoint RunPod một GPU sẽ bắt đầu lại iterator dữ liệu. Model, optimizer, scheduler và scaler tiếp tục từ checkpoint. Checkpoint Kaggle lưu thêm trạng thái stream và RNG của từng rank để dùng cho phiên hai GPU kế tiếp. Shuffle buffer được nạp lại khi resume.

Sau pilot, dùng **Save Version → Save & Run All** để tạo output có thể gắn sang phiên tiếp theo. Khi dùng output của phiên trước, đặt CHECKPOINT_INPUT tới thư mục runs chứa E3/. Đặt MODE = "train" và chọn STOP_STEP theo tốc độ đo được. Ví dụ 5.100 nếu đủ thời gian cho toàn bộ update và validation cuối phiên. Không giảm max_steps để dừng phiên vì giá trị 120.000 còn dùng cho lịch LR. Launcher chỉ lưu latest.pt nên cần giữ lại output của phiên trước nếu muốn quay lại checkpoint đó. Giới hạn hiện hành xem [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks). Cách khởi chạy xem [PyTorch torchrun](https://docs.pytorch.org/docs/main/elastic/run.html).

DDP hiện hỗ trợ giai đoạn encoder đóng băng, tới step 90.000. Việc mở encoder cần triển khai và đo VRAM riêng. Mỗi T4 vẫn phải chứa một bản model và trạng thái optimizer.
