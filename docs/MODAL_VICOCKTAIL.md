# Luồng train ViCocktail H-MoE trên Modal

`scripts/modal_train.py` chạy code train hiện có trong một container Modal có GPU T4. Đây là run mới, không đọc checkpoint Kaggle.

## Luồng model và dữ liệu

```text
AV1 tiếng Việt đã train
  → thay FFN của 6 lớp Attention Decoder bằng H-MoE, khởi tạo expert/router mới
  → stream ViCocktail train, giữ 1.024 mẫu làm validation
  → stage decoder: 19.305 bước, encoder và CTC đóng băng
  → stage full: lấy final của stage decoder, mở toàn mô hình, thêm 173.744 bước
  → (bước riêng) chấm WER trên 9 split test
```

Stage 1 bắt đầu từ checkpoint AV1 tại revision đã ghim. Trọng số chung của AV1 được nạp; riêng FFN cũ được thay bằng expert/router H-MoE mới. Lượt đầu không bật resume. `--resume` chỉ dành cho lần chạy tiếp theo trên checkpoint do chính Modal đã lưu.

## Nơi lưu và log

Volume `vicocktail-hmoe-modal` giữ checkpoint qua các lần chạy:

- `/persistent/av1-checkpoint/`: checkpoint AV1 tải từ Hugging Face.
- `/persistent/hf-cache/`: cache tải model/dataset.
- `/persistent/runs/fresh-av1-hmoe/checkpoints/hmoe-decoder/`: checkpoint Trainer mỗi 2.000 bước và thư mục `final/` khi stage 1 hoàn tất.
- `/persistent/runs/fresh-av1-hmoe/checkpoints/hmoe-full/`: checkpoint và `final/` của stage 2.

Modal hiển thị stdout và log lỗi của tiến trình. Stage 1 ghi train loss, learning rate và `eval_wer` vào W&B project `vicocktail-av1-hmoe-modal`.

## Bước 1: baseline chép lời

1. Cài Modal CLI và đăng nhập.
2. Từ thư mục gốc repo, chạy `modal run scripts/modal_train.py --action baseline --clips-per-split 2`.
3. Lần đầu Modal tải AV1 vào Volume. Sau đó nó stream 2 clip sạch và 2 clip có người nói chen qua GPU T4.
4. Đọc các dòng `Chuẩn` và `Dự đoán` trong output. Đây là inference, không cần W&B Secret và không cập nhật trọng số.

## Bước 2: H-MoE smoke check

Sau khi baseline chạy được, chạy `modal run scripts/modal_train.py --action smoke`. Lượt này lấy 5 batch từ ViCocktail train, dùng thứ tự modality AV → audio-only → video-only, đóng băng encoder và không chạy validation.

Smoke check dùng FP32 để kiểm tra gradient mà không có hệ số scale của FP16. Nếu lượt trước dừng trước bước 5, chạy lại với tên mới, ví dụ `modal run scripts/modal_train.py --action smoke --run-name hmoe-smoke-fp32`. Dùng cùng tên run khi kiểm tra resume.

Mỗi batch in loss tổng, CTC, Attention, ba loss router, số token được giao cho từng expert ở mỗi layer và gradient. Lượt chạy dừng với lỗi nếu loss/gradient không hữu hạn, router hoặc expert được chọn không có gradient, một token không đi đúng một expert mỗi nhóm, hoặc encoder thay đổi. Nếu đạt, checkpoint Trainer hoàn chỉnh tại bước 5 được lưu ở `/persistent/runs/hmoe-smoke/checkpoints/hmoe-smoke/checkpoint-5`.

Smoke check này chưa thử mở lại checkpoint và chưa chạy giải mã. Để kiểm tra resume từ bước 5, chạy cùng run với tổng cộng 10 bước: `modal run scripts/modal_train.py --action smoke --steps 10 --resume`. Lệnh giữ optimizer và scheduler từ checkpoint, chạy tiếp đến bước 10 rồi kiểm tra checkpoint mới.

Lượt resume xác nhận optimizer/scheduler và train state được khôi phục; nó chưa giải mã clip từ checkpoint H-MoE. Chưa chạy train dài cho tới khi có bước giải mã này.

## Kiểm tra stage decoder qua warmup

```bash
modal run --detach scripts/modal_train.py --action pilot --benchmark-model ffn
modal run --detach scripts/modal_train.py --action pilot --benchmark-model hmoe
```

Mỗi job dùng T4, batch 2, FP16 và scale ban đầu 1.024. Lịch LR giữ 4.000 bước warmup và mốc tổng 19.305 của stage decoder. Trainer dừng ở bước 4.400 theo mặc định. H-MoE dùng lịch bỏ modality của lượt train thật. Dòng `[PILOT]` ghi LR, VRAM và số lần optimizer bỏ qua cập nhật. Hai dòng `[PILOT_WER]` đo WER AV trên cùng 32 clip validation trước và sau train. Job pilot không lưu checkpoint train.

## Stage 1 sau khi duyệt

```bash
modal deploy scripts/modal_train.py
modal run scripts/modal_train.py --action train --stage decoder --decoder-model hmoe
modal run scripts/modal_train.py --action train --stage decoder --decoder-model ffn
```

`modal deploy` tạo app bền vững; lệnh `train` gửi job nền tới app đó và in `call_id`. Việc đóng terminal hoặc khởi động lại máy theo dõi không hủy job. Xem log bằng `modal app logs vicocktail-hmoe --follow`.

Mỗi lượt bắt đầu từ AV1, dùng T4, FP16 với scale ban đầu 1.024, batch 2, tích lũy 1, 19.305 bước, 4.000 bước warmup và LR đỉnh `1e-4`. Encoder và CTC đóng băng. Như trong pilot, H-MoE lấy mẫu bỏ audio/video, còn FFN dùng đủ AV. Hai lệnh cần Secret `wandb` chứa `WANDB_API_KEY`.

Mỗi 2.000 bước và ở bước cuối, Trainer giải mã cùng 32 clip AV lấy từ 1.024 mẫu validation đã giữ riêng. `[STAGE1_WER]` ghi WER dạng tỷ lệ, ví dụ `0.02` là 2%. Trainer giữ tối đa 3 checkpoint, gồm mốc WER thấp nhất và mốc mới nhất. Modal báo `[STAGE1_VOLUME_COMMITTED]` sau khi commit checkpoint. `[STAGE1_BEST]` ghi mốc được chọn để xuất vào `final/`.

FFN lưu tại `/persistent/runs/fresh-av1-ffn/checkpoints/ffn-decoder/`. H-MoE lưu tại `/persistent/runs/fresh-av1-hmoe/checkpoints/hmoe-decoder/`. Khi job đã dừng, thêm `--resume` vào lệnh gốc để tiếp tục từ checkpoint mới nhất của đúng run. Giữ nguyên tên run, decoder và tổng số bước. Đợi job cũ dừng trước khi resume.

Stage full cần đo VRAM riêng và xem lại offset dữ liệu sau khi stage 1 nâng batch lên 2.
