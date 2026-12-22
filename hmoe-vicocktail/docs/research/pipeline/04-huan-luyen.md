# 04 · Một bước cập nhật E3

Đi từ main trong [train.py](../../../src/vicocktail_mohave/train.py#L445) tới train, đọc [config](../../../configs/experiments.yaml), khởi tạo tokenizer, model, hai nhóm tham số Adam, scheduler, loader và AMP scaler. Nếu có --resume, trainer khôi phục trước khi vào vòng lặp.

| Khoảng update | Tham số học | LR cơ sở |
|---|---|---|
| 1–90.000 | Decoder H-MoE và tham số ngoài encoder | 1e-4 |
| 90.001–120.000 | Thêm toàn bộ encoder | Encoder 1e-5, nhóm còn lại 1e-4 |

Warmup 4.000 bước rồi decay đa thức mũ 0,9. Đây là fine-tuning theo giai đoạn, không dùng LoRA. Tại checkpoint 5.000 còn 85.000 update theo lịch trước khi mở encoder.

## Vì sao 4 × 16

[Vòng train](../../../src/vicocktail_mohave/train.py#L289) gom 16 microbatch, mỗi microbatch thường có 4 câu. Mỗi lượt tính forward với autocast FP16 rồi backward. Sau 16 lượt, trainer unscale, clip gradient norm ở 1, cập nhật Adam và scaler, xóa gradient và tiến scheduler. Bộ đếm step tăng mỗi vòng, kể cả nếu scaler bỏ qua update do overflow.

64 câu là kích thước danh nghĩa. Muốn so lượng dữ liệu với mục tiêu 8.000 frame/update, dùng train/av_frames_seen chia cho số bước được đếm. Nếu mỗi câu 5 giây ở 25 fps thì 64 × 5 × 25 = 8.000. Độ dài thật thay đổi và dữ liệu có thể lặp sau resume.

## Loss và cách đọc log

[compose_training_loss](../../../src/vicocktail_mohave/model.py#L33) tính cho từng microbatch

~~~text
L = CE + 0.01 × balance + 0.01 × bias + 0.001 × z
~~~

- CE dự đoán token tiếp theo với tiền tố đúng, tính cả EOS và bỏ padding. Không có CTC hay label smoothing.
- Balance khuyến khích chia tải giữa các expert trong từng nhóm. Bias khuyến khích ưu tiên nhóm tương ứng trên câu chỉ có một modality. Nếu microbatch thiếu loại câu đó, thành phần tương ứng bằng 0.
- Z kiểm soát độ lớn logits router. E3 lấy trung bình loss phụ qua các lớp. Xem [đối chiếu công thức](../../MOHAVE_LOSS_IMPLEMENTATION.md) để phân biệt lựa chọn triển khai và mô tả paper.

**train_loss** cộng CE của từng microbatch theo tỷ trọng token hợp lệ trong cả update, rồi cộng trung bình loss phụ. **train/loss_total** là trung bình đều của tổng loss từng microbatch. Hai giá trị có thể lệch khi câu dài ngắn khác nhau. **token_nll_per_token** chỉ theo dõi phần dự đoán token. Log thường ghi mỗi 25 bước và mô tả update tại mốc đó, không lấy trung bình 25 bước.

Giảm batch và tăng accumulation giữ số câu danh nghĩa, nhưng có thể đổi thống kê router và loss phụ vì chúng được tính trước khi cộng gradient.
