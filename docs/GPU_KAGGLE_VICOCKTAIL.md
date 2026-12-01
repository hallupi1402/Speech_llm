# Chạy ViCocktail H-MoE trên Kaggle

Repo đã có notebook chạy smoke train: [notebooks/kaggle_vicocktail_hmoe.ipynb](../notebooks/kaggle_vicocktail_hmoe.ipynb). Notebook clone code từ GitHub, lấy submodule, tải checkpoint AV1, dùng tokenizer ViCocktail và stream train data. Mặc định notebook chỉ chạy 5 bước trên một T4 để kiểm tra đường dữ liệu và train.

## Cách mở và chạy

1. Notebook dùng repo `https://github.com/hallupi1402/Speech_llm.git`, nhánh `exp/vi-moe`. Đảm bảo repo/nhánh đã được push và Kaggle có quyền đọc.
2. Mở Kaggle → **Code → New Notebook**. Trong notebook chọn **File → Import Notebook**, rồi chọn file `notebooks/kaggle_vicocktail_hmoe.ipynb` trên máy. Kaggle có hướng dẫn Notebook tại [Getting Started](https://www.kaggle.com/docs/notebooks).
3. Trong notebook, chọn **GPU T4 x2** và bật **Internet**.
4. Trong Kaggle **Add-ons → Secrets**, thêm secret `WANDB_API_KEY` từ tài khoản Weights & Biases. Không ghi API key vào notebook.
5. Chạy các cell lần lượt từ trên xuống. Notebook clone repo và submodule, đăng nhập W&B, tải checkpoint AV1 tiếng Việt (~1,68 GB), rồi stream dữ liệu train từ Hugging Face.
6. Smoke run bật H-MoE, đóng băng encoder, batch 1, và chạy 5 optimizer steps cùng validation nhỏ. W&B log train/eval loss, learning rate và step trong project `vicocktail-av1-hmoe`.
7. Để train một lượt qua split train, đổi `RUN_FULL_TRAINING = True` trong cell train rồi chạy cell đó lại. Cấu hình dùng batch 1, mở encoder, giữ 1.024 clip làm validation, LR `1e-4`, warmup 4.000 bước, lưu/eval mỗi 2.000 bước, tối đa 3 checkpoint.
8. Lưu output run thành Kaggle Dataset. Khi resume ở phiên mới, gắn Dataset đó làm Input và đặt `RESUME_OUTPUT_DIR` là thư mục chứa các `checkpoint-*`; notebook sẽ chép checkpoint vào `/kaggle/working` rồi tự resume. Lưu commit code và revision dataset/checkpoint để tái lập.

Notebook tách một validation nhỏ từ split `train` sau khi shuffle; không dùng chín split test để chọn checkpoint. Chạy evaluation trên chín điều kiện sau khi train để so WER. Split test đầy đủ chưa được nối vào evaluator của notebook.

W&B được bật bằng `--report_to wandb`; Trainer tự log loss train/eval, learning rate và step. WER và các loss CTC/Attention/router riêng chưa được nối thành metric W&B.

## Nếu notebook báo lỗi

- Clone lỗi: kiểm tra nhánh `exp/vi-moe` đã được push lên repo và notebook có Internet/quyền đọc.
- Không thấy tokenizer/submodule: xác nhận `git submodule update --init --recursive` chạy thành công.
- CUDA unavailable: bật GPU trong Notebook settings rồi restart session.
- Lỗi import/giải mã video: cell dependency cài TorchCodec theo phiên bản Torch có sẵn. Nếu Kaggle dùng bản Torch mới hơn bảng trong notebook, cập nhật phiên bản tương thích theo [bảng TorchCodec](https://github.com/meta-pytorch/torchcodec#compatibility-with-torch-versions).
- Lỗi tải dataset: xác nhận Internet đang bật. Loader dùng streaming Hugging Face WebDataset; schema được nhận dạng theo trường `video` và `label`.

## Artifact cục bộ cho lượt thử

- Checkpoint AV1 tiếng Việt tại `artifacts/av1/`, revision `b8a1fa5d6079701b3f8f791bfd601057fbd23de3`. File trọng số niêm yết 1.678.737.880 byte. `config.json` xác nhận 24 lớp encoder, 6 lớp decoder, `ddim=1024`, `dunits=3072` và `odim=2057`. Hai file tokenizer trong `references/viCocktail/` có 2.055 mục từ vựng, cộng blank và EOS theo `TextTransform` thành 2.057. [Checkpoint AV1](https://huggingface.co/nguyenvulebinh/AV-HuBERT-CTC-Attention-VI/tree/main) · [Tokenizer](https://github.com/nguyenvulebinh/viCocktail)
- `artifacts/vicocktail-smoke/train/` có 4 clip dài 2,24–3,64 giây. `artifacts/vicocktail-smoke/test_snr_n5_interferer_1/` có 2 clip dài 4,32 và 8,32 giây, dành cho kiểm tra giải mã. Hai `manifest.jsonl` ghi transcript, đường dẫn MP4 tương đối với `artifacts/vicocktail-smoke/`, mã mẫu, shard và revision dataset. Cả sáu clip được kiểm tra bằng `ffprobe` và có video 96×96, 25 fps cùng audio mono 16 kHz. [ViCocktail](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail)

Các file trong `artifacts/` được Git bỏ qua. Trên Kaggle, có thể lấy checkpoint và dữ liệu theo đúng revision hoặc gắn artifact đã chuẩn bị làm input riêng tư theo luồng ở trên.

## Ước lượng fine-tune

ViCocktail báo cáo AV1 dùng 269 giờ train gồm 194.073 clip. 114 GB là dung lượng kho công khai, gồm train và các split test. Paper không nêu thời gian train, loại GPU hoặc số epoch đủ để suy ra số giờ chạy được trên T4. [Paper ViCocktail](https://www.isca-archive.org/interspeech_2025/nguyen25d_interspeech.pdf) · [Dung lượng công khai](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail)

Với 6 lớp, thay 1 FFN bằng 8 expert cùng kích thước thêm khoảng 264,5 triệu tham số tính cả ba router tuyến tính không bias. Hai expert được chọn cho mỗi token. Dung lượng train còn phụ thuộc optimizer, số frame của microbatch và việc encoder có được đóng băng. Lượt đo đầu dùng một T4, FP16, microbatch 1 và encoder đóng băng. Đo số clip đã xử lý chia cho thời gian sau warmup, gồm cả thời gian đọc và xử lý dữ liệu.

| Tốc độ đo được | 5.000 clip | 194.073 clip, một epoch |
| --- | ---: | ---: |
| 2 clip/giây | 42 phút | 27,0 giờ |
| 4 clip/giây | 21 phút | 13,5 giờ |
| 8 clip/giây | 10 phút | 6,7 giờ |

Bảng là phép chia theo tốc độ giả định, chưa cộng thời gian eval và lưu checkpoint. Các mức trên cần đo lại nếu mở encoder hoặc chuyển sang hai GPU. Chưa chạy GPU trên Kaggle hay Modal.
