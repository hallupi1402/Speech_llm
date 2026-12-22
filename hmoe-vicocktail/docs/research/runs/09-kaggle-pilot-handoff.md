# 09 · Handoff cho agent chạy Kaggle pilot E3

Tài liệu này dành cho coding agent nhận việc tiếp theo. Đọc theo thứ tự để giữ nguyên checkpoint và tránh tạo một phiên Kaggle chạy trùng.

## Mục tiêu chưa hoàn tất

Chạy đúng hai optimizer update của E3 trên **hai T4**. Resume từ checkpoint RunPod step 5.000 và dừng tại step 5.002. Thu bằng chứng rằng cả hai GPU thực sự tham gia, lấy peak VRAM riêng từng GPU, kiểm tra loss và xác minh checkpoint đầu ra có step 5.002.

Tính đến thời điểm handoff, notebook Kaggle đã được tạo thành version 2 tại [E3 pilot 5000–5002](https://www.kaggle.com/code/hypivepiu/e3-pilot-5000-5002?scriptVersionId=2). Job vẫn được báo là **QUEUED sau hơn 15 phút**. Chưa có log runtime, chưa biết rank/GPU, chưa có kết quả step 5.002 hay peak VRAM. Tạo version không chứng minh kernel đã bắt đầu chạy.

Người dùng đã cho phép upload checkpoint, code và HF cache lên **dataset Kaggle riêng tư** thuộc tài khoản `hypivepiu`. Không cần xin lại quyền đó. Không đổi visibility sang public.

## Trạng thái trên local

- Checkpoint gốc: `artifacts/runpod-handoff-2026-12-22/E3/latest.pt`, 7.700.090.821 bytes, step 5.000.
- `artifacts/runpod-handoff-2026-12-22/SHA256SUMS` đã được xác thực khi copy từ Pod. SHA-256 checkpoint là `292d4ff663f4ef357c820e4d712189aae4c12ed29521f99aff9ba3b246f6cf5e`.
- Handoff chứa metrics, log, fixed validation sample, code/config snapshot và HF cache. README trong chính handoff giải thích restore.
- Source tree hiện có DDP trong `src/vicocktail_mohave/train.py`. Kaggle bundle là `artifacts/kaggle-e3/kaggle-e3-code.tar.gz`.
- Launcher là `scripts/kaggle_e3.sh`. Notebook local là `scripts/kaggle_e3.ipynb`.
- Version 2 trên Kaggle đã được chỉnh để đọc private datasets và log VRAM từng GPU. Không mặc định version 2 giống file local. Lấy notebook/output thật bằng MCP trước khi quyết định sửa hay push version mới.

## Đọc project trước khi gọi Kaggle

1. Đọc `docs/research/README.md` để định vị toàn bộ context.
2. Đọc `docs/research/runs/06-ket-qua.md`, `07-resume.md`, `08-gpu.md`.
3. Đọc file này.
4. Kiểm tra `scripts/kaggle_e3.ipynb`, `scripts/kaggle_e3.sh` và `src/vicocktail_mohave/train.py`, nhất là DDP init, RankRows, `DistributedLoss`, checkpoint save/restore, `stop_at_step`, `latest_only`, `skip_final_validation`.
5. Xác nhận MCP Kaggle toolset hiện hành rồi dùng các tool để đọc metadata, status, logs và output của notebook version 2.

## Tiến hành theo trạng thái thực tế

### Nếu version 2 vẫn queued

Lấy status mới và xem Kaggle có output/log nào không. Đừng push notebook version 3 khi version 2 còn QUEUED. Tiếp tục theo dõi cùng kernel, vì version mới có thể tạo một run khác và làm khó biết job nào đang sử dụng quota. Nếu Kaggle báo run đã lỗi hoặc bị hủy, lấy lỗi đầy đủ và xử lý nguyên nhân đó trước khi chạy lại.

### Nếu version 2 đang chạy

Đọc log từ đầu tới cuối và lưu lại output/metadata. Xác nhận theo bằng chứng:

- Kaggle runtime liệt kê đúng 2 Tesla T4.
- `torch.cuda.device_count()` bằng 2 và NCCL available.
- Trainer in `rank=0 device=cuda:0` và `rank=1 device=cuda:1`.
- Metric cuối có step 5.002 và hai phần tử `peak_reserved_mib_by_rank`.
- Checkpoint `/kaggle/working/runs/E3/latest.pt` có thật, lớn hơn 0 byte và kiểm tra được state `step == 5002`.
- Trainer exit code thành công, không OOM, không treo ở collective, không báo DDP reducer error.
- Lưu cả log, metrics, checkpoint, SHA256SUMS và notebook output của version đã chạy.

Chỉ nhìn `nvidia-smi -L` hoặc thấy hai GPU được cấp không đủ chứng minh hai GPU đã train. Hai rank và telemetry từng rank phải khớp.

### Nếu version 2 xong nhưng không có kết quả cần thiết

Lưu trước log và output lỗi. Đối chiếu version 2 với source local rồi sửa nguyên nhân. Nếu cần push version mới, đặt tên version rõ ràng như `e3-pilot-5000-5002-v3`, giữ notebook private, giữ `STOP_STEP=5002`, `MODE=pilot`, `batch_size=1`, `gradient_accumulation_steps=32`, `--latest-only`, và input private. Khởi chạy đúng một run mới.

## Các giới hạn code hiện tại cần kiểm tra

- Distributed mode cố ý dừng ở bước 90.000, trước mở encoder. Pilot 5.000–5.002 nằm trong pha encoder freeze.
- Checkpoint 5.000 được tạo khi chạy một GPU. Restore sang hai rank bắt đầu lại train stream. Checkpoint về sau lưu `rank_states` riêng cho từng rank.
- Save chỉ do rank 0 thực hiện. Các rank cần đồng bộ trước và sau save.
- DDP loss wrapper gom scalar loss để reducer theo dõi parameters. H-MoE có sparse expert branches, nên đặc biệt xem lỗi reducer và `find_unused_parameters` trong pilot.
- `RankRows` làm hai process đọc cùng stream gốc theo cặp rồi lấy một hàng khác nhau. Điều này tránh trùng hàng giữa hai rank trong mỗi cặp nhưng có thể nhân đôi lượng đọc dữ liệu CPU/network. Hai GPU có thể chờ loader.
- `--skip-final-validation` chỉ bỏ eval sau mốc dừng. Pilot cần hoàn tất nhanh và kiểm tra train/restore. WER step 5.002 không nằm trong yêu cầu pilot.
- `latest.pt` mới nhất cần được copy ra Kaggle notebook output/private dataset trước khi phiên mất. Bản RunPod gốc và local 5.000 phải giữ nguyên.

## Báo cáo cuối cần có

Nêu trạng thái Kaggle chính xác, notebook/version ID, thời điểm run bắt đầu/kết thúc, exit code, rank/GPU mapping, step cuối, loss step 5.002, peak reserved VRAM của GPU 0 và GPU 1, checkpoint size/step/hash, đường dẫn tới logs và output. Nếu chưa chạy, ghi rõ trạng thái QUEUED hoặc lỗi nguyên văn, không báo pilot thành công.

## Thông tin không có trong bản handoff local

MCP Kaggle hiện đã connected với 76 tools trong phiên Codex của người dùng. Phiên coding agent mới có thể không tự kế thừa session/tool auth. Nếu Kaggle tools không xuất hiện, dừng trước khi đụng notebook, kiểm tra MCP server `kaggle` và account `hypivepiu`. OAuth từng lỗi với client ID `codex`; người dùng cấu hình bearer-token env để kết nối. Không yêu cầu token trong chat và không ghi token vào notebook, log hoặc file project.

Tên/slug chính xác của hai private datasets chưa được ghi vào repo. Lấy từ notebook version 2 hoặc dataset listing bằng MCP, không đoán từ các path mẫu trong notebook local.
