# 07 · Bàn giao và resume

Giữ nguyên [bản gốc](../../../artifacts/runpod-handoff-2026-12-22/) đã đối chiếu SHA-256 với Pod. Làm việc trên bản sao.

| File | Vai trò |
|---|---|
| E3/latest.pt | 7.700.090.821 byte, mốc 5.000. Model, Adam, scheduler, AMP scaler, RNG, trạng thái stream, config, step, best WER và bộ đếm frame |
| E3/metrics.jsonl, train.log | Lịch sử RunPod. Giữ log Modal cho các bước đầu |
| E3/validation_samples/ | Manifest và dự đoán 4.000 |
| runpod-E3-step5000-code.tar.gz | Source, cấu hình, upstream, tokenizer và lockfile |
| runpod-E3-step5000-hf-cache.tar.gz | Giảm tải lại encoder. Dataset streaming vẫn cần mạng |
| SHA256SUMS | Kiểm tra sau khi chuyển máy |

Bộ này không có best.pt. latest dùng để tiếp tục, chưa được chọn theo WER. [Restore](../../../src/vicocktail_mohave/train.py#L92) nạp model strict. Chỉ mở checkpoint tin cậy vì torch.load dùng weights_only=False.

## Ví dụ tiếp tục tới 5.500

Giả sử đã chuyển bộ bàn giao vào /workspace/handoff trên máy mới có uv, CUDA và đủ VRAM. Chạy trong bash. Snapshot cũ cần cài thêm six.

~~~bash
set -e
cd /workspace/handoff
sha256sum -c SHA256SUMS
tar -xzf runpod-E3-step5000-code.tar.gz -C /workspace
tar -xzf runpod-E3-step5000-hf-cache.tar.gz -C /workspace
mkdir -p /workspace/runs
test ! -e /workspace/runs/E3
cp -a E3 /workspace/runs/
cd /workspace/hmoe-vicocktail
uv sync --frozen --python 3.12
uv pip install --python .venv/bin/python six
unset HF_HUB_ENABLE_HF_TRANSFER
export HF_HOME=/workspace/hf-cache
export PYTHONPATH="$PWD/references/AVSRCocktail:$PWD/src"
.venv/bin/python -u -m vicocktail_mohave.train --experiment E3 --run-dir /workspace/runs --resume --stop-at-step 5500 --batch-size 4 --gradient-accumulation-steps 16
~~~

--stop-at-step là mốc tuyệt đối, giữ lịch LR 120K và kích hoạt validation cuối phiên. --max-steps thay cả lịch LR. Không reset optimizer khi tiếp tục cùng thí nghiệm.

Lần chuyển Modal sang RunPod dùng --reset-data-on-resume. Ví dụ trên ưu tiên khôi phục con trỏ stream. Buffer shuffle được nạp lại nên thứ tự mẫu có thể đổi. Chỉ thêm cờ reset dữ liệu khi chấp nhận đọc lại từ đầu.

Kiểm tra log restore, step tăng từ 5.000 và LR tiếp tục theo scheduler. Chờ ghi xong latest.pt kể cả lần ghi sau eval. Chép checkpoint, log, manifest và snapshot về nơi độc lập. Tạo checksum mới và đối chiếu ở máy nhận trước khi dừng Pod. Dừng Python vẫn để GPU được cấp phát. Tránh Terminate khi chỉ còn bản dữ liệu trên Pod.
