# Haru-VI-AV · tiến độ

Ngày 06/12/2026, phạm vi đã chốt là đợt đầu theo mục 12, dùng VIVOS có transcript và kiểm tra trên CPU trước. Repo đã có Modal wrapper và pilot codec/text. Realtime dùng `modal_realtime.py`, offline dùng `research/modal_inference.py`, cache Modal tên `haru-4b-hf-cache`. Xem [kiến trúc](ARCHITECTURE.md), [quyết định](DECISIONS.md), [manifest và phiên bản](DATA.md) và [sổ thí nghiệm](EXPERIMENTS.md).

| Mốc | Kết quả |
| --- | --- |
| M0 audit | Đã truy vết PCM → VibeVoice → embedding ba stream → Qwen → text/MeanFlow → PCM và feedback. Đã xác định pin code, model và tài liệu upstream. Replay nay giữ model frame 0, gửi cả user frame cuối và ghi token, seed, p95 bước. Chưa chạy lại baseline English/VI. |
| M1 codec smoke | CLI local và adapter Modal chạy chung module codec. L4 đã tái tạo một WAV QA tổng hợp với snapshot đã ghim. VIVOS chính thức chưa tải thành công do Zenodo trả HTTP 504. Chưa chấm gate M1. |
| A0 AV1 | `research/av1_smoke.py` đọc header thành công. Đã thử chạy clip CPU, dừng tại import `transformers`. Chưa đo shape, tốc độ, WER và peak memory encoder. |
| B1 smoke test | L4 đối chứng FP32 đạt parity và chạy một bước SGD Text CE trên `user_audio_proj`. File projector đã nạp lại và tái lập loss. BF16 vẫn trượt parity ở cấu hình đã thử. |

## Chạy lại kiểm tra CPU

```bash
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -f 'wall=%es peak_rss=%M KiB' \
  python3 -m unittest discover -s tests -v
python3 research/av1_smoke.py --checkpoint ../Vietnamese-MoHAVE/artifacts/av1
```

## Lượt nhỏ nhất với trọng số thật

### Codec

Dùng môi trường Haru riêng, cài từ commit ở DATA.md và lưu `python -m pip freeze` cùng artifact. Với VIVOS đã giải nén và checkpoint đã cache, các lệnh sau kiểm tra một clip trước khi tăng lên 10. `--dry-run` xác thực manifest và đường dẫn audio mà không nạp model.

```bash
mkdir -p artifacts/m1
python research/vivos_manifest.py --vivos-dir /data/vivos \
  --max-samples 10 --output artifacts/m1/vivos-test.jsonl
python research/codec_smoke.py --manifest artifacts/m1/vivos-test.jsonl \
  --checkpoint /data/haru-4b-snapshot \
  --checkpoint-revision 8d6e83bcd3701a76fc27a764965665da1df7da78 \
  --max-samples 1 --output-dir artifacts/m1/codec-one --dry-run
timeout 10m python research/codec_smoke.py --manifest artifacts/m1/vivos-test.jsonl \
  --checkpoint /data/haru-4b-snapshot \
  --checkpoint-revision 8d6e83bcd3701a76fc27a764965665da1df7da78 \
  --seed 1234 --max-samples 1 --output-dir artifacts/m1/codec-one --device cuda
```

Có thể chạy probe trên một máy có CUDA BF16, ví dụ L4. Codec script chỉ đọc nhóm `codec.*` và hai buffer từ snapshot Haru, nhưng vẫn cần file checkpoint upstream trên đĩa. Pilot cũ với full checkpoint đã đo 10.502,5 MiB L4. Nếu cache trống, tải snapshot Haru khoảng 10,5 GB cần phê duyệt riêng. Lượt tải archive VIVOS khoảng 1,47 GB đã được duyệt và đang vướng lỗi Zenodo. [Báo cáo pilot cũ](../baseline_report.md).

Adapter Modal dùng một L4 với timeout 600 giây phía server, mở đúng revision trong volume `haru-4b-hf-cache` và đọc hai file `config.json`, `model.safetensors`. Mỗi lần nhận 1–10 mẫu và trả WAV, JSON và phiên bản thư viện. Ví dụ sau dùng manifest 10 mẫu đã tạo ở trên, chọn một mẫu khi có phê duyệt cho lượt chạy.

```bash
HARU_GIT_REF=69442f20726c72d72c43e8ed09328dfe2aec1772 \
  modal run -m research.modal_inference::run_codec \
  --manifest artifacts/m1/vivos-test.jsonl \
  --max-samples 1 --output-dir artifacts/m1/vivos-l4-one
```

Pilot kỹ thuật thành công ngày 06/12/2026 dùng `qa-smoke-user`, một clip tổng hợp tiếng Việt. Có 38 khung latent từ 121.600 sample, 2,536 s cho hai đường tái tạo, peak CUDA allocated 1.510,7 MiB, RMSE PCM offline/stream 0,00085 trước lưu WAV. Ba WAV đã kiểm tra đều mono 24 kHz và cùng số sample. Kết quả lưu tại `artifacts/codec-modal-qa-smoke/`. Chi tiết về hai lần chạy có trong [sổ thí nghiệm](EXPERIMENTS.md).

### AV1

Dùng môi trường AVSRCocktail độc lập. Các phiên bản được dùng trong image ViCocktail trước đây gồm Python 3.10, Torch 2.7.1, TorchVision 0.22.1, TorchAudio 2.7.1, TorchCodec 0.5.0 và Transformers 4.52.4. Checkout chị em ghi các phụ thuộc còn lại trong `scripts/modal_train.py`. Lưu `pip freeze` cho lần chạy thực.

```bash
timeout 10m python research/av1_smoke.py \
  --checkpoint ../Vietnamese-MoHAVE/artifacts/av1 \
  --upstream ../Vietnamese-MoHAVE/references/AVSRCocktail \
  --tokenizer-dir ../Vietnamese-MoHAVE/references/viCocktail \
  --clip ../Vietnamese-MoHAVE/artifacts/vicocktail-smoke/test_snr_n5_interferer_1/0000000000.mp4 \
  --device cpu
```

Có thể dùng `--device cuda` để đo peak allocated trên GPU. Nếu dùng Modal, sibling repo có đường chạy baseline chép lời một clip mỗi split bằng `modal run scripts/modal_train.py --action baseline --clips-per-split 1` từ thư mục `Vietnamese-MoHAVE`. Nó dùng T4, có thể tải AV1 vào volume nếu chưa cache, và ghi transcript tham chiếu cùng dự đoán. Đường chạy đó cần phê duyệt trước khi khởi động.

### Baseline hội thoại Haru trên Modal

Sau khi xác nhận quyền dùng các clip WAV theo tên trong [README](../../README.md), dùng thử offline với L4. Giữ output riêng cho từng replay. Với microphone, dùng cùng prompt, checkpoint và câu hỏi, có mẫu ngắt lời lúc model đang phát. Ghi lại diễn biến ngắt lời và latency. Seed 1234 do harness offline đặt. Phép đo lặp cần so frame token và audio, đồng thời kiểm tra đủ toàn bộ input trước khi kết luận về hội thoại.

```bash
HARU_GIT_REF=69442f20726c72d72c43e8ed09328dfe2aec1772 \
  timeout 10m modal run research/modal_inference.py::main --gpu L4 \
  --hf-revision 8d6e83bcd3701a76fc27a764965665da1df7da78 \
  --input-dir inputs --output-dir artifacts/m0/baseline-l4
```

Mốc dự trù cho một lượt 10 phút là khoảng 0,124 USD tiền L4 hoặc 0,090 USD tiền T4, cộng CPU, RAM, storage, truyền dữ liệu và thời gian build/cold start tùy job. Ước lượng tính theo đơn giá công bố. `timeout` ngoài CLI giới hạn thời gian chờ máy khách. Để giới hạn GPU thực, cấu hình timeout phía Modal trước khi launch. [Đơn giá Modal](https://modal.com/pricing).

## Gate còn mở

M0 cần replay English/VI với pin trên và thử lời chen trực tiếp. M1 đã có snapshot và kết quả pilot kỹ thuật, còn thiếu VIVOS và điểm intelligibility/CER. A0 cần môi trường AV riêng để chạy clip thật và so transcript. B1 đã xác minh parity và gradient trên đúng một mẫu QA khi dùng FP32. Cần thêm clip có transcript và đánh giá trên dữ liệu giữ riêng trước pilot B3. B2 vẫn cần xác minh objective cho audio head.

## Lệnh tái lập smoke test B1

Cùng một mẫu QA tổng hợp 38 khung được mã hóa bằng codec ghim revision. Hai forward dùng chung prompt, nhãn text, raw latent và mask. Nếu parity đạt, Text CE chấm EOP và token lời đáp, rồi SGD cập nhật toàn bộ `user_audio_proj` đúng một lần. Job ghi số tham số thay đổi và so loss trước và sau nạp lại projector. Nhãn của lượt này dựa trên onset lời đáp đã biết, dùng để xác minh trainer.

```bash
HARU_GIT_REF=69442f20726c72d72c43e8ed09328dfe2aec1772 \
  timeout --signal=INT 12m modal run -m research.modal_inference::run_b1_text_step \
  --sample-dir results/qa-smoke --output-dir artifacts/b1-text-l4
```

Hai lượt BF16 dừng trước optimizer. Lượt chẩn đoán cho thấy bật cache với cùng độ dài đầu vào cho hidden giống nhau. Sai khác xuất hiện khi đổi cách tính embedding và chia chuỗi. Số đo nằm tại `artifacts/b1-parity-diagnostic/metrics.json`.

Đối chứng thêm `--fp32-lm` và đặt `--output-dir artifacts/b1-text-l4-fp32`. Qwen, text head và hai projector dùng FP32, TF32 tắt và codec giữ BF16. Lượt này đạt ngưỡng cũ và thực hiện một bước SGD. Loss trên mẫu 5,83556 → 4,59316, giữ nguyên sau nạp lại. Peak CUDA allocated 18.881,1 MiB trên L4. `user_audio_proj.safetensors` và `metrics.json` nằm trong thư mục kết quả. Các số đo này áp dụng cho một mẫu QA tổng hợp, với FP32 ở đường train và đường đối chiếu từng khung. [Sổ thí nghiệm](EXPERIMENTS.md)
