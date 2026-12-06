# Haru-VI-AV · tiến độ

Ngày 06/12/2026, phạm vi đã chốt là đợt đầu theo mục 12, dùng VIVOS có transcript và kiểm tra trên CPU trước. Repo đã có Modal wrapper và pilot codec/text. Realtime dùng `modal_realtime.py`, offline dùng `research/modal_inference.py`, cache Modal tên `haru-4b-hf-cache`. Xem [kiến trúc](ARCHITECTURE.md), [quyết định](DECISIONS.md), [manifest và phiên bản](DATA.md) và [sổ thí nghiệm](EXPERIMENTS.md).

| Mốc | Kết quả |
| --- | --- |
| M0 audit | Đã truy vết PCM → VibeVoice → embedding ba stream → Qwen → text/MeanFlow → PCM và feedback. Đã xác định pin code, model và tài liệu upstream. Chưa chạy lại baseline English/VI trên checkpoint. Harness replay cũ ghi thân WAV với độ dài input nhưng dùng `start()` làm output frame đầu, sau đó chỉ đưa `count-1` user frame. Khi đo phản hồi cuối câu, feeder phải đưa đủ user frames và có khoảng lặng sau câu. |
| M1 codec smoke | `research/vivos_manifest.py` lập manifest từ VIVOS đã giải nén. `research/codec_smoke.py` nạp riêng VibeVoice và buffer normalization, đo offline/streaming, xuất WAV đã trim và JSON. Đã kiểm thử CPU với codec giả, chưa chạy checkpoint thật. |
| A0 AV1 | `research/av1_smoke.py` đọc header thành công. Đã thử chạy clip CPU, dừng tại import `transformers`. Chưa đo shape, tốc độ, WER và peak memory encoder. |
| B1 draft | `research/haru_training.py` thêm full-sequence forward có gradient. Test toy xác nhận shift, mask, gradient và perturbation. Còn parity checkpoint thật và xác minh B2. |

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

Có thể chạy probe trên một máy có CUDA BF16, ví dụ L4. Codec script chỉ đọc nhóm `codec.*` và hai buffer từ snapshot Haru, nhưng vẫn cần file checkpoint upstream trên đĩa. Chưa đo VRAM cho script codec độc lập. Pilot cũ có full checkpoint đã đo 10.502,5 MiB L4. Nếu cache trống, tải snapshot Haru khoảng 10,5 GB và archive VIVOS khoảng 1,47 GB cần phê duyệt riêng. [Báo cáo pilot cũ](../baseline_report.md).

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

M0 cần replay English/VI mới với pin trên và thử lời chen trực tiếp. M1 cần snapshot cùng VIVOS, số đo parity và nghe/chấm tái tạo. A0 cần môi trường AV riêng để chạy clip thật và so transcript. B1 cần parity incremental/full sequence trên checkpoint. Chưa bắt đầu huấn luyện, chưa tải corpus/checkpoint và chưa chạy GPU mới.
