# Sổ thí nghiệm Haru-VI-AV

| Ngày | Phép thử | Phiên bản và dữ liệu | Kết quả |
| --- | --- | --- | --- |
| 05/12/2026 | Codec cũ trên L4 | Haru code `69442f2`, checkpoint HF mặc định, BF16, 3 clip cục bộ | SNR 5,516–11,183 dB, RTF 0,0096–0,4785 và peak 10.502,5 MiB gồm toàn Haru. Người dùng báo nghe giống đầu vào. Có thể đối chiếu [báo cáo và lệnh cũ](../baseline_report.md). |
| 05/12/2026 | QA text bias pilot cũ | 4 mẫu tổng hợp train, 2 held-out | Loss train 7,326 → 3,095, held-out 0/2 trước và sau cập nhật. [Báo cáo và lệnh cũ](../baseline_report.md). |
| 06/12/2026 | Codec, VIVOS manifest và trainer CPU | Python 3.12.3, Torch 2.13.0+cu130, dữ liệu toy | Lượt kiểm tra cuối đạt 3/3 test, 0,645 s trong test runner. Toàn tiến trình mất 3,19 s và đạt peak RSS 652.468 KiB. |
| 06/12/2026 | Manifest → codec CLI | Một WAV giả ở 16 kHz, transcript tiếng Việt | Tạo một record JSONL. `--dry-run` đọc đúng sample ID và kết thúc mà chưa tạo thư mục kết quả. |
| 06/12/2026 | AV1 header + clip metadata | AV1 `b8a1fa5`, clip `test_snr_n5_interferer_1/0000000000.mp4` | 24 lớp trong header, chiều config 1.024, vocab 2.057. FFprobe đo 206 video frame, 25 fps, ảnh 96×96 và audio 16 kHz. |
| 06/12/2026 | AV1 CPU forward | Cùng clip và checkpoint | Dừng khi import `transformers`. Không có số đo model. |
| Chờ | Baseline, codec thật, AV1 inference và parity trainer | Pin và lệnh trong [PROGRESS.md](PROGRESS.md) | Chưa chạy. |

Lệnh kiểm thử và probe trong [PROGRESS.md](PROGRESS.md). Lệnh đọc thông số clip cục bộ dùng `ffprobe -v error -show_entries stream=codec_type,width,height,r_frame_rate,nb_frames,sample_rate -of json ../Vietnamese-MoHAVE/artifacts/vicocktail-smoke/test_snr_n5_interferer_1/0000000000.mp4`.
