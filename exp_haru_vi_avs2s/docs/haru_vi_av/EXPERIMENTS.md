# Sổ thí nghiệm Haru-VI-AV

| Ngày | Phép thử | Phiên bản và dữ liệu | Kết quả |
| --- | --- | --- | --- |
| 05/12/2026 | Codec cũ trên L4 | Haru code `69442f2`, checkpoint HF mặc định, BF16, 3 clip cục bộ | SNR 5,516–11,183 dB, RTF 0,0096–0,4785 và peak 10.502,5 MiB gồm toàn Haru. Người dùng báo nghe giống đầu vào. Có thể đối chiếu [báo cáo và lệnh cũ](../baseline_report.md). |
| 05/12/2026 | QA text bias pilot cũ | 4 mẫu tổng hợp train, 2 held-out | Loss train 7,326 → 3,095, held-out 0/2 trước và sau cập nhật. [Báo cáo và lệnh cũ](../baseline_report.md). |
| 06/12/2026 | Codec, VIVOS manifest và trainer CPU | Python 3.12.3, Torch 2.13.0+cu130, dữ liệu toy | Lượt kiểm tra cuối đạt 3/3 test, 0,645 s trong test runner. Toàn tiến trình mất 3,19 s và đạt peak RSS 652.468 KiB. |
| 06/12/2026 | Manifest → codec CLI | Một WAV giả ở 16 kHz, transcript tiếng Việt | Tạo một record JSONL. `--dry-run` đọc đúng sample ID và kết thúc mà chưa tạo thư mục kết quả. |
| 06/12/2026 | AV1 header + clip metadata | AV1 `b8a1fa5`, clip `test_snr_n5_interferer_1/0000000000.mp4` | 24 lớp trong header, chiều config 1.024, vocab 2.057. FFprobe đo 206 video frame, 25 fps, ảnh 96×96 và audio 16 kHz. |
| 06/12/2026 | AV1 CPU forward | Cùng clip và checkpoint | Dừng khi import `transformers`. Không có số đo model. |
| 06/12/2026 | Codec L4, lần đầu | Haru `69442f2`, cache checkpoint `8d6e83b`, QA tổng hợp | Bản Hugging Face Hub trong container yêu cầu file tài liệu phụ khi gọi `snapshot_download` với `local_files_only=True`. Dừng trước encode. [Log Modal](https://modal.com/apps/yennguyen140205/main/ap-1MoeozHKPp14tdDb5L6PrA). |
| 06/12/2026 | Codec L4, lần chạy lại | Cùng pin và WAV, mở hai file codec từ cache. Torch 2.15.0, Transformers 5.26.0, Hugging Face Hub 2.6.0 | 5,067 s input, 38 frame và 0 sample padding. Hai đường tái tạo mất 2,536 s tổng cộng (RTF 0,5004), peak CUDA 1.510,7 MiB. RMSE offline/stream 0,000850, chênh raw latent lớn nhất 0,125. SNR WAV so input lần lượt 8,4987 và 8,4926 dB, mỗi WAV tái tạo có 5 sample chạm biên PCM. [Log Modal](https://modal.com/apps/yennguyen140205/main/ap-AGZIuEgRGVRzis5SrQsMEi). |
| 06/12/2026 | VIVOS từ Zenodo | Archive chính thức DOI `10.5281/zenodo.7068130` | URL tải trả 504 qua hai lần thử. API file timeout. Chưa có archive trong workspace. |
| Chờ | Baseline, gate VIVOS, AV1 runtime và parity trainer | Pin và lệnh trong [PROGRESS.md](PROGRESS.md) | Chưa chạy. |
| 06/12/2026 | B1 parity trên L4 | Haru `69442f2`, snapshot `8d6e83b`, BF16, một QA tổng hợp, 38 khung và 7 nhãn | Hidden relative RMS 0,0715. Logits relative RMS 0,2026. Cosine thấp nhất 0,9693 và top-1 trùng 5/7. Trượt ngưỡng đã ghi, 0 bước optimizer. Tổng thời gian 18,43 s và peak CUDA allocated 10.235,5 MiB. [Log Modal](https://modal.com/apps/yennguyen140205/main/ap-b4uH4o3GA7xijwIkj21Ybp). |
| 06/12/2026 | Chẩn đoán B1 trên L4 | Cùng pin, clip và BF16 | Forward cả chuỗi bật/tắt cache có sai số hidden bằng 0. Với embedding cố định, hidden đổi 0,01985 khi chia đoạn thành từng khung. Embedding tính theo batch và từng khung chênh 0,00122, nhưng hidden chạy cached từng khung với hai embedding đó chênh 0,06864. Hidden ở khung 0 chênh 0,16844. Gate vẫn trượt, 0 bước optimizer. Thời gian 17,83 s và peak CUDA allocated 10.302,6 MiB. [Log Modal](https://modal.com/apps/yennguyen140205/main/ap-XjpQAJCH4zM5whLUHqReWe). |

Lệnh kiểm thử và probe trong [PROGRESS.md](PROGRESS.md). Lệnh đọc thông số clip cục bộ dùng `ffprobe -v error -show_entries stream=codec_type,width,height,r_frame_rate,nb_frames,sample_rate -of json ../Vietnamese-MoHAVE/artifacts/vicocktail-smoke/test_snr_n5_interferer_1/0000000000.mp4`.

Kết quả L4 nằm trong `artifacts/codec-modal-qa-smoke/`. Peak đo CUDA allocated trong thời gian reconstruct, gồm trọng số codec đang giữ trên GPU. RTF gộp hai đường offline và streaming và có thể gồm warm-up. Sai số PCM và SNR mô tả waveform. Gate VIVOS cần mẫu thật có transcript và kiểm tra thanh điệu.
