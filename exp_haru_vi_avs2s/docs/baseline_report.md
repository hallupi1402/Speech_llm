# Ước lượng trước khi chạy Haru-4B baseline

Các ước lượng dưới đây dùng để lập kế hoạch cho hội thoại realtime. Kết quả chạy codec được ghi riêng ở cuối báo cáo.

## Đọc mã và checkpoint

- Repo upstream cung cấp PyTorch `HaruModel` và `DuplexSession`, cùng CLI `haru-inference`; script Modal dùng thẳng `DuplexSession` và codec gốc. Mỗi bước `step()` nhận 3.200 samples float32 mono ở 24 kHz (133 ms), codec VibeVoice tạo latent 64 chiều ở 7.5 Hz. Đây là API native full-duplex, không phải pipeline ASR + TTS ghép ngoài. [Repo chính thức](https://github.com/higurashi-ai/Haru), [session.py](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/session.py), [vibevoice_codec.py](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/models/vibevoice_codec.py)
- Checkpoint config ghi `dtype=bfloat16`, backbone có 32 layers, hidden size 2560; trang model ghi file `model.safetensors` khoảng 10.5 GB. Loader mặc định giữ dtype checkpoint nếu không truyền `dtype`, nên script không ép sang FP16. Inference dùng voice reference riêng theo cơ chế upstream để output voice có điều kiện rõ ràng. [Config](https://huggingface.co/higurashi-ai/Haru-4B/blob/main/config.json), [model card/files](https://huggingface.co/higurashi-ai/Haru-4B), [Haru README](https://github.com/higurashi-ai/Haru)
- Haru công bố 9 ngôn ngữ chính: English, Spanish, Portuguese, German, French, Chinese, Japanese, Russian, Korean. Blog nói dữ liệu pretraining bao phủ hơn 160 ngôn ngữ nhưng không cho biết phân bổ hoặc độ phủ tiếng Việt. Vì vậy đây là cơ sở để thử, không phải bằng chứng Haru nhận dạng hoặc phát âm tiếng Việt tốt. [README chính thức](https://github.com/higurashi-ai/Haru), [technical blog](https://blog.higurashi.ai/melte/haru4b/)
- Codec reconstruction dùng `codec.encode(audio)` rồi `codec.decode(latent_means)`. Đây là phép đo riêng VibeVoice, không đánh giá hiểu lời nói và cũng không chạy language model.

## Tương thích GPU

| Modal GPU | VRAM / dtype liên quan | Đánh giá trước chạy |
| --- | --- | --- |
| T4 | 16 GB; Turing không hỗ trợ BF16 | Không dùng cho phép đo giữ nguyên dtype BF16; script báo lỗi trước khi load model. Có thể chạy FP16 bằng cách đổi dtype, nhưng kết quả đó không còn cùng biểu diễn số học với baseline và không được bật trong script này. |
| L4 | 24 GB; có BF16 Tensor Cores | Tương thích dtype và có dư địa VRAM hợp lý. Ước lượng memory bandwidth khoảng 300 GB/s theo datasheet. |
| A10 | 24 GB; Ampere có BF16 Tensor Cores | Tương thích dtype và VRAM; datasheet nêu khoảng 600 GB/s bandwidth. |

Modal hiện liệt kê cả ba GPU. Haru nói khoảng 12 GB GPU là đủ để chạy 4B; checkpoint BF16 10.5 GB trên đĩa khiến 24 GB là lựa chọn an toàn hơn cho PyTorch + CUDA + activation. Dự đoán peak cho clip ngắn: **khoảng 11–15 GiB** (thấp tin cậy; tùy backend, allocator và context). 24 GB có khả năng đủ; cần đo `peak_vram_mib`. [Modal GPU guide](https://modal.com/docs/guide/gpu), [Haru quick start](https://github.com/higurashi-ai/Haru), [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [L4 datasheet](https://resources.nvidia.com/en-us-gpu-resources/l4-tensor-datasheet), [A10 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/a10-datasheet.pdf), [BF16 support matrix](https://docs.nvidia.com/deeplearning/tensorrt/pdf/TensorRT-Support-Matrix-Guide.pdf)

**Ước lượng tốc độ (độ tin cậy thấp):** mỗi frame phải đọc xấp xỉ 10.5 GB trọng số nếu hoạt động memory-bound. Chia cho bandwidth lý thuyết cho sàn khoảng 35 ms/frame ở L4 và 18 ms/frame ở A10; đây không phải latency dự đoán cuối vì còn kernel launch, attention/cache, codec, lấy mẫu và Python overhead. Dự kiến nên lập kế hoạch cho khoảng **40–120 ms/frame trên L4** và **25–100 ms/frame trên A10**, tương ứng xấp xỉ **0.30–0.90 RTF** và **0.19–0.75 RTF** ở clock 7.5 Hz. Khoảng này rất rộng; không dùng để báo cáo kết quả. Nếu 30 giây audio có 225 frames, phần chạy frame có thể vào khoảng 9–27 giây (L4), 6–23 giây (A10), cộng thời gian tải model và prefill. Đo thực tế bằng RTF tổng trong script.

### Ước lượng khi tương tác trực tiếp

[`modal_realtime.py`](../modal_realtime.py) chạy web demo upstream trên GPU đã chọn. Server chính thức gửi/nhận audio qua WebSocket theo frame 133 ms; Modal hỗ trợ WebSocket cho web server. Profile `internet` trong Haru đệm hai frame (266 ms) trước khi phát audio model. Cộng một frame pipeline (133 ms) và bước GPU 40–120 ms giả định, latency phản hồi ước chừng **0.5–0.9 giây cộng thời gian mạng** nếu model giữ nhịp. Nếu inference thường xuyên vượt 133 ms/frame thì backlog/giật tiếng có thể xảy ra. Đây là ước lượng thấp tin cậy; log p50/p95 từ browser mới là số đo thực tế. [Haru server/network profile](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/server.py), [Modal WebSocket support](https://modal.com/docs/guide/webhooks#websockets)

Tài liệu công bố B300 khoảng 15 ms cho bước GPU gồm audio codec + một bước language model, và blog công bố khoảng 34 ms cho một bước trên M1 Max trong implementation Swift int8. Hai số này khác GPU, dtype và codepath nên chỉ dùng làm mốc định tính, không dùng để suy ra trực tiếp kết quả L4/A10. [Haru README](https://github.com/higurashi-ai/Haru), [Haru technical blog](https://blog.higurashi.ai/melte/haru4b/)

## Kỳ vọng theo test (giả thuyết)

| Test | Điều mã đảm bảo | Dự đoán cần kiểm chứng |
| --- | --- | --- |
| English pipeline | Model load, audio framing, session và WAV output qua code chính thức. | Khả năng chạy thành công cao nếu dependencies/GPU đúng; transcript và độ tự nhiên vẫn cần nghe/đối chiếu. |
| Vietnamese codec reconstruction | Codec nhận audio và khôi phục waveform từ latent mean; không phụ thuộc text tiếng Việt. | Có thể giữ phần lớn âm sắc/đường thanh vì codec là acoustic codec, nhưng không thể hứa chất lượng; xem SNR và nghe từng thanh trong `output.wav`. |
| Vietnamese understanding | Session tiêu thụ audio theo frame; detokenizer ghi text model phát ra. | Chưa rõ. Pretraining đa ngôn ngữ và Qwen backbone là tín hiệu khả quan, nhưng tiếng Việt không nằm trong 9 ngôn ngữ chính, và không có transcript chuẩn/ASR metric tự động ở test này. |
| Vietnamese generation | Cùng session sinh text token và codec audio; prompt yêu cầu trả lời tiếng Việt. | Chưa rõ, rủi ro lớn ở phát âm dấu/thanh điệu, ngữ điệu và việc trả lời đúng nội dung. Prompt không biến model thành Vietnamese-specialized. |
| Full-duplex interruption | Live demo gửi microphone và nhận audio/text qua WebSocket liên tục; session xử lý frame người dùng trong lúc model nói. | Đây là phép thử phù hợp cho hội thoại trực tiếp. Khả năng hiểu và đáp ứng lời chen tiếng Việt chưa được đảm bảo. Dùng log browser p50/p95 để đo end-to-end; WAV replay không thay thế live test. |

Một test ngắn chỉ là probe định tính, không đủ kết luận hỗ trợ tiếng Việt. Nên chạy tối thiểu vài câu có thanh điệu, tốc độ và vùng giọng khác nhau, rồi chấm transcript thủ công bởi người nói tiếng Việt. Không nên dùng một câu hay một lần seed làm điểm số tổng quát.

## Sau khi chạy

Ghi lại commit code Haru, revision checkpoint, GPU, dtype, dependency versions, audio nguồn/quyền sử dụng, seed, transcript, peak VRAM, latency, RTF và nhận xét nghe. Giữ raw WAV vào/ra. Điền các con số đo vào đây, đánh dấu rõ phần đo được; không thay ước lượng ở trên mà không ghi kết quả thực nghiệm.

## Kết quả pilot codec ngày 05/12/2026

Chạy trên NVIDIA L4 với checkpoint `higurashi-ai/Haru-4B` ở revision mặc định, BF16 và mã Haru commit `69442f20726c72d72c43e8ed09328dfe2aec1772`. Codec tái tạo từ latent mean. Peak CUDA allocated đạt 10.502,5 MiB, gồm các trọng số Haru đã nạp. [Log Modal](https://modal.com/apps/yennguyen140205/main/ap-OC6YmSS1rmBDBOFd9J9at5)

| Clip | Audio (s) | Encode và decode (ms) | RTF | SNR (dB) | Mẫu chạm biên PCM, vào → ra |
| --- | ---: | ---: | ---: | ---: | ---: |
| `t1_0001-00010` | 3,740 | 1.789,7 | 0,4785 | 10,371 | 1 → 219 |
| `t1_utt000000042` | 2,400 | 44,5 | 0,0185 | 11,183 | 0 → 0 |
| `voice_reference_vi` (tổng hợp) | 8,709 | 83,6 | 0,0096 | 5,516 | 0 → 19 |

Cả ba WAV đầu ra đều có tín hiệu, mono 24 kHz và đúng số mẫu so với đầu vào đã resample. Phép đo đầu có thể bao gồm chi phí khởi tạo CUDA vì chưa warm-up. Số mẫu chạm biên mô tả file WAV đã lưu. SNR so waveform trước khi lưu WAV và không đo mức độ hiểu lời hay giữ đúng thanh điệu.

Khi nghe đối chiếu, người dùng báo rằng bản đầu vào và bản tái tạo nghe giống nhau. Đây là nhận xét định tính trên các mẫu đã nghe. Kết quả đủ để thử freeze codec trong pilot fine-tuning đầu tiên. Trước khi quyết định cho đợt huấn luyện lớn, kiểm tra thêm nhiều người nói và chấm từng từ, từng thanh điệu với transcript tham chiếu. [Kết quả pilot](../results/codec-vi-pilot/summary.json)

## Pilot hỏi–đáp nhiều mẫu

NVIDIA L4 chạy bốn epoch SGD trên bốn câu hỏi tổng hợp, chỉ cập nhật `user_audio_proj.fc2.bias`. Loss trung bình trên tập học giảm từ 7,326 xuống 3,095. Có 2.537/2.560 giá trị bias thay đổi. Hai câu giữ riêng hỏi về 4 giờ và 8 giờ, là hai giá trị chưa xuất hiện trong tập học. Khi tự sinh lời đáp từ WAV câu hỏi với cùng seed, text stream của Haru gốc và Haru sau cập nhật đều trả lời sai cả hai câu (0/2). [Số đo và text](../results/qa-multi/evaluation/metrics.json)

Lượt này kiểm tra được luồng huấn luyện và suy luận trước/sau cập nhật. Dữ liệu tổng hợp có cùng mẫu câu, thử với một seed và không dùng voice reference. Chấm theo text stream của Haru. Bốn WAV đã lưu để nghe riêng. Chưa chấm chất lượng phát âm và chưa thử lời chen. Ở pilot kế tiếp, mở rộng câu và giọng nói, rồi thử cập nhật bộ chiếu audio sâu hơn thay vì chỉ bias.
