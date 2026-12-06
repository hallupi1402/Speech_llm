# Haru-4B Vietnamese baseline inference

Repo này chạy **checkpoint pretrained gốc** `higurashi-ai/Haru-4B` bằng server/browser và API PyTorch chính thức của [Haru](https://github.com/higurashi-ai/Haru). Mục tiêu chính là nói chuyện realtime qua microphone để thử khả năng nghe, nói và nhận lời chen. Có thêm script offline để xuất WAV/transcript và chạy codec reconstruction riêng. Không có training, fine-tuning, adapter, hay thay đổi kiến trúc.

## Haru-4B hiện biết gì

Tài liệu upstream mô tả Haru là mô hình speech-to-speech full-duplex: mỗi bước 133 ms nhận một frame audio người dùng và sinh frame audio cùng text của model. VibeVoice codec biến audio 24 kHz thành latent 64 chiều ở 7.5 Hz; prompt có character card và có thể thêm voice reference. Danh sách chín ngôn ngữ chính thức không có tiếng Việt. Blog kỹ thuật đồng thời nói pretraining bao phủ hơn 160 ngôn ngữ, nhưng điều đó **không chứng minh** tiếng Việt hoạt động tốt. Chỉ kết quả chạy và nghe các artifact trong `results/` mới trả lời được câu hỏi này.

Upstream đưa ra mốc khoảng 12 GB GPU cho Haru-4B. File checkpoint khoảng 10.5 GB, lưu BF16. Script không cast checkpoint; vì vậy yêu cầu GPU hỗ trợ BF16 và sẽ dừng sớm nếu GPU không hỗ trợ. T4 có 16 GB nhưng không có hỗ trợ BF16 Tensor Core, nên **không phù hợp với baseline giữ nguyên dtype**. Modal L4 và A10 có 24 GB và hỗ trợ BF16; cả hai có vẻ đủ VRAM theo mốc upstream, nhưng peak thực tế sẽ được đo khi chạy. Chọn GPU tường minh bằng `--gpu`; không có GPU mặc định. Ước lượng sơ bộ và các giới hạn được ghi trong [`docs/baseline_report.md`](docs/baseline_report.md).

## Tương tác trực tiếp trên Modal

Realtime là cách đánh giá chính cho hội thoại full-duplex. Haru upstream đã có web UI cùng WebSocket audio stream: microphone được gửi theo frame trong lúc audio/text model trả về. Modal hỗ trợ WebSocket cho web server; script chạy server upstream trên GPU đã chọn. [Haru server protocol](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/server.py), [Modal WebSocket guide](https://modal.com/docs/guide/webhooks#websockets)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install modal
modal setup
HARU_GPU=L4 modal serve modal_realtime.py
```

Chọn GPU tường minh bằng `HARU_GPU=L4`, `HARU_GPU=A10`, `HARU_GPU=A100`, v.v.; script không chọn mặc định hay ưu tiên GPU nào. T4 sẽ bị từ chối vì checkpoint gốc lưu BF16; không cast trọng số. Khi Modal in URL HTTPS, mở URL bằng browser, cấp quyền microphone, đặt prompt/card yêu cầu trò chuyện bằng tiếng Việt, rồi bắt đầu hội thoại. Web UI cho phép upload hoặc thu voice reference để điều kiện hóa giọng; chỉ dùng giọng của bạn hoặc người đã đồng ý. Dừng bằng `Ctrl-C` để kết thúc `modal serve`.

Model có thể cần thời gian tải checkpoint và warm-up trước tương tác đầu tiên. Sau khi Haru bắt đầu nói, hãy chen lời tự nhiên trong lúc tiếng model vẫn phát để thử full-duplex; lặp lại với câu ngắn, có thanh điệu và các câu hỏi có đáp án rõ. `modal serve` là endpoint truy cập qua URL; không chia sẻ URL hoặc tải voice reference của người khác lên đó. Server log thời gian load/warm-up và thống kê latency p50/p95 mà browser gửi khi session chạy/kết thúc. Đây là end-to-end qua mạng của bạn, không chỉ model latency.

Session live mặc định dùng một GPU và một slot hội thoại; phiên thứ hai sẽ đợi. Web UI hiển thị text/audio trong lúc nói, còn server không lưu WAV hội thoại thành file. Nếu cần lưu bộ input/output và transcript có thể phát lại, dùng offline harness bên dưới; offline replay không thay thế test tương tác realtime.

## Chuẩn bị audio cho offline harness

Tự chuẩn bị WAV, mỗi file mono hoặc stereo đều được, script sẽ dùng pipeline audio chính thức để downmix/resample về mono 24 kHz:

| Tên file | Nội dung |
| --- | --- |
| `inputs/en.wav` | Câu nói tiếng Anh đơn giản để kiểm tra pipeline |
| `inputs/vi_reconstruct.wav` | Tiếng Việt có các thanh điệu khác nhau; codec sẽ mã hóa rồi giải mã |
| `inputs/vi_understanding.wav` | Câu hỏi/yêu cầu tiếng Việt có đáp án dễ kiểm tra |
| `inputs/vi_generation.wav` | Câu tiếng Việt để model nghe rồi trả lời bằng giọng nói |
| `inputs/vi_full_duplex.wav` | Tình huống model mở lời trước rồi người nói chen ngang khi model đang phát lời |
| `inputs/voice_reference.wav` | Giọng tham chiếu một người, sạch, khoảng 3 giây trở lên; Haru dùng clip này để điều kiện hóa giọng sinh |

Dùng audio có quyền sử dụng, và chỉ dùng voice reference của chính bạn hoặc người đã đồng ý. Giữ clip test ngắn để hạn chế thời gian và chi phí GPU. Với full-duplex, để khoảng 1–2 giây im lặng đầu clip rồi mới chen ngang rõ ràng; session bắt đầu bằng frame model rồi nhận audio đầu vào theo từng frame. Đây là replay offline qua session full-duplex chính thức, không phải đo trễ microphone/network ngoài đời.

## Chạy offline harness trên Modal

Cần Python 3.11, Modal CLI đã đăng nhập, quyền dùng GPU và billing hợp lệ. Script cài dependencies Haru từ repo upstream trong image, tải checkpoint từ Hugging Face và cache model trên Modal Volume. Modal yêu cầu phương thức thanh toán hợp lệ để chạy GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install modal
modal setup
mkdir -p inputs
# đặt năm WAV ở inputs/ theo bảng trên
modal run research/modal_inference.py --input-dir inputs --output-dir results --gpu L4
```

Có thể chọn GPU tương thích khác (ví dụ A10):

```bash
modal run research/modal_inference.py --input-dir inputs --output-dir results --gpu A10
```

Để tái lập chính xác, pin cả code upstream lẫn checkpoint. Lấy commit Haru muốn dùng và revision của model trên Hugging Face; đặt `HARU_GIT_REF=<commit>` và `HARU_MODEL_REVISION=<revision>` khi chạy server realtime. Realtime mặc định dùng `main` và revision model mặc định. Offline harness bên dưới nhận pin qua `HARU_GIT_REF` và `--hf-revision`.

```bash
HARU_GIT_REF=<haru-commit> modal run research/modal_inference.py \
  --input-dir inputs --output-dir results --gpu L4 --hf-revision <model-revision>
```

## Artifact offline và cách đọc

Để kiểm tra riêng codec với các clip có sẵn, chạy:

```bash
modal run research/modal_inference.py --gpu L4 --input-dir assets \
  --codec-wavs t1_0001-00010.wav,t1_utt000000042.wav,voice_reference_vi.wav \
  --output-dir results/codec-vi-pilot
```

Mỗi thư mục clip có `input_24k.wav` và `output.wav` để nghe đối chiếu. So từng từ và thanh điệu trước khi quyết định freeze codec. SNR đo sai khác waveform và không cho biết người nghe có hiểu đúng không.

Mỗi case xuất `input.wav`, `output.wav`, `metrics.json`, `transcript.txt`; các case speech-to-speech có thêm `frames.jsonl`. `voice_reference.wav` cũng được giữ trong kết quả. `summary.json` gom kết quả, log Modal có thông tin GPU, dtype, versions và latency. `peak_vram_mib` là peak bộ nhớ CUDA đã cấp phát trong case, gồm model đang nằm trên GPU. RTF = thời gian inference / thời lượng audio vào; dưới 1 nghĩa là nhanh hơn thời gian phát audio trong lần replay này. `median_step_ms` đo bước model, còn `latency_seconds` gồm cả prefill và các bước của case.

Case codec reconstruction dùng latent mean của VibeVoice codec để encode/decode, không gọi ngôn ngữ model; `snr_db` so audio vào/ra. Các case còn lại chạy full Haru. Text frame là text model phát ra, không phải transcript tham chiếu hay đánh giá ASR độc lập. Với hội thoại và lời chen, cần nghe `output.wav` và đọc lại `frames.jsonl`; một lần chạy không đủ để kết luận model hỗ trợ tiếng Việt.

## Kết quả hiện tại

Pilot codec trên Modal L4 đã tái tạo được cả ba clip. Xem [báo cáo baseline](docs/baseline_report.md) để biết số đo và cách đối chiếu audio trước khi quyết định freeze codec.

## Mẫu hỏi–đáp cho pilot fine-tuning

`results/qa-smoke/` chứa một cặp hỏi–đáp tiếng Việt tổng hợp để kiểm tra đường dữ liệu. `user.wav` và `reply.wav` có cùng số mẫu, mono 24 kHz. `sample.json` ghi transcript và vị trí từng câu theo đơn vị sample. Lời đáp bắt đầu trên biên khung Haru sau khoảng nửa giây chờ. Các vị trí này tính từ biên clip, có thể bao gồm khoảng lặng gốc.

Tạo cặp mới từ hai WAV mono PCM16 24 kHz, rồi mã hóa bằng codec Haru:

```bash
python3 research/prepare_qa.py question.wav answer.wav results/qa-next \
  --question-text 'Tôi hẹn lúc ba giờ. Tôi hẹn lúc mấy giờ?' \
  --answer-text 'Bạn hẹn lúc ba giờ.'
modal run research/modal_inference.py --gpu L4 --input-dir results/qa-next \
  --codec-wavs user.wav,reply.wav --output-dir results/qa-next/encoded
```

Đọc từng ma trận float32 bằng `numpy.load` tại `encoded/user/latent_mean.npy` và `encoded/reply/latent_mean.npy`. Mỗi hàng là một khung 3.200 sample, mỗi cột là một chiều latent. Các giá trị là trung bình do encoder xuất. Transcript trong `sample.json` là nhãn văn bản thô, chưa được chuyển thành token theo từng khung.

Chạy lại một bước cập nhật nhánh text trên mẫu pilot:

```bash
HARU_GIT_REF=69442f20726c72d72c43e8ed09328dfe2aec1772 \
  modal run research/modal_inference.py::train_step --gpu L4 --sample-dir results/qa-smoke
```

Lượt chạy đầu tiên dùng nhãn đơn giản, một token mỗi khung từ lúc lời đáp bắt đầu. Loss trên mẫu giảm từ 6,127 xuống 5,370 sau một bước SGD và 2.420 giá trị trong bias của bộ chiếu audio người dùng thay đổi. Kết quả và bias đã cập nhật nằm trong `results/qa-smoke/train-step/`. Đây là phép thử gradient trên một mẫu tổng hợp với lời đáp mẫu trong ngữ cảnh. Đánh giá khả năng tự trả lời cần chạy inference trên dữ liệu giữ riêng.

Pilot nhiều mẫu dùng bốn câu hỏi tổng hợp để huấn luyện và giữ riêng câu 4 giờ và 8 giờ. Cả Haru gốc lẫn Haru sau cập nhật nhận cùng WAV câu hỏi, thêm khoảng 5 giây im lặng để trả lời và dùng cùng seed. Script lưu audio, text và loss vào `results/qa-multi/evaluation/`.

```bash
HARU_GIT_REF=69442f20726c72d72c43e8ed09328dfe2aec1772 \
  modal run research/modal_inference.py::run_qa_pilot --gpu L4 --dataset results/qa-multi
```

## Nguồn

- [Haru official repository: API, offline inference, codec và GPU tham khảo](https://github.com/higurashi-ai/Haru)
- [Haru-4B technical blog](https://blog.higurashi.ai/melte/haru4b/)
- [Haru-4B checkpoint](https://huggingface.co/higurashi-ai/Haru-4B)
- [Modal GPU guide](https://modal.com/docs/guide/gpu)
