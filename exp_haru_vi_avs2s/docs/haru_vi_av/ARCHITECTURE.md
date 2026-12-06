# Kiến trúc Haru-VI-AV

## Haru-4B tại revision được audit

Mã Haru ở commit `69442f20726c72d72c43e8ed09328dfe2aec1772`. Checkpoint đề xuất cho các lượt mới là `higurashi-ai/Haru-4B@8d6e83bcd3701a76fc27a764965665da1df7da78`. Config ghi BF16, mono 24 kHz, 3.200 sample/khung, 7,5 Hz, latent 64 chiều. Qwen3.5-4B có hidden size 2.560, vocab 248.320 và 32 lớp với linear attention xen full attention. PAD là `248076`, EOP là `248071`. [Config](https://huggingface.co/higurashi-ai/Haru-4B/blob/8d6e83bcd3701a76fc27a764965665da1df7da78/config.json), [mã Haru](https://github.com/higurashi-ai/Haru/tree/69442f20726c72d72c43e8ed09328dfe2aec1772).

| Interface | Hợp đồng đọc từ mã |
| --- | --- |
| `codec.encode(audio)` | PCM float `[S]` hoặc `[B,S]` → raw latent mean `[B,ceil(S/3200),64]` với trạng thái khởi tạo mới. |
| `codec.decode(latents)` | Raw `[B,T,64]` → PCM `[B,T*3200]` với trạng thái khởi tạo mới. |
| `open_stream(codec, batch=1, backend="torch", num_stages=None)` | Encoder giữ ngữ cảnh trái, decoder giữ trạng thái riêng gồm phần overlap. Encode theo bội số nguyên của 3.200 sample. Reset giữa các clip độc lập. |
| `model.embed(tokens, model_latents, user_latents, model_mask, user_mask)` | Token `[B,T]` và hai raw latent `[B,T,64]` → `[B,T,2560]`. Scale trong `embed`, cast sang dtype embedding, chiếu từng stream, rồi áp mask `[B,T]` lên phép chiếu trước khi cộng. |
| `model.forward(embeddings, cache)` | Chạy incremental với `DynamicCache` và trả hidden. `model.logits(hidden)` dùng embedding đầu ra, trả FP32. Có thể kiểm tra tying qua `tie_word_embeddings` và `model.lm_head`. |

Chuẩn hóa bằng FP32 theo `normalized = (raw + bias) * scale` và đảo bằng `raw = normalized / scale - bias`. Cả hai dùng buffer checkpoint. Khi tích hợp AV, chỉ sửa raw latent người dùng trước `embed`. Adapter có thể làm việc trong miền normalized rồi đảo về raw. Latent từ PCM im lặng và latent zero là hai đầu vào cần đo riêng. Nhánh mất modality dùng mask sau projection. [Codec](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/haru/haru/models/vibevoice_codec.py), [HaruModel](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/haru/haru/models/haru.py).

`DuplexSession.start()` đặt seed, reset codec và cache, dựng character card cùng voice reference tùy chọn rồi sinh khung model 0 từ vị trí cuối prompt. Prompt văn bản mask cả hai audio stream. Vùng reference bật stream audio model. `step(user_audio)` lấy một khung PCM, lấy mẫu quanh latent mean bằng generator của session và dùng token/model latent hiện tại cùng raw user latent của khung `t` để dự đoán khung model `t+1`. Head sinh latent normalized, session đảo về raw trước khi decode và giữ raw cho feedback. Codec smoke dùng mean để cô lập encode/decode và cho phép so số trực tiếp. [Session](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/haru/haru/session.py), [prompt](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/haru/haru/prompt.py).

## Nhánh huấn luyện Haru

`teacher_forced_hidden` nhận prompt embedding, token và hai raw latent đồng bộ, cùng hai mask modality. Nó chạy `model.lm(..., use_cache=False)` với prompt và `T-1` vị trí hội thoại, trả `T` hidden để đối chiếu với model frames `0..T-1`. Vị trí prompt cuối sinh target đầu. Hàm hiện dành cho clip dense, cùng độ dài. Bước tiếp theo là so từng hidden và logit trên checkpoint thật với incremental cache, rồi thêm mask loss, padding và nhãn token đã căn chỉnh. Blog mô tả căn chỉnh text theo chunk và EOP. Quy tắc căn chỉnh nhãn tiếng Việt vẫn cần kiểm chứng. [Haru technical blog](https://blog.higurashi.ai/melte/haru4b/).

`MeanFlowHead.velocity(z, cond, t, h, guidance)` nhận latent normalized `[B,64]`, condition đã chiếu `[B,2560]`, thời điểm và bước scalar, guidance `[B]`. Mã nhúng riêng `t`, `h`, hằng `interval_embed=7` và `1-1/guidance`. `sample(hidden, noise, guidance=None, steps=None)` chiếu condition, chạy `z += h * velocity(...)` từ noise tại `t=0` đến data tại `t=1`, mặc định một bước và guidance 1,5. `sample` có `no_grad`. `velocity` khả vi theo `z`, condition và tham số, nhưng public API tạo tensor thời gian từ scalar. Cần xác minh tensor-time/JVP, target, quy ước thời gian và guidance trước khi triển khai loss tương thích. Blog mô tả Flow Matching rồi MeanFlow distillation. [MeanFlow head](https://github.com/higurashi-ai/Haru/blob/69442f20726c72d72c43e8ed09328dfe2aec1772/haru/haru/models/meanflow_head.py), [MeanFlow paper](https://arxiv.org/abs/2505.13447).

README upstream giới thiệu mã inference. Blog ghi trainer và technical report chi tiết là kế hoạch phát hành sau. Đã xem model card ASR Nhật và Saturn tiếng Đức và tìm thấy mô tả adaptation và cách chạy inference, chưa tìm thấy trainer công khai đã xác minh tương thích với Haru-4B. [Haru upstream](https://github.com/higurashi-ai/Haru), [blog](https://blog.higurashi.ai/melte/haru4b/), [ASR Nhật](https://huggingface.co/Atotti/haru-4b-asr-streaming-ja), [Saturn](https://huggingface.co/keyvan-ai/Saturn-Duplex-5B-DE).

## Nhánh AV1

Probe gọi encoder `AVHubertAVSR.avsr.encoder(input_features=audios, video=videos).last_hidden_state` qua code AVSRCocktail. Collator upstream căn audio 16 kHz tới 640 sample mỗi khung hình, xếp bốn khung log-filterbank thành 104 chiều và crop miệng về 88×88. Hình dạng suy ra từ code là audio `[B,104,T]`, video `[B,1,T,88,88]`, đầu ra `[B,T,1024]`. Header địa phương xác nhận 24 lớp encoder. Runtime shape chưa đo. Probe giữ CTC và attention decoder để thử chép lời trước khi chọn làm encoder riêng. [AVSRCocktail tại revision đã ghim](https://github.com/nguyenvulebinh/AVSRCocktail/tree/51107b66864c42687638a00df8dd398ec9210872), [ViCocktail paper](https://www.isca-archive.org/interspeech_2025/nguyen25d_interspeech.pdf).

Encoder toàn clip dùng self-attention hai chiều với mask padding. Frontend video có convolution theo thời gian kernel 5, padding đối xứng. AV1 toàn clip vì vậy có ngữ cảnh tương lai. Bước A0/A1 sẽ cần đo cửa sổ quá khứ, dùng timestamp thực để nối 25 Hz với 7,5 Hz, và thử thay đổi khung tương lai để kiểm tra causality. [Mã encoder và frontend](https://github.com/nguyenvulebinh/AVSRCocktail/tree/51107b66864c42687638a00df8dd398ec9210872/src/nets/backend/backbones).

## Thiết kế codebase theo các gate

| Module và seam | Interface mà caller và test cùng dùng | Locality và thứ tự triển khai |
| --- | --- | --- |
| **Codec probe** trong `research/codec_smoke.py` | `run_codec_smoke(checkpoint, revision, samples, output_dir, ...)` nhận mẫu đã chọn từ manifest và bytes audio. Xuất WAV cùng thời lượng, số đo latent và số đo so offline với streaming. | Đã dùng chung cho CLI local và adapter Modal. Module giữ codec, normalization, padding, trim và reset. Modal giữ GPU, cache và vận chuyển artifact. Nếu bỏ module, hai đường chạy phải tự thực hiện cùng phép đo. |
| **Haru replay** trong `research/modal_inference.py` | Một lượt session nhận PCM theo đúng biên 3.200 mẫu. Giữ khung mở đầu và xuất cả audio sinh sau khung người dùng cuối. Ghi token, seed và timing theo khung. | M0 dựa trên session upstream. Kiểm tra khung cuối và seed bằng hai lượt replay trên cùng dữ liệu trước khi dùng kết quả làm đối chứng. |
| **AVEnhancer**, sau A0 và M1 | Seam ở raw user latent trước `HaruModel.embed`. Bypass và enhancer có thể nhận cùng user latent, trả cùng shape `[B,T,64]`. Adapter huấn luyện sử dụng timestamp và video đã có tại thời điểm dự đoán. | Giữ normalization, chính sách cửa sổ và fallback trong module enhancer. Test qua seam này với bypass, video bị thiếu, video bị tráo và perturbation ở tương lai. Chỉ chốt interface timestamp sau khi đã đo A0. |
| **Teacher forcing** trong `research/haru_training.py` | Clip dense đã căn chỉnh vào forward. Hidden trả theo thứ tự khung model, từ vị trí prompt cuối. | Tập trung quy tắc shift tại module này. So với incremental cache trên checkpoint thật ở B1. Mở rộng padding và loss theo task khi có dữ liệu căn chỉnh. B2 phụ thuộc kết quả xác minh objective. |

Đơn vị so sánh ở M2/M3 là cùng checkpoint Haru-VI, cùng clip, noise và seed với hai adapter enhancement dùng đúng cùng seam. Ghi mỗi lượt thành artifact có pin code/model/dataset và metrics. So audio-only enhancement với AV enhancement để đo đóng góp của video. Output enhancement được đánh giá riêng với chất lượng hội thoại và ngắt lời.
