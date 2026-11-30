# Từ baseline ViCocktail đến thiết kế decoder H-MoE

**Buổi đầu chỉ cần đọc chặng 1 và 2.** Mục tiêu là tự chỉ được một clip đi vào model ở đâu và hai loss lấy thông tin từ đâu. Các chặng sau trả lời từng câu hỏi thiết kế. Đường dẫn trong tài liệu trỏ vào bản checkout local.

## 1. Nhận diện hai model và hai đường chạy

Đọc Figure 3, §2.2, §3 và Table 2 của [ViCocktail](https://www.isca-archive.org/interspeech_2025/nguyen25d_interspeech.pdf). Theo nhánh AV-HuBERT Large → CTC/Attention → kết quả của encoder khởi tạo từ MuAViC English. §3.2 mô tả encoder 24 block và decoder 6 layer. [README tiếng Việt](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/viCocktail/README.md) trỏ đến model đã fine-tune và cặp file tokenizer. [README code chính](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/README.md) là tài liệu cho repo dùng chung.

| Thời điểm | Mở file và lần theo lời gọi | Điều cần ghi |
|---|---|---|
| Khởi tạo để train | [train.py, phần tạo model](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/script/train.py:213) | Nếu đường dẫn model local tồn tại, script load cả model. Nhánh còn lại tạo model mới rồi nạp riêng encoder. Nhánh thứ hai phù hợp về cấu trúc với đề xuất, nhưng ID mặc định là encoder noise 433h và tokenizer mặc định là unigram5000. |
| Một lần forward khi train | [AVHubertAVSR.forward](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/avhubert_avsr/avhubert_avsr_model.py:52) → [E2E.forward](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/e2e_asr_avhubert.py:119) | Theo biến x từ last_hidden_state. CTC đọc x và transcript. Decoder đọc prefix của transcript và x qua cross-attention. E2E trả tổng loss, hai loss thành phần và accuracy. |
| Nhận dạng với checkpoint đã train | [AVSRCocktailModel.load_model và inference](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/script/evaluation.py:66) → [get_beam_search_decoder](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/avhubert_avsr/avhubert_avsr_model.py:12) | Inference gọi encoder trực tiếp, beam search sinh token rồi post_process thành chữ. Khi đánh giá tiếng Việt, dùng full checkpoint AV-HuBERT-CTC-Attention-VI và đúng token list VI cho cả beam search lẫn giải mã. |

**Tự kiểm tra:** nếu che transcript đi, encoder vẫn tạo đặc trưng và beam search vẫn sinh được câu. Hai loss khi train cần transcript chuẩn để tính sai số.

## 2. Theo một clip từ WebDataset đến batch

1. Mở [load_avsr_dataset](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/script/train.py:40). Nhìn format_sample và ba giá trị return. Code public trộn nhiều tập tiếng Anh và mở riêng LRS2 làm nguồn giọng nhiễu kể cả khi bật streaming. **Phần cần thay cho tiếng Việt** là nguồn split, cách lấy validation và nguồn giọng nhiễu train. Đọc §3.1 ViCocktail để đối chiếu cách chọn người nói gây nhiễu.
2. Nhảy đến [DataCollator.__call__](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/dataset/avhubert_dataset.py:320). Cả load_video và load_audio đều đọc trường video. Code cắt hoặc pad waveform thành số frame × 640 trước khi transform. Với 25 fps và 16 kHz, một frame tương ứng 640 mẫu audio. Độ dài bằng nhau sau thao tác này chưa xác nhận môi và tiếng đồng bộ.
3. Đọc [FBanksAndStack](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/dataset/avhubert_dataset.py:86) và [VideoTransform, AudioTransform](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/dataset/avhubert_dataset.py:225). Theo một clip qua grayscale, crop 88, log filterbank, stack 4 frame âm học và normalize. Phân biệt phép biến đổi train/test. Ví dụ paper mô tả horizontal flip, còn danh sách phép biến đổi video train ở đây có random crop và time mask nhưng thiếu flip. Cần quyết định recipe dùng chung cho hai model.
4. Đọc [TextTransform](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/tokenizer/spm_tokenizer.py:22). SentencePiece sinh **piece**, code tra piece trong [units VI](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/viCocktail/unigram2048_units.txt) để ra **ID của model**. File local có 2055 piece khác nhau, ID liên tục 1–2055, unk = 1. Code thêm blank = 0 và eos ở cuối, nên token list có **2057** mục, SOS/EOS dùng chung ID 2056 theo E2E. Padding nhãn = −1. Con số 2057 khớp §3.2 của paper.
5. Đọc [pad và collate_pad](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/dataset/avhubert_dataset.py:280) rồi quay lại hai dòng permute cuối collator. Đối chiếu các shape dưới đây với batch đầu tiên ở giai đoạn chạy thử.

| Tên | Shape kỳ vọng từ code | Ý nghĩa |
|---|---|---|
| videos | [B, 1, Tᵥ, 88, 88] | Frame miệng đã crop; video_lengths là số frame thật từng clip. |
| audios | [B, F, Tₐ] | Đặc trưng filterbank sau stack; kiểm F = 104 và Tₐ so với Tᵥ trên sample. |
| labels | [B, 1, U] | pad() thêm chiều 1 cho target một chiều; label_lengths đếm token trước khi thêm SOS/EOS. |
| last_hidden_state | [B, T, D_enc] | Bộ nhớ theo thời gian mà hai nhánh dùng. |
| decoder hidden / logits | [B, L, D_dec] / [B, L, V] | L là chiều thời gian token, có bước dự đoán EOS; V là số mục trong token list. |

**Mốc trước khi train:** kiểm vài clip khác độ dài ở train và ở test gốc/noisy. Ghi sample_id, transcript, FPS, sample rate, số frame, số mẫu audio trước cut_or_pad, length lưu trong shard và token IDs. So sánh length với các độ dài đo được. Kiểm một câu có dấu qua tokenize → post_process. Giữ test riêng khi chọn validation. Đây là các phép kiểm dự kiến.

## 3. Kiểm encoder, mask và checkpoint

Đi từ import trong [E2E](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/e2e_asr_avhubert.py:18) đến [AVHubertModel.forward](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/backbones/avhubert.py:546), rồi đọc ngược forward_gen và forward_features trong cùng file. Tên checkpoint có “muavic”, nhưng luồng training này import backbone từ **nets/backend/backbones/avhubert.py**.

- **Padding encoder:** E2E tạo mask từ video_lengths. Theo mask đến nơi [encoder dùng phép đảo boolean](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/backbones/avhubert.py:683). True biểu thị frame hợp lệ. Đối chiếu mask trên batch hai clip dài ngắn khác nhau.
- **Modality dropout:** [forward_gen](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/backbones/avhubert.py:467) rút một quyết định cho cả batch local khi train ở chế độ AV, rồi zero đặc trưng một nhánh trước fusion. forward chỉ trả đặc trưng. Thiết kế cần một nguồn quyết định để cả encoder và load-biasing loss cùng biết batch/mẫu nào là A, V hay AV. Nếu đổi sang dropout từng mẫu, ghi rõ thay đổi cả đơn vị lấy mẫu lẫn xác suất.
- **Freeze:** [forward_features](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/backbones/avhubert.py:395) dùng feature_grad_mult cho extractor. Lịch đóng/mở toàn encoder là quyết định riêng, cần kiểm requires_grad và gradient thực tế theo phase.
- **Checkpoint:** bắt đầu từ [AVHubertAVSRConfig](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/avhubert_avsr/configuration_avhubert_avsr.py:15), đối chiếu config của checkpoint MuAViC English, config VI và các trường E2E thực sự đọc. Trên GPU remote, nạp riêng encoder cho model mới, kiểm tên, prefix, shape, missing/unexpected keys và một forward. Với baseline, nạp cả model, đối chiếu số hàng embedding, projection và CTC với 2057. Ghi revision checkpoint để lặp lại.

## 4. Tìm đúng chỗ thay FFN và chỗ cần giữ hợp đồng

Đọc theo thứ tự tạo → gọi → thực thi.

1. [Decoder.__init__](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/transformer/decoder.py:99) tạo từng DecoderLayer và truyền PositionwiseFeedForward vào. Đây là nơi chọn FFN thường hay H-MoE cho decoder của thí nghiệm.
2. [DecoderLayer.forward](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/transformer/decoder_layer.py:58) thực hiện self-attention → cross-attention → feed_forward(x). Tại dòng 114, residual và dropout đã nằm bên ngoài expert. Hai nhóm expert cùng đọc x sau cross-attention.
3. [PositionwiseFeedForward.forward](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/transformer/positionwise_feed_forward.py:28) là ứng viên tái sử dụng cho từng expert. Nó chiếu D_dec → dunits → D_dec với ReLU và dropout. H-MoE phải trả hidden cùng shape và giữ đúng thứ tự token sau khi dispatch/gom lại.
4. [Decoder.forward_one_step và batch_score](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/transformer/decoder.py:153) là đường beam search. Với cache, layer chỉ tính query mới nhất rồi nối lại cache. Kiểm đầu ra bước cuối khi có/không có cache ở eval mode; giữ format state mà beam search dùng.
5. [add_sos_eos](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/nets/backend/transformer/add_sos_eos.py:12) pad decoder input bằng EOS, còn target output pad bằng −1. **Đề xuất** lấy mask token hợp lệ từ ys_out_pad != ignore_id cho loss và thống kê router. Cách này tính cả bước EOS thật. Điều kiện ys_in_pad != −1 sẽ đếm cả padding.

## 5. Đọc MoHAVE để thiết kế router và loss

Mở [MoHAVE.pdf](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/MoHAVE.pdf), Figure 3(c), §4.1–4.2, Eq. 9–15 và Appendix A.1–A.2. Vẽ tay đường đi của **một token** trước khi nghĩ đến cả batch.

- Mỗi intra-modal router chấm điểm bốn expert trong nhóm và chọn top-1. Hai expert được chọn nhận cùng x. Inter-modal router sinh hai trọng số mềm q_A, q_V; đầu ra là q_A × E_A(x) + q_V × E_V(x). Khi implement sparse dispatch, gom token theo ID expert rồi ghi kết quả về vị trí ban đầu.
- **Gradient suy ra từ Eq. 10:** transcript loss đi qua hai expert được chọn và trọng số mềm của inter-modal router. Chỉ số argmax là rời rạc. Khi chuẩn hóa một trọng số top-1 về 1 như trong paper, transcript loss không có đường gradient trực tiếp tới logits intra-modal qua phép chọn. Vì vậy cần giữ xác suất mềm *trước* top-1 để tính auxiliary losses. Kiểm riêng gradient với transcript loss và từng auxiliary loss trên batch nhỏ.
- **Load balancing** dùng tần suất chọn cứng và xác suất mềm trung bình trong từng nhóm trên token hợp lệ. **Load biasing** dùng trạng thái A-only/V-only thực sự đã đưa vào encoder để hướng inter-modal router về nhóm tương ứng; mẫu AV vẫn tham gia balancing. Xử lý rõ trường hợp batch thiếu A-only hoặc V-only. **Z-loss** phạt bình phương log-sum-exp của router logits; kiểm tính hữu hạn ở mixed precision.
- **Quyết định tích hợp:** FFN trả hidden cho residual, còn thống kê/loss router cần đường truyền từ từng layer về E2E trong cùng forward. Decoder hiện trả logits và mask. Thiết kế riêng đường train để cộng aux loss vào loss nhận dạng và log từng thành phần; giữ giao diện scorer/cache khi inference. Nếu giữ CTC, loss nhận dạng là tổ hợp CTC/attention hiện tại. Nếu bỏ CTC, cần sửa cả E2E.forward (đang gọi self.ctc trực tiếp) lẫn CTC scorer trong beam search.
- **Training của paper MoHAVE:** Appendix A.2 mô tả LRS3 120k bước, freeze encoder 90k rồi fine-tune 30k. Đó là tham chiếu cho một dataset khác. Batch size, lịch freeze, hệ số loss và kích thước expert cho ViCocktail cần được ghi như lựa chọn thí nghiệm.

## 6. Thứ tự triển khai và tiêu chí đi tiếp

| Phase sau khi đọc | Công việc | Có thể đi tiếp khi |
|---|---|---|
| A. Baseline inference | Dùng full checkpoint VI, tokenizer VI và test transform. Chạy vài clip rồi chấm WER theo điều kiện. | Ghi được reference, hypothesis, quy tắc chuẩn hóa tiếng Việt, beam size và CTC weight. Tách test gốc khỏi 8 tổ hợp SNR × số người nói nhiễu theo Table 2 ViCocktail. |
| B. Đường train tiếng Việt | Adapter ViCocktail, collator đã kiểm, encoder MuAViC English và decoder FFN thường. Dùng batch nhỏ trước. | Load encoder đúng; forward/backward hữu hạn; mô hình học được một tập rất nhỏ; save/load giữ kết quả khi eval. |
| C. H-MoE độc lập rồi ghép một layer | Test top-1 mỗi nhóm, tổng trọng số, gradient, sparse dispatch, padding và 3 trạng thái modality. Sau đó bật cho các decoder layer theo thiết kế. | Kết quả sparse khớp phép tính tham chiếu trên batch nhỏ; thêm padding không làm đổi thống kê; cache vẫn giải mã được. |
| D. Pilot GPU | Đọc [TrainingArguments](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/script/train.py:260) và [AVSRTrainer.get_eval_dataloader](/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail/src/custom_trainer.py:43). Kiểm fp16, gradient accumulation, tách collator validation, save/resume và cách chia shard giữa các worker/rank. | Đo peak memory cho một bước có optimizer trên **mỗi T4 16 GB**. Thử 2 GPU với expert không nhận token trên một rank; quyết định DDP unused parameters và cách tổng hợp thống kê theo số token. Resume chạy tiếp đúng global step và lịch LR. |
| E. Thí nghiệm chính | Cùng split, tokenizer, augmentation, init encoder, budget, cách decode và chấm WER cho dense và H-MoE. Ghi riêng mốc checkpoint VI công bố. | Có WER từng điều kiện và quy tắc lấy trung bình. Chênh với checkpoint công bố trả lời câu hỏi hiệu năng; chênh với dense train cùng recipe mới giúp đánh giá tác dụng của thay đổi decoder. |

**Điểm còn mở trước khi chốt thiết kế:** CTC trong train và decode, validation split, recipe augmentation, độ rộng expert, lịch freeze, cân bằng các loss và batch vừa bộ nhớ. Điểm chưa kiểm trên dữ liệu/trọng số thật gồm ý nghĩa length, alignment, tương thích state_dict, WER tái hiện và VRAM. Bản kế hoạch dựa trên đọc source, đối chiếu paper và kiểm file units local.
