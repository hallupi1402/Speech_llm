# AVSR tiếng Việt trên ViCocktail với decoder H-MoE (MoHAVE)

Update: 30/12/2026 · Branch: `exp/vi-moe-e3`

## 1. Tóm tắt

Mô hình E3 (encoder AV-HuBERT + decoder H-MoE theo MoHAVE) đã train khoảng 30.000 step trên ViCocktail. WER validation tốt nhất là **48,65%** ở step 28000, giảm từ 98,4% ở step 8000.

- **Mục tiêu:** đưa ý tưởng MoHAVE (Mixture of Hierarchical Audio-Visual Experts) vào bài toán nhận dạng tiếng nói tiếng Việt từ âm thanh và hình môi (AVSR) trên tập ViCocktail.
- **Đã làm:**
  - Dựng pipeline đọc ViCocktail kiểu streaming, có trộn tiếng người nói chen.
  - Cài lại decoder H-MoE: router 2 tầng, 4 expert audio và 4 expert visual, 3 loss phụ.
  - Train 30.150 step trên 2× GPU T4 (batch 64), khoảng 104 giờ.
- **Kết quả chính:**
  - WER giảm qua hầu hết các mốc đánh giá đến step 28000, thường 2–8 điểm mỗi 2000 step. Có một lần chững ở step 12000–14000. Tại step 30000, WER đứng ở khoảng 48,7%.
  - Router chưa phân biệt modality rõ: mẫu chỉ có video vẫn được dồn khoảng 60–80% về nhóm expert audio (mục 6.4).
- **Việc tiếp theo:**
  - Train thêm xem WER chững hay chỉ dao động.
  - Đánh giá trên 8 tập test của ViCocktail.
  - Xem lại cách router nhận gradient.

## 2. Bối cảnh và các thí nghiệm

E3 kiểm tra xem decoder dạng Mixture-of-Experts phân nhóm theo modality (MoHAVE) có giúp AVSR tiếng Việt trong môi trường nhiều người nói hay không. Ba thí nghiệm dùng chung encoder, dữ liệu và cách train. Chúng chỉ khác nhau ở đầu vào và decoder:

| Thí nghiệm | Đầu vào | Decoder |
| --- | --- | --- |
| E1 | Chỉ audio | FFN thường |
| E2 | Audio + video, modality dropout 25/25/50 | FFN thường |
| E3 | Audio + video, modality dropout 25/25/50 | H-MoE (MoHAVE) |


## 3. Dữ liệu ViCocktail

Dữ liệu là tập `nguyenvulebinh/ViCocktail` trên HuggingFace (revision `cbbfea2e`). Tập này được đọc kiểu streaming, nên không cần tải trước 107 GB về máy train.

### 3.1 Nguồn và cách chia (`src/vicocktail_mohave/data.py`)

- Tập train gồm 99 shard, từ `avvn-train-000000` đến `000098`. Mỗi mẫu là một video MP4 đã cắt sẵn vùng môi, kèm audio 16 kHz và transcript.
- Hàm `load_train_validation` đọc split train và xáo bằng bộ đệm 10.000 mẫu (seed 11). 1024 mẫu đầu được lấy làm validation, phần còn lại làm train.
- Hàm `validation_sample_ids` lưu ID của 1024 câu validation. Lớp `RankRows` trong `train.py` loại các ID này khỏi train ở mọi lượt dữ liệu, kể cả khi thứ tự xáo thay đổi.
- Mỗi GPU nhận một mẫu trong mỗi nhóm 2 mẫu liên tiếp, nên 2 GPU không bao giờ train trùng mẫu.

### 3.2 Tiền xử lý (`ViCocktailCollator`, dùng lại pipeline của AVSRCocktail)

- **Văn bản:** chuẩn hoá Unicode NFC, viết thường, bỏ dấu câu (`text.py`). Sau đó mã hoá bằng SentencePiece unigram 2048 token của ViCocktail.
- **Video:** chia cho 255, cắt ngẫu nhiên 88×88 (validation cắt giữa), che ngẫu nhiên một đoạn thời gian, chuẩn hoá với mean 0,421 và std 0,165. Khi train, video được lật ngang ngẫu nhiên với xác suất 50%.
- **Audio:** che ngẫu nhiên một đoạn thời gian, rồi tính filterbank và gộp 4 khung thành 1.

### 3.3 Trộn nhiễu khi train

- Tạo sẵn một pool 512 clip giọng nói sạch lấy từ tập train (`build_interference_audio_pool`). Pool được cache lại để cả quá trình train dùng cùng một pool.
- Mỗi mẫu train được trộn thêm 0, 1 hoặc 2 người nói khác, với xác suất 50%, 25% và 25%. SNR được chọn từ {−5, 0, 5, 10} dB, đúng các mức của bộ test ViCocktail.
- Sau đó cộng thêm nhiễu nền theo pipeline gốc.
- Validation không trộn nhiễu, nên WER validation trong báo cáo là WER trên audio sạch.

### 3.4 Tập test (chưa dùng)

Có 8 split, theo SNR {−5, 0, 5, 10} dB × 1 hoặc 2 người nói chen. Ví dụ: `test_snr_0_interferer_2`.

## 4. Mô hình và cài đặt MoHAVE

Mô hình có khoảng 858 triệu tham số, gồm 2 phần:
- encoder AV-HuBERT Large đã train sẵn, khoảng 325 triệu tham số, đang đóng băng;
- decoder Transformer 9 lớp mới, trong đó FFN của mỗi lớp được thay bằng một khối H-MoE. Cả 9 khối H-MoE có khoảng 655 triệu tham số.

### 4.1 Encoder (`model.py`, `Recognizer.__init__`)

- Dùng checkpoint `nguyenvulebinh/avhubert_encoder_large_muavic_en` (revision `dca9017`), nạp chặt (strict) vào model `E2E` của AVSRCocktail.
- Đặc trưng audio và video được nối theo chiều đặc trưng trước khi vào Transformer encoder.
- Encoder đóng băng đến step 90000. Sau đó encoder được mở để train, với learning rate bằng 1/10 của decoder.

### 4.2 Modality dropout (`_install_modality_mask`, `_sample_modalities`)

- Tắt modality dropout gốc của AV-HuBERT, thay bằng một mặt nạ cho từng mẫu: 25% chỉ giữ audio, 25% chỉ giữ video, 50% giữ cả hai.
- Tỉ lệ đo được khi train là 23% / 26% / 51%.
- Modality của mỗi mẫu được truyền xuống H-MoE để tính loss load-bias.

### 4.3 Decoder

Decoder có 9 lớp, chiều 1024, 16 head attention, FFN ẩn 3072. Loss là CE chuẩn hoá theo độ dài, không dùng CTC (`mtlalpha = 0`) và không dùng label smoothing.

### 4.4 Khối H-MoE (`hmoe.py`, `HierarchicalMoE`)

- **Hai nhóm expert:** 4 expert audio và 4 expert visual. Mỗi expert là một FFN 1024 → 3072 → 1024 với ReLU.
- **Router trong nhóm:** mỗi token chọn đúng 1 expert trong mỗi nhóm (top-1 theo argmax).
- **Router giữa nhóm:** softmax 2 chiều, cho ra trọng số trộn giữa đầu ra audio và đầu ra visual của token đó.
- Các router đều là lớp tuyến tính không bias, tính bằng FP32 để ổn định.
- Mỗi token chỉ đi qua 2 expert. Vì vậy chi phí tính toán chỉ gấp khoảng 2 lần FFN thường, dù số tham số gấp 8 lần.

```latex
y = g_a(x)\,E^{a}_{i^*}(x) + g_v(x)\,E^{v}_{j^*}(x), \quad (g_a, g_v) = \mathrm{softmax}(W_g x), \quad i^* = \arg\max W_a x, \quad j^* = \arg\max W_v x
```

### 4.5 Các loss phụ (`_losses`)

Các loss này tính trên token hợp lệ, rồi lấy trung bình qua 9 lớp (`aggregate_router_losses`).

- **Load balance** (cho từng nhóm): N · Σ fᵢ · P̄ᵢ, với fᵢ là tỉ lệ token chọn expert i và P̄ᵢ là xác suất router trung bình. Loss nhỏ nhất, bằng 1, khi các expert được dùng đều nhau.
- **Load bias** (cho từng nhóm): với mẫu chỉ có audio, phạt khi router giữa nhóm không dồn về nhóm audio, và ngược lại với mẫu chỉ có video. Công thức: 1 − (tỉ lệ token chọn đúng nhóm) × (xác suất trung bình của nhóm đó).
- **Router z-loss:** trung bình của (logsumexp logits)² cho router giữa nhóm và 2 router trong nhóm, để giữ logits không phình to.

```latex
\mathcal{L} = \mathcal{L}_{CE} + 0.01\,(\mathcal{L}^{a}_{bal} + \mathcal{L}^{v}_{bal}) + 0.01\,(\mathcal{L}^{a}_{bias} + \mathcal{L}^{v}_{bias}) + 0.001\,\tfrac{1}{3}(z_{inter} + z_{a} + z_{v})
```

**Lưu ý về cài đặt:** router trong nhóm chỉ nhận gradient từ loss balance và z-loss. Lý do là đầu ra không nhân với xác suất của expert được chọn. Như vậy, việc chọn expert nào không được học từ loss nhận dạng. Điểm này cần đối chiếu lại với bài MoHAVE (xem mục 6.4).

## 5. Quy trình train

### 5.1 Cấu hình (`configs/experiments.yaml`)

| Tham số | Giá trị |
| --- | --- |
| Batch hiệu dụng | 64 clip (1 clip/GPU × 2 GPU × 32 lần tích luỹ gradient) |
| Optimizer | AdamW, betas (0,9; 0,999), weight decay 0 |
| Learning rate | decoder 1e-4, encoder 1e-5 (khi mở) |
| Lịch learning rate | warmup 4000 step, sau đó giảm dần đến step 120000 (ở step 27000 còn 8,2e-5) |
| Đóng băng encoder | đến step 90000 |
| Lưu checkpoint / đánh giá | mỗi 250 step / mỗi 2000 step |
| Giải mã khi đánh giá | beam search, beam 3, trên 1024 câu validation |
| Phần cứng | 2× NVIDIA T4 16 GB, khoảng 12,4 giây/step, khoảng 13 GB VRAM mỗi GPU |

### 5.2 Quá trình train

| Mục | Giá trị |
| --- | --- |
| Số step đã train | 30.150 |
| Số clip đã xử lý | khoảng 1,93 triệu (30.150 step × 64 clip) |
| Số lượt qua tập train | khoảng 10 lượt (ước tính khoảng 190 nghìn clip mỗi lượt) |
| Số frame audio-video đã train | khoảng 218 triệu (đếm đến step 27000) |
| Thời gian train | khoảng 104 giờ (30.150 step × 12,4 giây) |

Mỗi lượt qua tập train dùng một thứ tự xáo mới. 1024 câu validation luôn bị loại khỏi train.

## 6. Kết quả

### 6.1 WER validation theo step

WER đo trên 1024 câu validation sạch, giải mã beam 3.

| Step | WER (%) | Step | WER (%) |
| --- | --- | --- | --- |
| 4000 | 118,2 | 18000 | 66,3 |
| 6000 | 104,3 | 20000 | 61,5 |
| 8000 | 98,4 | 22000 | 56,0 |
| 10000 | 86,6 | 24000 | 53,9 |
| 12000 | 79,8 | 26000 | 50,5 |
| 14000 | 79,0 | **28000** | **48,65** |
| 16000 | 71,0 | 30000 | 48,7 |

- WER trên 100% ở giai đoạn đầu là vì mô hình sinh thừa từ và lặp cụm từ.
- Từ step 8000 đến 28000, WER giảm đều. Có 2 lần chững ngắn: từ 12000 sang 14000, và từ 28000 sang 30000.

### 6.2 Train loss

Train loss trung bình mỗi 2000 step giảm đều, chưa thấy dấu hiệu overfit:

| Đến step | 4000 | 8000 | 12000 | 16000 | 20000 | 24000 | 28000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Loss | 4,14 | 3,53 | 3,04 | 2,76 | 2,56 | 2,39 | 2,22 |

Ở các step gần đây, loss CE chiếm gần hết loss tổng (2,32 trên 2,34). Các loss phụ sau khi nhân trọng số chỉ khoảng 0,02.

### 6.3 Câu mẫu

Dưới đây là 3 câu cố định trong validation, so giữa step 8000 và step 26000.

| Câu đúng | Step 8000 | Step 26000 |
| --- | --- | --- |
| nếu như bạn cảm thấy có một cái sự kết hợp hài hòa thì bạn cứ nói chuyện thôi nhưng mà bạn | nếu như mà các bạn cảm thấy có một cái sự thay đổi mới có một cái sự thay đổi nhưng mà bạn | nếu như mà cảm thấy có một cái sự kết hợp hài hòa thì bạn cứ nói chuyện thôi nhưng mà bạn |
| thanh kiu anh nhiều nha | ừ ừ dạ dạ | anh yêu anh nhiều nha |
| bạn đạp xe đạp như này các bạn đạp khoảng hai chục cái sau đấy các bạn nghỉ … | các bạn hãy đặt câu hỏi các bạn hãy đặt câu hỏi … (lặp lại nhiều lần) | mình đạp xe đạp như thế các bạn đặt câu hỏi hai chục cái sau đấy các bạn … |

Trên bộ 20 câu mẫu cố định, kết quả thay đổi như sau:
- tỉ lệ từ đúng tăng từ 40% ở step 8000 lên 65% ở step 26000;
- tỉ lệ lặp 3-gram giảm từ 17,5% xuống 3%.

Lỗi còn lại tập trung ở câu ngắn, từ mượn phiên âm ("thanh kiu", "vi sờ rì mai đờ") và tên riêng.

### 6.4 Hoạt động của router

Số liệu dưới đây là trung bình trên các step 26000–27150, lấy từ `metrics.jsonl` (`train/router/layer_*`).

**Mức dùng expert trong nhóm là đều:** mỗi expert nhận khoảng 23–27% số token trong nhóm của nó, ở mọi lớp. Loss balance ở mức 1,001, sát mức tối ưu 1. Không có expert nào bị bỏ.

**Router giữa nhóm chưa phân biệt modality:** bảng dưới là trọng số trung bình mà router dành cho nhóm audio, tách theo loại mẫu.

| Lớp decoder | Mẫu chỉ audio | Mẫu chỉ video | Mẫu audio + video |
| --- | --- | --- | --- |
| 0 | 0,63 | 0,60 | 0,63 |
| 4 | 0,79 | 0,80 | 0,81 |
| 8 | 0,77 | 0,76 | 0,76 |

- Lý tưởng theo MoHAVE: mẫu chỉ audio dồn về nhóm audio (gần 1), mẫu chỉ video dồn về nhóm visual (gần 0).
- Thực tế: router dành cho nhóm audio cùng một tỉ lệ cho cả 3 loại mẫu. Loss load-bias của nhóm visual vẫn ở khoảng 0,2–0,25, chưa giảm về 0.
- Hai giả thuyết cần kiểm tra:
  1. Trọng số 0,01 của loss load-bias quá nhỏ so với loss CE (khoảng 2,3), nên không đủ kéo router.
  2. Router trong nhóm không nhận gradient từ loss nhận dạng (mục 4.5), nên việc phân chuyên môn giữa các expert chủ yếu do loss balance quyết định.

## 7. Phụ lục: vị trí code và dữ liệu

Code: [hallupi1402/Speech_llm, nhánh `exp/vi-moe-e3`, thư mục `hmoe-vicocktail`](https://github.com/hallupi1402/Speech_llm/tree/exp/vi-moe-e3/hmoe-vicocktail). Các đường dẫn trong bảng tính từ thư mục này.

| Nội dung | Vị trí |
| --- | --- |
| Đọc dữ liệu, trộn nhiễu, collator | `src/vicocktail_mohave/data.py` |
| Mô hình, modality dropout, tổng hợp loss | `src/vicocktail_mohave/model.py` |
| Khối H-MoE và loss router | `src/vicocktail_mohave/hmoe.py` |
| Vòng train, chia dữ liệu theo GPU | `src/vicocktail_mohave/train.py` |
| Đánh giá WER | `src/vicocktail_mohave/evaluate.py` |
| Cấu hình | `configs/experiments.yaml` |
| Checkpoint, metrics, câu mẫu | `artifacts/kaggle-e3/*/runs/E3/` |
