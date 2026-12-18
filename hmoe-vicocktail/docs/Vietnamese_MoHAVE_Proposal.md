# Research Proposal — Vietnamese MoHAVE

**English title:** Cross-Lingual Adaptation of MoHAVE for Robust Vietnamese Audio-Visual Speech Recognition in Cocktail Party Scenarios  
**Tên tiếng Việt:** Tái triển khai và thích nghi MoHAVE cho nhận dạng lời nói tiếng Việt trong môi trường có nhiều người nói.  
**Trạng thái:** Đề xuất nghiên cứu, chưa có kết quả thực nghiệm cho mô hình mới.  
**Ngày rà soát tài liệu:** 08/12/2026.

## 1. Tóm tắt đề xuất

Tái triển khai MoHAVE (ICML 2025), sử dụng trọng số encoder AV-HuBERT Large từ checkpoint MuAViC English AVSR (2023), xây dựng Transformer decoder chứa Hierarchical Mixture-of-Experts (H-MoE) ngay từ đầu và huấn luyện trên ViCocktail (Interspeech 2025). Đánh giá trên chín điều kiện kiểm thử chính thức của ViCocktail, với baseline chính là mô hình không sử dụng vision feature và đối chứng AVSR sử dụng FFN thông thường.

Mục tiêu là kiểm chứng khả năng chuyển giao kiến trúc MoHAVE sang tiếng Việt, lợi ích của khẩu hình và hiệu quả của H-MoE trong điều kiện lời nói chồng lấn. Nghiên cứu không tuyên bố H-MoE là kiến trúc mới. Chưa đưa PhoWhisper, tone-aware loss hoặc các cải tiến khác vào phạm vi chính.

## 2. Problem Statement

Khi nhiều người nói đồng thời, ASR chỉ dựa vào âm thanh có thể nhận nhầm lời của người nói chen. AVSR bổ sung video vùng miệng của người mục tiêu để giúp nhận dạng đúng người.

- **Input:** âm thanh hỗn hợp và video vùng miệng của người mục tiêu, đã đồng bộ thời gian.
- **Output:** transcript tiếng Việt của người mục tiêu, không phải transcript của tất cả người nói.
- **Metric chính:** WER (Word Error Rate), càng thấp càng tốt.

ViCocktail công bố AV1 với Average WER 12.78%, trong khi A3 (audio-only, cùng họ AV-HuBERT) đạt 38.78%. Ở điều kiện −5 dB với hai người nói chen, hai mốc lần lượt là 18.39% và 57.67% [2, Table 2]. Các con số này là kết quả công bố, không phải kết quả chạy lại trong nghiên cứu này.

MoHAVE đã nghiên cứu sparse experts và routing phân cấp trên LRS3 và MuAViC. Tiếng Việt không thuộc các ngôn ngữ được đánh giá trong paper [1, §5]. Vì vậy, hiệu quả khi chuyển giao sang ViCocktail là câu hỏi cần thực nghiệm.

## 3. Research Questions and Hypotheses

| ID | Câu hỏi | Giả thuyết cần kiểm chứng |
|---|---|---|
| RQ1 (chính) | Vision feature có cải thiện nhận dạng tiếng Việt khi có người nói chen không? | Mô hình AVSR có WER thấp hơn audio-only, đặc biệt ở SNR thấp. |
| RQ2 | H-MoE có cải thiện WER so với decoder FFN thông thường không? | AVSR + H-MoE giảm WER so với AVSR + FFN cùng thiết lập. |
| RQ3 | Router có thích nghi với độ tin cậy của audio/visual không? | Trọng số visual group có xu hướng tăng khi âm thanh người mục tiêu bị che lấp. |

Đây là giả thuyết, không phải kết luận đã được chứng minh trên tiếng Việt. Nếu H-MoE không cải thiện WER, vẫn báo cáo kết quả và phân tích nguyên nhân.

## 4. Lựa chọn checkpoint và source code

### 4.1. Checkpoint khởi tạo

**Chọn MuAViC English AVSR**, không chọn checkpoint AV1 tiếng Việt đã train xong.

| Thành phần | Nguồn / quyết định |
|---|---|
| Encoder | AV-HuBERT Large từ MuAViC English AVSR |
| Trọng số encoder | Nạp từ checkpoint tiếng Anh |
| Decoder attention, embeddings, output head | Khởi tạo mới cho tiếng Việt |
| H-MoE experts và routers | Tự implement, khởi tạo mới |
| Tokenizer | SentencePiece tiếng Việt, dùng chung giữa các đối chứng |

MuAViC cung cấp checkpoint AVSR English ở hàng `AVSR / en` trong bảng Models [3]. ViCocktail §3.2 xác nhận dùng encoder MuAViC English (436 giờ) hoặc multilingual (708 giờ, tám ngôn ngữ). Cả hai xuất phát từ AV-HuBERT Large; AV1 là nhánh English [2].

- [MuAViC official — Models](https://github.com/facebookresearch/muavic#models)
- [Checkpoint English AVSR — checkpoint_best.pt](https://dl.fbaipublicfiles.com/muavic/models/en_avsr/checkpoint_best.pt)
- [Bản Hugging Face do tác giả ViCocktail công bố](https://huggingface.co/nguyenvulebinh/AV-HuBERT-MuAViC-en) — phương án thay thế nếu xác minh được mapping trọng số và cấu hình.

**Phân biệt với MoHAVE gốc:** thí nghiệm LRS3 khởi tạo encoder từ AV-HuBERT pretrained, còn thí nghiệm MuAViC đa ngôn ngữ sử dụng multilingual AV-HuBERT của Choi et al. (2024). Việc chọn MuAViC English đã train AVSR là quyết định thích nghi của đề tài, không phải cấu hình nguyên bản của MoHAVE [1, §5.1, Appendix A.2–A.3].

### 4.2. Vì sao không lấy AV1 rồi thay FFN?

MoHAVE Appendix D.5, Table 10 so sánh huấn luyện decoder H-MoE ngay từ đầu với decoder uptraining (chuyển đổi sau khi train Transformer thông thường). Cả hai đạt 5.8% N-WER và 1.8% C-WER trên thiết lập được báo cáo; uptraining thêm 120K bước không đem lại cải thiện, và các lượt ngắn hơn có thể làm giảm hiệu suất. Đây là kết quả của cấu hình Base theo đối chiếu Table 2, không phải kết quả trên ViCocktail [1].

Do đó, hướng chính chọn H-MoE ngay từ đầu. Uptraining AV1 vẫn có thể là thí nghiệm phụ, nhưng không phải điều kiện bắt buộc.

### 4.3. Repository sử dụng

| Repository | Phần tận dụng |
|---|---|
| [AV-HuBERT](https://github.com/facebookresearch/av_hubert) | Frontend, encoder, Transformer decoder |
| [MuAViC](https://github.com/facebookresearch/muavic) | Checkpoint, hướng dẫn Fairseq, train/decode |
| [AV-HuBERT branch muavic](https://github.com/facebookresearch/av_hubert/tree/muavic) | Phiên bản được MuAViC README chỉ định |
| [ViCocktail](https://github.com/nguyenvulebinh/viCocktail) | Pipeline dữ liệu và đánh giá, nếu truy cập được |
| [Switch Transformer](https://github.com/huggingface/transformers/tree/main/src/transformers/models/switch_transformers) | Tham khảo sparse dispatch, không sao chép routing thay cho MoHAVE |
| [MoHAVE full paper](https://arxiv.org/html/2502.10447v2) | Đặc tả chính cho H-MoE |

Qua trang tác giả, ICML và tìm kiếm công khai, chưa tìm thấy repository/checkpoint MoHAVE chính thức. Không khẳng định tuyệt đối rằng không tồn tại. MuAViC repository đã được archive ngày 17/07/2025 và README ghi CC BY-NC 4.0; cần kiểm tra điều khoản từng checkpoint, code và dữ liệu trước khi phân phối sản phẩm. Chưa tải file checkpoint thành công trong phiên rà soát; branch `muavic` và repository ViCocktail không mở được bằng công cụ web, dù được nguồn chính thức dẫn tới.

## 5. Proposed Architecture

### 5.1. Kiến trúc tổng thể

```mermaid
flowchart TD
    A[Mixed audio] --> AF[Audio feature extractor]
    V[Target mouth video] --> VF[Visual feature extractor]
    AF --> F[Audio-visual fusion]
    VF --> F
    F --> E[AV-HuBERT Large encoder - MuAViC English]
    E --> CA[Cross-attention]
    T[Previous Vietnamese tokens] --> SA[Masked self-attention]
    SA --> CA
    CA --> M[H-MoE replacing FFN]
    M --> O[Token prediction head]
    O --> R[Vietnamese transcript]
```

Sơ đồ giản lược một decoder layer; trên thực tế lặp 9 layers, kèm residual connections, normalization và positional embeddings. Các experts nhận hidden state của decoder, không nhận trực tiếp waveform hoặc video.

### 5.2. Encoder

Dùng nguyên frontend và Transformer encoder tương thích checkpoint. Giữ nguyên cơ chế fusion của backbone. Cấu hình Large: 24 encoder layers; số chiều 1024 và 16 attention heads là cấu hình backbone dự kiến, cần đối chiếu với config thực tế khi load. Dạng tensor chuẩn hóa trong adapter đề xuất: `H: [B, T, 1024]` (Fairseq có thể dùng layout nội bộ khác).

### 5.3. Decoder

MoHAVE-Large có 9 decoder layers; mỗi layer giữ self-attention và cross-attention, thay FFN bằng H-MoE [1, §5.1, Appendix A.1].

```text
Token embedding + positional embedding
    → Masked Self-Attention
    → Encoder–Decoder Cross-Attention
    → H-MoE (thay FFN)
    → Residual / LayerNorm theo backbone
    → Lặp qua các decoder layers
    → Linear projection + token probabilities
```

Đề xuất dùng cấu hình decoder Large tương thích backbone, kiểm tra `decoder_embed_dim`, `decoder_ffn_embed_dim`, số attention heads, activation và normalization từ config gốc trước khi khóa hyperparameters. Không tự mặc định mọi chiều của decoder bằng chiều encoder nếu checkpoint/config không xác nhận.

**Quyết định:** phiên bản đầu dùng sequence-to-sequence CE và auxiliary losses, không bổ sung CTC; đối chứng FFN cũng dùng cùng objective. AV1 có CTC/Attention và 6 decoder layers nên chỉ dùng làm mốc bên ngoài, không xem là đối chứng duy nhất để quy kết hiệu quả H-MoE.

## 6. H-MoE — Đặc tả triển khai

### 6.1. Thành phần của mỗi block

```mermaid
flowchart TD
    X[Decoder hidden state x] --> G[Inter-modal router: qA, qV]
    X --> AR[Audio intra-modal router]
    X --> VR[Visual intra-modal router]
    AR --> AE[Top-1 trong 4 audio FFN experts]
    VR --> VE[Top-1 trong 4 visual FFN experts]
    AE --> S[Weighted sum]
    VE --> S
    G --> S
    S --> Y[Output hidden state]
```

Mỗi block có 8 experts (4 audio, 4 visual), 3 routers, 2 expert được kích hoạt trên mỗi token. Theo §4.1, cả hai nhóm vẫn xử lý token kể cả khi một modality bị drop; đây là soft hierarchical routing, khác hard routing trong §3.2 [1].

### 6.2. Expert và routing

Ký hiệu `x` là một hidden vector sau attention. Mỗi expert có cấu trúc FFN hai lớp tuyến tính, với activation theo cấu hình decoder:

$$E_{ij}(x)=W_{2,ij}\,\sigma(W_{1,ij}x+b_{1,ij})+b_{2,ij}.$$

Với hai nhóm $i\in\{A,V\}$, inter-modal router tính:

$$q=\operatorname{softmax}(V_r x).$$

Hai intra-modal routers tính phân phối trên bốn experts tương ứng:

$$p_i=\operatorname{softmax}(W_r^i x),\qquad j_i=\arg\max_j p_{ij}.$$

Vì chọn một expert mỗi nhóm, trọng số intra-modal sau chuẩn hóa là 1. Output theo Eq. (9)–(10), với cả hai nhóm được kích hoạt:

$$y=q_A E_{A,j_A}(x)+q_V E_{V,j_V}(x).$$

Không nhân thêm xác suất top-1 chưa chuẩn hóa vào output nếu mục tiêu là bám sát công thức paper. Không dùng SNR trực tiếp để đặt trọng số router.

### 6.3. Pseudocode (đề xuất, không phải code tác giả)

```python
# x: [N_valid_tokens, d_model]
# Experts are independently parameterized FFNs.
q = softmax(group_router(x).float(), dim=-1)
p_a = softmax(audio_router(x).float(), dim=-1)
p_v = softmax(visual_router(x).float(), dim=-1)
idx_a = p_a.argmax(dim=-1)
idx_v = p_v.argmax(dim=-1)

# sparse_dispatch executes each expert only on assigned tokens
out_a = sparse_dispatch(x, idx_a, audio_experts)
out_v = sparse_dispatch(x, idx_v, visual_experts)
y = q[:, 0:1] * out_a + q[:, 1:2] * out_v
```

Lưu router logits, soft probabilities và assignments để tính auxiliary losses. Xử lý padding bằng mask, trả lại tensor đúng layout decoder. Không chạy toàn bộ tám FFN rồi mới mask output trong bản benchmark hiệu năng. Kiểm tra gradient: `argmax` không khả vi; với top-1 đã chuẩn hóa, CE không tự truyền gradient thông qua lựa chọn intra-modal. Intra-modal router có tín hiệu từ auxiliary losses; nếu thay đổi bằng straight-through estimator hoặc trọng số khác, phải báo cáo rõ là biến thể.

## 7. Training Objective

Các công thức sau dùng ký hiệu của paper [1, Eq. (3)–(6), (11), (14)–(15)], viết lại để phục vụ implementation.

$$L_{\mathrm{total}}=L_{\mathrm{CE}}+0.01L_B+0.01L_S+0.001L_Z.$$

### 7.1. Cross-entropy

Dự đoán token tiếp theo từ prefix ground truth trong training (teacher forcing); bỏ qua padding token. Khi inference, decoder tự sinh token và kết thúc theo EOS. Dùng tokenizer/dictionary tiếng Việt thay cho tokenizer tiếng Anh.

### 7.2. Load balancing loss

Với $N$ token hợp lệ và mỗi nhóm $i$, đặt $f_{ij}$ là tỷ lệ top-1 assignment và $P_{ij}$ là xác suất trung bình của expert $j$:

$$f_{ij}=\frac{1}{N}\sum_x \mathbf{1}[j_i(x)=j],\qquad P_{ij}=\frac{1}{N}\sum_x p_{ij}(x).$$

$$L_B=4\sum_j f_{Aj}P_{Aj}+4\sum_j f_{Vj}P_{Vj}.$$

Tính trên toàn bộ token hợp lệ, bao gồm cả audio-only, video-only và audio-visual.

### 7.3. Load biasing loss

Gọi $\mathcal A$ và $\mathcal V$ lần lượt là tập token của mẫu chỉ có audio và chỉ có video. Với tập $M$, $g_i^M$ là tỷ lệ group i có xác suất lớn nhất, $Q_i^M$ là trung bình xác suất q_i. Paper định nghĩa:

$$L_S=(1-g_A^{\mathcal A}Q_A^{\mathcal A})+(1-g_V^{\mathcal V}Q_V^{\mathcal V}).$$

Không đưa token từ mẫu đầy đủ hai modality vào loss này. Đề xuất nếu một tập rỗng thì bỏ qua số hạng tương ứng, tránh chia cho 0; theo dõi tần suất batch rỗng. Không thay bằng hard group routing hoặc loss classification khác mà không ghi rõ.

### 7.4. Router z-loss

Cho logits $h$ của một router, công thức Eq. (6):

$$L_Z(h)=\frac{1}{N}\sum_x\left(\log\sum_j\exp h_j(x)\right)^2.$$

Dùng `logsumexp` ổn định số học. Phạm vi áp dụng z-loss cho từng router và cách tổng hợp qua 9 layers không được mô tả đủ chi tiết để tái lập bit-for-bit. Đề xuất ban đầu: tính cho ba routers, lấy trung bình giữa routers và layers; lấy trung bình layer đối với $L_B,L_S$. Ghi rõ lựa chọn và kiểm tra scale/gradient trong pilot. Các hệ số 0.01/0.01/0.001 là của paper, không phải hệ số đã tối ưu trên ViCocktail.

## 8. Dataset and Preprocessing

### 8.1. ViCocktail

| Split | Thời lượng | Số utterances | Nhãn |
|---|---:|---:|---|
| Train | 269 h | 194,073 | Tạo tự động bằng Wav2Vec2 |
| Test gốc | khoảng 2 h | 1,167 | Gán thủ công |

Nguồn: [2, Table 1, §2.1]. Test gốc đã có thể chứa nhiễu tự nhiên; không gọi đây là tập hoàn toàn sạch. Hugging Face dataset hiển thị WebDataset, 10 splits (train và 9 test) [4]. Không nhân số test lên rồi coi chúng là các utterances độc lập.

### 8.2. Data adapter

1. Đọc shard WebDataset, giải mã video, audio và UTF-8 label; kiểm tra schema file thực tế trước khi triển khai.
2. Dùng audio 16 kHz và video mouth ROI. Paper ViCocktail sử dụng ROI 96×96; kích thước crop cuối cùng phải theo frontend checkpoint. Không nhầm kích thước ROI với tensor đầu vào sau crop.
3. Áp dụng frontend AV-HuBERT tương thích MuAViC: kiểm tra feature stacking, frame rate, normalization và padding; đồng bộ audio-video.
4. Chuẩn hóa transcript Unicode NFC, giữ dấu tiếng Việt; dùng quy tắc thống nhất cho chữ hoa, dấu câu và khoảng trắng.
5. Dùng SentencePiece tiếng Việt. ViCocktail báo cáo vocabulary 2057; đề xuất dùng lại tokenizer công bố nếu phù hợp, hoặc huấn luyện trên train-only và giữ cố định cho mọi model. Không dùng transcript test để xây tokenizer.
6. Tách validation từ train theo video nguồn/người nói nếu metadata cho phép, ghi manifest và seed. Không dùng chín test splits để tuning.

### 8.3. Noise augmentation

ViCocktail thêm tối đa hai người nói chen ở các mức SNR −5, 0, 5, 10 dB [2, §3.1]. Dùng chính pipeline gốc khi truy cập được; nếu không, xây mixer tương đương và ghi rõ cách chọn interference, căn thời lượng, đo RMS, scale, chống clipping, seed và xác suất lấy mẫu.

- Chỉ trộn clip từ train cho training và từ validation cho validation theo manifest độc lập.
- Video và nhãn giữ nguyên của người mục tiêu.
- Không trộn lại các test split đã được tạo sẵn.
- Ghi rõ SNR tính theo tổng năng lượng người chen hay từng nguồn; kiểm tra trước khi đánh giá.
- Giữ cùng lịch noise augmentation giữa các đối chứng.

### 8.4. Modality dropout

MoHAVE đề cập xác suất 25% khi drop audio hoặc video [1, Appendix A.1]. Paper không mô tả đầy đủ chi tiết sampler để khẳng định xác suất mỗi chế độ. Lịch khởi đầu đề xuất: 50% AV, 25% audio-only, 25% visual-only; không drop cả hai. Zero-out modality tương ứng theo đúng điểm xử lý của encoder. Lưu modality mask thực tế để tính $L_S$.

Áp dụng lịch này cho H-MoE và AVSR FFN đối chứng. Audio-only baseline huấn luyện riêng không dùng visual ở bất kỳ bước nào, không áp dụng visual-only dropout.

## 9. Training Strategy

| Stage | Encoder | Decoder | Mục đích |
|---|---|---|---|
| 0 | Load MuAViC English | Khởi tạo | Kiểm tra code và dữ liệu |
| 1 | Freeze | Train | Học sinh tiếng Việt và routing |
| 2 | Unfreeze | Train tiếp | Thích nghi end-to-end |
| 3 | Checkpoint tốt nhất theo validation | Inference | Đánh giá chính thức |

### Stage 0 — Initialization and pilot

- Pin revision source code, config, dataset và tokenizer; ghi phiên bản CUDA/PyTorch/Fairseq.
- Chỉ load encoder weights; kiểm tra missing/unexpected keys và tỷ lệ trọng số được nạp. Không silently bỏ qua lỗi mismatch.
- Kiểm tra forward/backward trên batch nhỏ, overfit 16–32 mẫu train (đề xuất), thử ba modality modes.
- Kiểm tra loss hữu hạn, gradient router, expert selection histogram và khả năng save/resume.
- Đo VRAM, thời gian/step và validation WER; pilot không đủ để kết luận hiệu quả cuối cùng.

### Stage 1 — Decoder training

Freeze encoder (không update trọng số), huấn luyện embeddings, self/cross-attention, experts, routers và output head. Chốt cả hành vi dropout/BatchNorm của encoder frozen; `requires_grad=False` không tự động chuyển sang `eval()`. Chọn theo quy trình có kiểm soát cho cả baseline. Dùng CE, auxiliary losses và modality dropout theo cấu hình đã chọn.

### Stage 2 — End-to-end fine-tuning

Unfreeze encoder, tiếp tục huấn luyện decoder. Cân nhắc learning rate encoder thấp hơn decoder nếu validation cho thấy cần; áp dụng cùng chính sách cho đối chứng. Cập nhật optimizer parameter groups khi unfreeze; kiểm tra gradient encoder thực sự khác 0.

### Hyperparameters và lịch train

| Thông số | MoHAVE paper | Đề xuất ViCocktail |
|---|---|---|
| Optimizer | Adam (LRS3) | Adam, kiểm tra config |
| Peak LR | 5e-4 (LRS3) | Tuning trên validation; không mặc định dùng nguyên |
| LR schedule | Warmup + polynomial decay | Theo pipeline tương thích |
| LRS3 freeze / tổng | 90K / 120K steps | **Chọn cho ViCocktail** vì cùng dạng bài AVSR một ngôn ngữ, đánh giá độ bền với nhiễu |
| MuAViC freeze / tổng | 10K / 120K steps | Khác benchmark; không dùng lịch này cho cấu hình hiện tại |
| LRS3 batch | 8,000 AV frames / step | Chốt bằng pilot theo effective frames/step |
| Precision | Không lấy làm giả định | FP16/BF16 tùy GPU |
| Checkpoint selection | — | Macro validation WER; chốt trước khi test |

Nguồn lịch gốc: [1, Appendix A.2–A.3]. Đề xuất thử LR decoder 1e-4 và 5e-4 trên pilot nhỏ; chỉ là điểm khởi đầu. Số steps, batch size, warmup và learning rate cuối cùng chưa chốt. Cần báo cáo số optimizer updates, tổng giờ/frames đã xử lý, seed và ngân sách compute, không chỉ số epochs.

## 10. Experimental Design

### 10.1. Các model bắt buộc

| ID | Model | Audio | Vision | Decoder | Training |
|---|---|---|---|---|---|
| E1 | Audio-only baseline (chính) | Có | Không | FFN | Train riêng từ MuAViC English |
| E2 | AVSR FFN control | Có | Có | FFN | Train riêng từ cùng checkpoint |
| E3 | Vietnamese MoHAVE | Có | Có | H-MoE | Train riêng từ cùng checkpoint |
| E4 | E3, tắt video tại inference | Có | Không | H-MoE | Dùng chính checkpoint E3, không train lại |

A3 và AV1 công bố là mốc tham chiếu ngoài (khác CTC/Attention và cấu hình decoder). E4 là ablation inference, không thay thế baseline audio-only được huấn luyện riêng.

| Phép so sánh | Điều cần kiểm chứng |
|---|---|
| E1 vs E2 | Lợi ích vision trong họ FFN |
| E2 vs E3 | Hiệu quả thay FFN bằng H-MoE cùng quy trình |
| E1 vs E3 | Cải thiện tổng thể so với baseline chính |
| E3 vs E4 | Đóng góp video tại inference với cùng model |

### 10.2. Các ablation mở rộng (nếu đủ tài nguyên)

- MoHAVE không load biasing loss, kiểm chứng vai trò chuyên biệt hóa group.
- Sparse flat MoE 8 experts, top-2; so với H-MoE để tách tác động phân cấp khỏi tăng capacity.
- H-MoE fixed group weights 0.5/0.5 tại inference, kiểm tra lợi ích dynamic weighting.
- AVSR FFN không modality dropout, kiểm tra ảnh hưởng regularization.
- Audio-only H-MoE huấn luyện riêng nếu cần; phải ghi rõ cách sửa auxiliary losses vì không có mẫu visual-only. Không gọi đó là MoHAVE nguyên bản.

### 10.3. Điều kiện công bằng

Dùng cùng data split, tokenizer, nguồn encoder, non-FFN decoder dimensions, noise augmentation, effective training exposure, checkpoint selection và decoding. Các model AVSR dùng cùng modality dropout. E1 phải loại bỏ visual thật sự (không sử dụng video khi train hoặc inference); nếu bỏ fusion layer làm thay đổi mapping encoder, mô tả chính xác các trọng số được giữ/nạp. Để đo H-MoE, E2/E3 phải có cùng số layer, objective nhận dạng và lịch unfreeze. Ghi nhận H-MoE tăng tổng số tham số và compute; không quy toàn bộ cải thiện cho routing nếu chưa có flat-MoE control. Ưu tiên ít nhất 3 seeds khi tài nguyên cho phép; nếu chỉ một seed thì nêu hạn chế.

## 11. Evaluation Protocol

### 11.1. Metrics

$$WER=100\frac{S+D+I}{N}$$

S: substitution, D: deletion, I: insertion, N: số đơn vị từ tham chiếu. Với tiếng Việt cần ghi rõ quy tắc tách theo khoảng trắng/âm tiết của benchmark và không tự thay sang word segmentation khác. CER dùng đơn vị ký tự với quy tắc chuẩn hóa được khóa trước. Báo cáo WER từng điều kiện và macro average của chín WER; relative WER reduction = (WER_baseline − WER_model) / WER_baseline × 100%.

### 11.2. Bảng benchmark

Giá trị A3/AV1 được đối chiếu trực tiếp với Table 2 ViCocktail [2]. Các cột E1/E2/E3 chưa có kết quả.

| SNR (dB) | Người chen | A3 (%) | AV1 (%) | E1 | E2 | E3 |
|---|---:|---:|---:|---|---|---|
| Gốc (∞) | 0 | 12.55 | 9.40 | — | — | — |
| 10 | 1 | 38.78 | 10.97 | — | — | — |
| 10 | 2 | 38.25 | 10.96 | — | — | — |
| 5 | 1 | 42.26 | 12.12 | — | — | — |
| 5 | 2 | 48.55 | 13.19 | — | — | — |
| 0 | 1 | 32.46 | 11.82 | — | — | — |
| 0 | 2 | 38.85 | 12.87 | — | — | — |
| -5 | 1 | 39.65 | 15.34 | — | — | — |
| -5 | 2 | 57.67 | 18.39 | — | — | — |
| **Average (paper)** | | **38.78** | **12.78** | — | — | — |

**Lưu ý:** giữ nguyên Average WER do tác giả công bố; nếu tính lại từ các ô đã làm tròn có thể không trùng hoàn toàn. Cần xác minh script và cách aggregation thực tế khi tái lập. Báo cáo thêm kết quả E4 trong bảng ablation riêng. Dùng cùng beam size và các quy tắc normalize giữa E1–E4; chọn beam trên validation, không dùng test.

### 11.3. Router analysis

- Ghi trung bình/độ phân tán q_A, q_V theo layer, SNR, số người chen và modality thực tế.
- Ghi tần suất top-1 của từng expert; xem expert nào không được dùng hoặc bị quá tải.
- So sánh cùng utterance qua các phiên bản nhiễu, tránh coi chín phiên bản của một clip là chín mẫu độc lập.
- Khi có điều kiện, dùng paired bootstrap theo clip/video nguồn để ước lượng khoảng tin cậy của chênh lệch WER.
- Trọng số router không tự nó chứng minh model sử dụng visual theo quan hệ nhân quả. Đối chiếu với E4 và fixed-weight ablation.
- Phân tích lỗi chèn, thiếu, thay thế từ; nếu có reference người chen thì kiểm tra nhầm lời người chen riêng.

### 11.4. Tiêu chí go/no-go

| Mốc | Điều kiện đề xuất |
|---|---|
| Load checkpoint | Trọng số encoder được nạp đúng; shapes hợp lệ |
| Smoke test | Forward/backward hữu hạn với cả 3 chế độ modality |
| Overfit nhỏ | CE giảm, decoder sinh được transcript train; routing hoạt động |
| Pilot | Validation WER theo dõi được; không NaN/Inf; VRAM trong ngân sách |
| Full training | So sánh E1/E2/E3 trên validation; checkpoint selection đã khóa |
| Final evaluation | Đủ 9 điều kiện, quy tắc WER giống nhau, báo cáo cả kết quả âm |

Không đặt mục tiêu WER tùy ý làm điều kiện bắt buộc trước khi biết baseline tự tái lập.

## 12. Implementation Plan

### 12.1. Bố cục repo đề xuất

```text
Vietnamese-MoHAVE/
├── configs/
│   ├── audio_only_ffn.yaml
│   ├── avsr_ffn.yaml
│   └── avsr_hmoe.yaml
├── models/
│   ├── encoder_adapter.py
│   ├── decoder.py
│   ├── decoder_layer.py
│   ├── hmoe.py
│   ├── expert.py
│   └── router.py
├── losses/
│   ├── recognition.py
│   └── routing.py
├── data/
│   ├── vicocktail_dataset.py
│   ├── preprocessing.py
│   ├── noise_augmentation.py
│   └── modality_dropout.py
├── training/
│   ├── train.py
│   └── checkpoint.py
├── evaluation/
│   ├── evaluate_wer.py
│   └── analyze_router.py
├── tests/
└── README.md
```

Đây là sơ đồ tổ chức code đề xuất; có thể tích hợp trực tiếp vào Fairseq/AV-HuBERT thay vì tạo repo mới. Không phải các đường dẫn file có sẵn của MoHAVE.

### 12.2. Module contracts

| Module | Input | Output |
|---|---|---|
| Dataset adapter | Shard sample | Audio, video, target IDs, lengths, modality flags |
| Encoder adapter | Audio, video, masks | Encoder hidden states + padding mask |
| Decoder layer | Prefix states + encoder memory | Decoder hidden states + router stats |
| H-MoE | Valid token hidden states | Hidden states cùng kích thước + logits/assignments |
| Loss | Token logits, labels, routing stats | CE, LB, LS, LZ và total |
| Evaluator | Checkpoint, split, decoding config | Transcript, WER, CER, router logs |

### 12.3. Checklist kỹ thuật

- [ ] Xác minh revision và tải checkpoint MuAViC English.
- [ ] Xác minh encoder mapping, frontend, config và trọng số nạp.
- [ ] Chuẩn bị manifest train/validation và tokenizer tiếng Việt.
- [ ] Chạy baseline FFN end-to-end trước khi gắn H-MoE.
- [ ] Implement 8 experts, 3 routers cho từng decoder layer.
- [ ] Kiểm thử top-1 mỗi nhóm, q_A+q_V=1 và weighted sum.
- [ ] Kiểm thử sparse dispatch tương đương bản tham chiếu dense trên batch nhỏ.
- [ ] Kiểm thử gradient inter/intra-modal routers và các experts.
- [ ] Kiểm thử mask padding, batch thiếu một modality, zero denominators.
- [ ] Kiểm thử modality dropout và thống kê xác suất thực tế.
- [ ] Kiểm thử freeze/unfreeze và optimizer state.
- [ ] Kiểm thử checkpoint save/load, resume và decoding autoregressive.
- [ ] Overfit subset train; đo WER validation và VRAM.
- [ ] Train E1/E2/E3; khóa checkpoint và decoding config.
- [ ] Đánh giá chín test splits và E4; phân tích routing.

## 13. Computational Resources

| Model (paper gốc) | Tổng parameters | Activated parameters |
|---|---:|---:|
| AV-HuBERT-Base | 161M | 161M |
| MoHAVE-Base | 359M | 189M |
| AV-HuBERT-Large | 477M | 477M |
| MoHAVE-Large | ~1.0B | 553M |

Nguồn: [1, Table 1]. Đây là số liệu paper, không phải số parameters đã đo trong implementation tiếng Việt (vocabulary/config có thể khác).

Ở 1B parameters, chỉ lưu weights 16-bit đã khoảng 2 GB theo đơn vị thập phân; optimizer states, gradients, FP32 master weights nếu có và activations sẽ tăng bộ nhớ đáng kể. Sparse activation không có nghĩa toàn bộ trọng số chưa active không cần lưu trên GPU. Không đưa ra cam kết VRAM khi chưa benchmark.

Đề xuất bắt đầu bằng batch nhỏ, mixed precision, gradient accumulation và gradient checkpointing nếu phù hợp. Nếu Large không khả thi, có thể thử giảm số layers hoặc cấu hình Base với checkpoint tương thích, nhưng phải báo cáo là biến thể và thay đổi đồng thời cấu hình FFN đối chứng. Ghi max allocated/reserved VRAM, thời gian mỗi step, thời gian train, tổng parameters và throughput inference.

## 14. Roadmap và Deliverables

| Phase | Công việc | Deliverable |
|---|---|---|
| 1 | Audit source/checkpoint/data | Manifest, configs, environment lock |
| 2 | Baseline FFN và adapter | E1/E2 chạy train/inference |
| 3 | Implement H-MoE/losses | Module + unit tests |
| 4 | Pilot | Loss curves, routing logs, VRAM, validation WER |
| 5 | Stage 1 và Stage 2 | Checkpoints E1/E2/E3 |
| 6 | Evaluation | Bảng WER/CER 9 điều kiện và E4 |
| 7 | Analysis & report | Kết quả, ablation, hạn chế, code/config tái lập |

Thời lượng từng phase phụ thuộc GPU và tiến độ kiểm thử; chưa chốt lịch cố định.

## 15. Expected Contributions and Limitations

### Đóng góp dự kiến

1. Tái triển khai MoHAVE và thích nghi sang tiếng Việt với ViCocktail, tận dụng encoder MuAViC English.
2. Đánh giá có kiểm soát vision feature và H-MoE đối với nhận dạng tiếng Việt khi có người nói chen.
3. Phân tích router/expert theo điều kiện nhiễu, đi kèm báo cáo compute và ablation nếu khả thi.

Đây là nghiên cứu chuyển giao và đánh giá thực nghiệm; không tuyên bố novelty kiến trúc hoặc "lần đầu" nếu chưa có khảo sát đủ rộng. Có thể xác định cải tiến mới sau khi phát hiện hạn chế cụ thể.

### Rủi ro và quyết định cần xác minh

| Vấn đề | Giải pháp |
|---|---|
| Chưa tìm thấy code MoHAVE chính thức | Tái triển khai theo paper; ghi rõ giả định |
| Chưa kiểm thử checkpoint MuAViC | Xác minh download, mapping và config trước training |
| Repository ViCocktail/branch muavic chưa truy cập được qua web | Thử trực tiếp trong môi trường triển khai; dùng paper và README làm đặc tả ban đầu |
| Chi tiết z-loss aggregation, dropout sampler, optimizer chưa đầy đủ | Khóa quy ước thực thi, kiểm thử, ghi lại mọi sai khác |
| Decoder khởi tạo mới | Train đủ lâu; chọn checkpoint bằng validation |
| H-MoE tăng bộ nhớ | Pilot, sparse dispatch, kiểm soát compute |
| Train labels tự động có lỗi | Giữ dataset gốc ở thí nghiệm chính; nếu lọc thì làm ablation riêng |
| Không vượt AV1 | Báo cáo trung thực, phân tích WER, training exposure và routing |
| A3/AV1 khác objective và số layers | Dùng thêm đối chứng E1/E2 cùng thiết lập |

## 16. References and Verification Notes

[1] Kim, S. et al. (2025). *MoHAVE: Mixture of Hierarchical Audio-Visual Experts for Robust Speech Recognition*. ICML 2025. [Proceedings](https://proceedings.mlr.press/v267/kim25i.html); [full text v2](https://arxiv.org/html/2502.10447v2); [author page](https://sungnyun.github.io/publications/mohave/). Sections 3–5, Appendix A.1–A.3, D.5; Tables 1, 2, 10.

[2] Nguyen, T.-B. et al. (2025). *ViCocktail: Automated Multi-Modal Data Collection for Vietnamese Audio-Visual Speech Recognition*. Interspeech 2025, pp. 166–170. [Paper PDF](https://www.isca-archive.org/interspeech_2025/nguyen25d_interspeech.pdf), [publication](https://www.isca-archive.org/interspeech_2025/nguyen25d_interspeech.html). Sections 2.1, 3.1–3.2; Tables 1–2; DOI: 10.21437/Interspeech.2025-1559.

[3] Anwar, M. et al. (2023). *MuAViC: A Multilingual Audio-Visual Corpus for Robust Speech Recognition and Robust Speech-to-Text Translation*. [Paper](https://arxiv.org/abs/2303.00628); [official repository and Models/Training sections](https://github.com/facebookresearch/muavic).

[4] [ViCocktail dataset card and files](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail).

[5] Shi, B. et al. (2022). *Learning Audio-Visual Speech Representation by Masked Multimodal Cluster Prediction*. [Paper](https://arxiv.org/abs/2201.02184); [AV-HuBERT source](https://github.com/facebookresearch/av_hubert).

**Rà soát:** đã đối chiếu full text MoHAVE, ảnh trang 167–169 của PDF ViCocktail, bảng Models/Training trong MuAViC README và dataset card. Chưa tải trọng số, chạy code hay xác minh checksum. Các công thức routing và hệ số loss được đối chiếu theo số phương trình trong paper; pseudocode, lịch dropout cụ thể, aggregation loss, hyperparameter pilot, cấu trúc repository và kế hoạch đối chứng là các quyết định triển khai đề xuất.

---

## Tóm tắt trình bày với người hướng dẫn

Em dự định tái triển khai MoHAVE trên nền AV-HuBERT/MuAViC, sử dụng checkpoint MuAViC English để khởi tạo encoder, xây dựng decoder H-MoE ngay từ đầu rồi huấn luyện trên ViCocktail. Em sẽ so sánh với baseline chỉ sử dụng audio và baseline AVSR dùng FFN thông thường nhằm đánh giá riêng hiệu quả của vision feature và H-MoE trong nhận dạng tiếng Việt khi có người nói chen. Sau khi có kết quả, em mới xác định những cải tiến tiếp theo và đóng góp nghiên cứu cụ thể.
