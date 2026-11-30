# AVSR Literature Review — Speaker Script & Slide-by-Slide Presentation Guide

**Phạm vi:** 5 slide · **Thời gian:** 6–7 phút · **Ngôn ngữ nói:** tiếng Việt, giữ thuật ngữ kỹ thuật chính bằng tiếng Anh.

**Thông điệp xuyên suốt:** Có ba vị trí để cải thiện robust Audio-Visual Speech Recognition: **Encoder representation (CAV2vec)**, **Decoder architecture/fusion (MoHAVE)**, và **inference-time decoding (GCD)**. Cả ba không phải là một model hoàn chỉnh ghép sẵn; đây là ba hướng nghiên cứu riêng biệt.

> **Quy tắc trình bày:** Bắt đầu bằng *problem*, theo mũi tên của sơ đồ để giải thích *method*, kết thúc bằng *một kết quả có điều kiện đánh giá rõ*. Chỉ vào **phần paper bổ sung**; không đọc từng chữ trên slide.

---

## Slide 1 — AVSR Overview & Challenges (50–60 giây)

### Thông điệp chính
AVSR dùng cả **âm thanh** và **chuyển động môi** để nhận dạng tiếng nói. Khi môi trường xấu, độ chính xác có thể bị ảnh hưởng ở **ba khâu khác nhau**.

### Trên slide
- Pipeline lớn: `Audio + Lip Video → AVSR → Transcript`.
- Ba nhãn nhỏ: `Representation`, `Fusion`, `Decoding`.
- Không có số WER ở slide mở đầu.

### Lời thoại
> Audio-Visual Speech Recognition, hay AVSR, là bài toán nhận dạng tiếng nói từ cả âm thanh và hình ảnh chuyển động môi. So với Audio-only ASR, AVSR có thêm tín hiệu thị giác để hỗ trợ khi âm thanh bị nhiễu.
>
> Tuy nhiên, có Video không đồng nghĩa với việc model sẽ luôn nhận dạng tốt. Khi Audio có tiếng ồn hoặc vùng miệng bị che, vấn đề có thể xuất hiện ở nhiều khâu. Thứ nhất, Encoder tạo ra những đặc trưng thiếu ổn định. Thứ hai, Decoder chưa khai thác linh hoạt hai nguồn Audio và Video. Thứ ba, quá trình chọn token lúc inference có thể đưa ra điều chỉnh thiếu đáng tin.
>
> Trong phần Literature Review này, tôi chọn ba paper tương ứng với ba hướng: CAV2vec cho Representation, MoHAVE cho Architecture and Fusion, và GCD cho Decoding.

### Cách trình bày
1. Chỉ vào Audio và Video trước khi giải thích AVSR.
2. Chỉ vào Transcript để xác định input/output.
3. Đi qua ba nhãn ở cuối slide từ trái qua phải.
4. **Chuyển slide:** “Đầu tiên, chúng ta xem làm sao để Encoder học đặc trưng robust hơn.”

---

## Slide 2 — CAV2vec: Representation Robustness (75–85 giây)

### Thông điệp chính
CAV2vec cải thiện **Encoder feature learning** nhờ **Teacher–Student Uptraining**, đặc biệt với **joint Audio–Video corruption**.

### Trên slide
- Sơ đồ hai nhánh `Clean AV → Teacher → Clean target` và `Corrupted AV → Student → Predicted feature` gặp nhau ở `Feature loss`.
- Callout: `ACP: noisy Video → clean Audio target`; `VCP: noisy Audio → clean Video target`.
- Dòng cuối: `Student Encoder → supervised fine-tuning with Text Decoder`.
- Kết quả riêng của paper: **LRS3, audio noise + object occlusion/visual noise: AV-RelScore 5.9% → CAV2vec 5.1% average N-WER**.

### Lời thoại
> Paper đầu tiên là CAV2vec, tập trung vào Representation Robustness. Khi Audio nhiễu hoặc Video bị che, Encoder có thể tạo ra các đặc trưng sai lệch, làm việc kết hợp hai modality kém hiệu quả.
>
> CAV2vec dùng một cơ chế Teacher–Student. Teacher nhận dữ liệu sạch và tạo feature target. Student nhận phiên bản đã bị nhiễu hoặc che khuất và học tạo ra đặc trưng gần với Teacher. Student được cập nhật bằng gradient, còn Teacher cập nhật bằng EMA.
>
> Điểm mới đáng chú ý là hai nhiệm vụ học chéo: ACP dùng Video nhiễu để dự đoán đặc trưng Audio sạch; VCP làm chiều ngược lại. Model học mối quan hệ giữa hai modality thay vì chỉ học tái tạo cùng một nguồn.
>
> Sau Uptraining, tác giả giữ Encoder của Student và thêm Text Decoder để fine-tune với transcript thật. Ở một thiết lập LRS3 có nhiễu âm thanh cùng suy giảm hình ảnh, average N-WER giảm từ 5.9 xuống 5.1 phần trăm so với AV-RelScore. Tức cải tiến chính ở **đặc trưng Encoder**, không phải phương pháp chọn token.

### Cách trình bày
1. Di chuột theo nhánh Teacher từ `Clean AV` đến `Clean feature target`.
2. Quay sang nhánh Student và chỉ chỗ `Corrupted AV`.
3. Chỉ vào điểm gặp nhau là `Feature loss`, sau đó nhắc ACP/VCP.
4. Nói một câu về fine-tuning; không phân tích Text Decoder 9 layer nếu chỉ có 1 slide.
5. **Chuyển slide:** “Khi đã có features, vấn đề tiếp theo là Decoder sử dụng chúng như thế nào.”

### Lưu ý về kết quả
Đây là **average N-WER của một cấu hình benchmark cụ thể** trong paper, không phải WER sạch hoặc trung bình của mọi thí nghiệm. WER càng thấp càng tốt.

**Nguồn:** [CAV2vec, ICLR 2025](https://arxiv.org/html/2504.18539), Section 4–5, Table 1.

---

## Slide 3 — MoHAVE: Architecture & Adaptive Fusion (85–95 giây)

### Thông điệp chính
MoHAVE thay **FFN trong Transformer Decoder** bằng **Hierarchical Sparse MoE**. Router **chọn Expert trước**, Expert được chọn mới chạy.

### Trên slide
- Luồng `Decoder feature x` → ba router: `Inter-modal` + `Audio intra-modal` + `Visual intra-modal` → hai `Selected experts` → `Weighted sum` → `Decoder output`.
- Nhãn minh họa `4 Audio + 4 Visual Experts` và `2/8 experts active per token`.
- Training callout: `Load Biasing encourages audio/visual specialization`.
- Kết quả **LRS3 average noisy WER: AV-HuBERT Large 5.7% → MoHAVE Large 4.5%**.

### Lời thoại
> Paper thứ hai là MoHAVE. Vấn đề chính là các model AVSR thường phụ thuộc nhiều vào Audio, chưa điều chỉnh tốt cách khai thác Video khi môi trường thay đổi. Đồng thời, nếu chỉ tăng kích thước FFN thông thường, lượng tính toán cũng tăng.
>
> MoHAVE giữ Encoder AV-HuBERT và thay FFN của Decoder bằng Hierarchical Mixture-of-Experts. Trong ví dụ cấu hình paper dùng tám Experts, gồm bốn Audio Experts và bốn Visual Experts.
>
> Với mỗi token feature từ Decoder, Inter-modal Router tính tỷ trọng đóng góp của nhóm Audio và nhóm Visual. Đồng thời, Audio Intra-modal Router chấm điểm bốn Audio Experts và chọn Top-1; Visual Intra-modal Router làm tương tự với bốn Visual Experts. **Router chọn trước khi chạy Expert**, nên chỉ hai Expert được chọn thực sự tính toán; không phải chạy cả tám rồi mới chọn.
>
> Hai output được kết hợp bằng Weighted Sum và trả về Decoder. Trong training, Load Biasing Loss giúp các nhóm Expert học chuyên biệt. Trên LRS3 nhiễu, N-WER giảm từ 5.7 xuống 4.5 phần trăm so với AV-HuBERT Large.

### Cách trình bày
1. Chỉ token feature `x`, nêu rằng Encoder + Decoder Attention là **phần có sẵn**.
2. Khoanh vùng `Hierarchical MoE` là **phần paper đề xuất**.
3. Chỉ lần lượt Inter-modal → hai Intra-modal → hai Experts → Weighted Sum.
4. Nhấn mạnh “**chỉ 2/8 Experts chạy cho mỗi token**”.
5. Nói thêm một câu cân bằng: **Sparse Experts không có nghĩa FLOPs thấp hơn AV-HuBERT baseline**; paper tăng capacity với chi phí tăng tương đối ít hơn so với việc kích hoạt toàn bộ Experts.
6. **Chuyển slide:** “Hai paper đầu cần huấn luyện. Paper cuối thử cải thiện ngay tại lúc inference.”

### Lưu ý về kết quả
LRS3 noisy WER là kết quả **trung bình qua điều kiện nhiễu được định nghĩa trong paper**. So sánh hiệu suất compute cần xem cùng cấu hình; MoHAVE Large ~39.3 GFLOPs so với AV-HuBERT Large 32.2 GFLOPs trong phép đo báo cáo.

**Nguồn:** [MoHAVE, ICML 2025](https://proceedings.mlr.press/v267/kim25i.html); [arXiv HTML](https://arxiv.org/html/2502.10447), Figure 2–3, Tables 1–2.

---

## Slide 4 — GCD: Training-Free Decoding (80–90 giây)

### Thông điệp chính
GCD không cập nhật trọng số model; nó **điều chỉnh điểm token ở mỗi decoding step** dựa vào mức đáng tin của chênh lệch ASR–AVSR.

### Trên slide
- `Audio → pretrained ASR` và `Audio + Video → pretrained AVSR`.
- Hai `Token distributions` → `Local Top-K & contrastive difference` → `Margin Support / Dispersion Risk` → `Adaptive Gate` → `Adjusted token scores` → `Beam search → Transcript`.
- Một công thức ngắn trong chú thích: `score = log p_AV + α·g·(log p_AV − log p_A)`.
- Kết quả **LRS3, −10 dB: AVSR 17.08% → GCD 15.90% WER**; Uniform CD 16.96%.

### Lời thoại
> Paper cuối cùng là Gated Contrastive Decoding, hay GCD. Khác CAV2vec và MoHAVE, đây là phương pháp training-free: giữ nguyên các model đã huấn luyện và chỉ thay cách chọn token khi inference.
>
> Ở mỗi bước, một nhánh ASR nhận Audio, một nhánh AVSR nhận cả Audio và Video. Cả hai xuất xác suất cho token tiếp theo trên cùng tiền tố văn bản. GCD so sánh hai phân phối để tìm sự thay đổi do việc có thêm thông tin Video.
>
> Contrastive Decoding truyền thống sử dụng cùng một hệ số điều chỉnh cho mọi bước, nhưng chênh lệch đó có lúc hữu ích và có lúc gây bất ổn. GCD bổ sung hai chỉ số: Margin Support đánh giá tín hiệu có ủng hộ lựa chọn của AVSR hay không; Dispersion Risk đánh giá mức phân tán giữa các token cạnh tranh.
>
> Adaptive Gate dựa vào hai chỉ số để quyết định nên điều chỉnh điểm token mạnh hay nhẹ, rồi Beam Search tiếp tục sinh transcript. Trên LRS3 ở −10 dB, WER giảm từ 17.08 xuống 15.90 phần trăm mà không cần train thêm GCD.

### Cách trình bày
1. Chỉ hai nhánh ASR và AVSR, nhấn mạnh **đều là predictors pretrained**.
2. Đi tới `Top-K / Δ`, rồi nhấn `Margin Support + Dispersion Risk` là phần mới.
3. Chỉ `Adaptive Gate`, giải thích `g` cao = adjustment mạnh; `g` thấp = adjustment yếu.
4. Nhắc Gate tính **lại ở từng bước**, không cố định cho toàn bộ câu.
5. Nói trade-off: **hai nhánh inference** khiến chi phí decoder cao hơn AVSR đơn lẻ.
6. **Chuyển slide:** “Như vậy chúng ta có ba cách cải thiện AVSR ở ba vị trí khác nhau.”

**Nguồn:** [GCD, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1035/), Figure 1, Method, Table 1.

---

## Slide 5 — Comparative Analysis & Key Takeaways (50–60 giây)

### Thông điệp chính
Ba paper cải thiện AVSR tại ba vị trí **khác nhau và có thể bổ sung nhau về ý tưởng**, nhưng **chưa chứng minh được hiệu quả khi ghép trực tiếp**.

### Trên slide
| Paper | Điểm cải tiến | Cơ chế | Training mới? |
|---|---|---|---|
| **CAV2vec** | Encoder / Representation | Teacher–Student, ACP/VCP | Có |
| **MoHAVE** | Decoder / Fusion | Hierarchical MoE + Load Biasing | Có |
| **GCD** | Inference / Decoding | Adaptive Gate cho Contrastive Score | Không |

Ở cuối slide dùng tagline `REPRESENTATION → FUSION → DECODING`.

### Lời thoại
> Tóm lại, ba paper cho thấy Robust AVSR có thể được cải thiện ở ba cấp độ của cùng một pipeline.
>
> CAV2vec tác động vào Encoder Representation, giúp model học đặc trưng vững hơn khi dữ liệu suy giảm. MoHAVE thay đổi kiến trúc Decoder, giúp phân bổ việc xử lý giữa các Audio và Visual Experts. GCD không train model mà điều chỉnh quyết định chọn token ngay trong inference.
>
> Điểm cần lưu ý là kết quả WER giữa ba paper không nên xếp hạng trực tiếp vì backbone, benchmark và điều kiện nhiễu không hoàn toàn giống nhau. Đây là ba hướng kỹ thuật có thể gợi mở các nghiên cứu tiếp theo, nhưng việc kết hợp cần được kiểm chứng bằng thí nghiệm riêng.

### Cách trình bày
1. Chỉ lần lượt ba hàng theo thứ tự luồng `Encoder → Decoder → Decoding`.
2. Kết bài bằng câu: **“Robustness có thể cải thiện từ cách học biểu diễn, cách kết hợp modality và cách ra quyết định cuối cùng.”**
3. Không đọc lại toàn bộ con số WER của ba slide trước.

---

## Checklist trước khi thuyết trình

- [ ] Đọc tất cả thuật ngữ chính: **AVSR, Teacher–Student, ACP/VCP, Inter-/Intra-modal Router, Expert, Gate, WER**.
- [ ] Giữ mỗi slide trong khung thời gian đề xuất; slide MoHAVE có thể cần thêm 10 giây.
- [ ] Với mọi con số WER, nêu **đúng benchmark/condition và baseline**.
- [ ] Không nói MoHAVE “giảm FLOPs so với AV-HuBERT”; chỉ nói **sparse activation** giúp không phải chạy toàn bộ Experts.
- [ ] Không nói GCD train hai nhánh mới; hai nhánh predictor là **pretrained** và GCD bản thân **training-free**.
- [ ] Dùng phím **N** trên bản HTML để mở Speaker Notes, **←/→** để chuyển slide và **F** để fullscreen.
