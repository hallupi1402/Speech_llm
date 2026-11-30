# AV-HuBERT — Detailed Report

**Paper:** [Learning Audio-Visual Speech Representation by Masked Multimodal Cluster Prediction](https://arxiv.org/abs/2201.02184) — ICLR 2022  
**Code:** [facebookresearch/av_hubert](https://github.com/facebookresearch/av_hubert)

## 1. Input

- Audio: chuỗi đặc trưng âm thanh.
- Video: chuỗi hình ảnh vùng miệng đồng bộ với audio.

## 2. Output

- Backbone: chuỗi audio-visual representations có ngữ cảnh.
- Downstream AVSR: transcript sau Text Decoder.

## 3. Problem

Dữ liệu audio-visual có transcript còn hạn chế; nhận dạng chỉ dựa vào audio dễ bị ảnh hưởng bởi nhiễu. Cần học cách khai thác cả audio và visual từ dữ liệu không cần transcript.

## 4. Method

### 4.1. Model Architecture

```mermaid
flowchart TD
    A[Audio] --> B[Audio Frontend]
    C[Video] --> D[Visual Frontend]
    B --> E[Concatenation + Projection]
    D --> E
    E --> F[Transformer Encoder]
    F --> G[Audio-Visual Representations]
```

- **Audio Frontend:** chuyển đặc trưng âm thanh thành audio features.
- **Visual Frontend:** mạng ResNet-based trích xuất đặc trưng chuyển động môi.
- **Fusion:** ghép và chiếu audio/visual features.
- **Transformer Encoder:** học mối liên hệ giữa hai modality và ngữ cảnh theo thời gian.

Backbone pretrained là encoder, chưa trực tiếp sinh văn bản.

### 4.2. Pretraining

**Objective:** học audio-visual representation không cần transcript.

```mermaid
flowchart TD
    A[Audio + Video] --> B[Masking]
    B --> C[AV-HuBERT Encoder]
    C --> D[Cluster Prediction Head]
    D --> E[Predicted Cluster IDs]

    A --> F[Feature Extraction]
    F --> G[K-means Clustering]
    G --> H[Target Cluster IDs]

    E --> I[Cross-Entropy Loss]
    H --> I
```

- **K-means Clustering:** gom đặc trưng tương tự thành nhóm; cluster ID là pseudo-label, không phải transcript hay âm vị được gán nhãn thủ công.
- **Masked Prediction:** che một phần input; encoder khai thác thông tin còn lại và prediction head dự đoán cluster ID.
- **Loss:** so sánh phân phối dự đoán với pseudo-label để cập nhật model.
- **Modality Dropout:** ngẫu nhiên bỏ một modality để hạn chế phụ thuộc vào một nguồn thông tin.
- **Iterative Pretraining:** vòng đầu clustering MFCC; các vòng sau clustering representation từ encoder vòng trước.

**Result:** pretrained AV-HuBERT Encoder checkpoint (chỉ giữ backbone cho downstream task).

### 4.3. Fine-tuning

**Objective:** chuyển representation thành transcript cho downstream AVSR (Seq2Seq).

```mermaid
flowchart TD
    A[Audio + Video] --> B[Pretrained AV-HuBERT Encoder]
    B --> C[Audio-Visual Representations]
    C --> D[Text Decoder]
    D --> E[Predicted Text Tokens]
    E --> F[Cross-Entropy Loss]
    G[Ground Truth Transcript] --> F
```

- Load pretrained encoder, bỏ cluster prediction head và thêm Transformer Text Decoder khởi tạo mới.
- Decoder dùng cross-attention với encoder output và các token trước đó để dự đoán token tiếp theo.
- Tính cross-entropy trên phân phối xác suất token với transcript thật; khi training sử dụng teacher forcing.
- Huấn luyện decoder và điều chỉnh encoder.

**Result:** fine-tuned Encoder + Text Decoder checkpoint.

### 4.4. Inference

```mermaid
flowchart LR
    A[Audio + Video] --> B[Fine-tuned Encoder]
    B --> C[Text Decoder]
    C --> D[Transcript]
```

Không cần K-means, transcript thật hay loss.

## 5. Training Data

| Dataset | Duration | Pretraining | Fine-tuning |
|---|---:|:---:|:---:|
| LRS3 | 433h | ✓ | ✓ |
| VoxCeleb2-English | 1,326h | ✓ | — |

- Pretraining: 433h hoặc 1,759h, không dùng transcript.
- Fine-tuning: 30h hoặc 433h LRS3 có transcript (thời lượng danh nghĩa theo thiết lập báo cáo).

## 6. Key Idea

**Pretraining learns speech representations. Fine-tuning learns to convert speech representations into text.**

Scope: backbone và Seq2Seq AVSR; không đi sâu vào tensor shape, CTC, hyperparameters hoặc experimental results. Tham khảo thêm [Robust Self-Supervised Audio-Visual Speech Recognition](https://www.isca-archive.org/interspeech_2022/shi22_interspeech.pdf).
