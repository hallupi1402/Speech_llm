# AV-HuBERT — Short Report

**Paper:** [Learning Audio-Visual Speech Representation by Masked Multimodal Cluster Prediction](https://arxiv.org/abs/2201.02184) — ICLR 2022  
**Code:** [facebookresearch/av_hubert](https://github.com/facebookresearch/av_hubert)

## 1. Input

Audio + video vùng miệng đồng bộ.

## 2. Output

Audio-visual representations (backbone); transcript (downstream AVSR).

## 3. Problem

Dữ liệu có transcript hạn chế; audio dễ bị ảnh hưởng bởi nhiễu. Cần học representation từ cả audio và visual mà không cần transcript trong pretraining.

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

Frontend trích xuất features; fusion kết hợp hai modality; encoder học đặc trưng lời nói và ngữ cảnh.

### 4.2. Pretraining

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

K-means tạo pseudo-label; model dự đoán cluster từ input bị mask để học representation. Clustering được lặp lại với features từ encoder vòng trước (vòng đầu dùng MFCC).

**Data:** LRS3 (433h) hoặc LRS3 + VoxCeleb2-English (1,759h).  
**Result:** pretrained Encoder checkpoint.

### 4.3. Fine-tuning

```mermaid
flowchart TD
    A[Audio + Video] --> B[Pretrained AV-HuBERT Encoder]
    B --> C[Audio-Visual Representations]
    C --> D[Text Decoder]
    D --> E[Predicted Text Tokens]
    E --> F[Cross-Entropy Loss]
    G[Ground Truth Transcript] --> F
```

Load encoder, thêm Text Decoder và huấn luyện bằng cross-entropy trên các text token với transcript thật.

**Data:** LRS3 có transcript (30h hoặc 433h theo thiết lập báo cáo).  
**Result:** fine-tuned Encoder + Text Decoder checkpoint.

### 4.4. Inference

```mermaid
flowchart LR
    A[Audio + Video] --> B[Fine-tuned Encoder]
    B --> C[Text Decoder]
    C --> D[Transcript]
```

**Key Idea:** Pretraining learns speech representations. Fine-tuning learns to convert speech representations into text.
