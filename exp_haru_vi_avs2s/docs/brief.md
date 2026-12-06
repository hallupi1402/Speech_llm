## Research Brief — Vietnamese Audio-Visual Full-Duplex Speech-to-Speech

**Research idea:** Cải tiến mô hình Speech-to-Speech (S2S) full-duplex bằng cách bổ sung thông tin thị giác (vision), cụ thể là khẩu hình người nói, hướng tới hội thoại tiếng Việt theo thời gian thực.

**Baseline:** [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) — mô hình native full-duplex S2S, có khả năng vừa nghe vừa sinh lời nói. Tuy nhiên, mô hình hiện chỉ sử dụng audio và chưa công bố hỗ trợ tiếng Việt.

**Proposed method:**
- Bổ sung visual encoder để trích xuất đặc trưng khẩu hình.
- Thiết kế visual adapter để tích hợp đặc trưng thị giác vào Haru-4B.
- Fine-tune mô hình trên dữ liệu hội thoại tiếng Việt.
- Duy trì khả năng full-duplex vốn có của baseline.

**Research challenges:**
- Tích hợp vision vào kiến trúc S2S.
- Đồng bộ audio và visual features trong quá trình streaming.
- Thích nghi khả năng nghe hiểu và sinh lời nói tiếng Việt.
- Duy trì khả năng hội thoại thời gian thực khi bổ sung modality mới.

**Research objective:** Đánh giá liệu thông tin khẩu hình có giúp cải thiện khả năng nghe hiểu, chất lượng phản hồi và khả năng xử lý lời nói chồng lấn trong hội thoại tiếng Việt so với baseline audio-only hay không.

**Expected outcome:** Một mô hình Vietnamese Audio-Visual Full-Duplex Speech-to-Speech được phát triển từ Haru-4B.

**Core contribution:** Vision integration for full-duplex S2S, with Vietnamese as the target language.