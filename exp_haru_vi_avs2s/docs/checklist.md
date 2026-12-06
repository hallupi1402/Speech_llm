Checklist — Haru Vietnamese Audio-Visual S2S
Phase 1 — Research & Preparation
- [ ] Model Research: Tìm hiểu kiến trúc Haru-4B, audio encoder, LLM backbone, audio head và cơ chế full-duplex.
- [ ] Related Work: Tìm các nghiên cứu về Audio-Visual S2S, MoshiVis và những dự án đã fine-tune Haru.
- [ ] Dataset Research: Tìm dữ liệu hội thoại tiếng Việt, dữ liệu khẩu hình và hội thoại full-duplex.
- [ ] Baseline Evaluation: Chạy Haru gốc, kiểm tra khả năng nghe hiểu, sinh tiếng Việt và xử lý lời chen.
- [ ] Feasibility Analysis: Kiểm tra training code, khả năng fine-tune, VRAM và chi phí GPU.
- [ ] Method Design: Xác định visual encoder, vị trí tích hợp vision, adapter và phương pháp fusion.
- [ ] Training Strategy: Xác định các stage training, thành phần freeze/unfreeze và loss function.
- [ ] Evaluation Design: Xác định benchmark, metrics, baseline comparison và ablation study.
Phase 2 — Implementation
- [ ] Environment & repository setup.
- [ ] Data preparation.
- [ ] Vietnamese adaptation.
- [ ] Vision integration.
- [ ] Audio-Visual S2S fine-tuning.
- [ ] Evaluation & ablation study.