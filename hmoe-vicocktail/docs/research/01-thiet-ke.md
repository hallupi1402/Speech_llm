# 01 · Phạm vi và giả thuyết

Một clip có thể chứa hai giọng nói cùng lúc. Nếu video cho thấy người A đang nói, transcript cần ghi lời A. Bài toán là nhận dạng tiếng Việt có hỗ trợ hình ảnh. Không có bước dịch hay yêu cầu xuất waveform đã tách.

## Quyết định thiết kế

- **ViCocktail** cung cấp clip, nhãn, tokenizer tiếng Việt và các điều kiện test. Dự án dùng lại preprocessing từ AVSRCocktail. Tỷ lệ LRS2/VoxCeleb2/AVYT của script upstream không đi vào loader E3.
- **MuAViC** cung cấp trọng số encoder qua bản chuyển đổi trên Hugging Face. Decoder tiếng Việt được tạo mới khi khởi động thí nghiệm.
- **MoHAVE** định hướng cách thay FFN, định tuyến, loss phụ và lịch 90K + 30K theo tác vụ nhận dạng trong nhiễu. Dữ liệu, checkpoint và lượng frame thực tế khác thiết lập gốc.
- **Code dự án** nối các thành phần, quản lý train, checkpoint, chẩn đoán và đánh giá. Xem [quyết định kiến trúc](../adr/0001-shared-avhubert-experiment-track.md).

| Nhánh | Đầu vào khi suy luận | Decoder | Dùng để làm gì |
|---|---|---|---|
| E1 | Audio | Transformer FFN | Mốc audio-only |
| E2 | Audio + video | Transformer FFN | Đối chiếu E1 khi thêm video |
| E3 | Audio + video | Transformer H-MoE | Đối chiếu E2 khi đổi FFN và thêm loss router |
| E4 tùy chọn | Tắt video của E3 | Cùng trọng số E3 | Đo mức phụ thuộc hình ảnh lúc suy luận |

E1/E2 là các cấu hình đối chứng. E4 là ý tưởng đánh giá, không có run train riêng. Cấu hình hiện tại không dùng CTC. Kết quả CTC/Attention công bố của ViCocktail chỉ nên dùng tham chiếu vì cả decoder và mục tiêu huấn luyện đều khác.

Chỉ với E3 có thể báo cáo chất lượng và xu hướng lỗi. Muốn quy mức cải thiện cho video cần giữ cố định điều kiện test, chuẩn hóa và giải mã. E1/E2 còn khác modality dropout. Tắt video khi infer chỉ đo độ nhạy của checkpoint đã học, không thay thế việc huấn luyện baseline audio-only.

Nguồn đối chiếu gồm [ViCocktail](https://www.isca-archive.org/interspeech_2025/nguyen25d_interspeech.pdf), [source ViCocktail](https://github.com/nguyenvulebinh/viCocktail) và [MoHAVE](https://arxiv.org/abs/2502.10447).
