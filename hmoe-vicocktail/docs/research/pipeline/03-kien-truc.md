# 03 · Encoder, decoder và H-MoE

~~~mermaid
flowchart TD
  M[MP4] --> A[Audio]
  M --> V[Video người mục tiêu]
  A --> E[AV-HuBERT encoder]
  V --> E
  E --> H[Chuỗi biểu diễn theo thời gian]
  H --> D[Decoder tự hồi quy · 9 lớp]
  T[Tiền tố transcript] --> D
  D --> L[Logits token kế tiếp]
  L --> O[Token văn bản hoặc EOS]
~~~

[Recognizer](../../../src/vicocktail_mohave/model.py#L57) dựng E2E của AVSRCocktail với kích thước từ vựng tiếng Việt. Encoder lấy từ nguyenvulebinh/avhubert_encoder_large_muavic_en ở revision dca9017. Code kiểm tra key thiếu, thừa, sai kích thước và nạp strict vào encoder. Khi resume, trạng thái model trong latest.pt ghi đè bước khởi tạo này, nên vẫn cần truy cập nguồn encoder hoặc cache.

Decoder mặc định có 9 lớp, 16 attention heads, chiều ẩn FFN 3.072. Self-attention đọc các token trước, cross-attention đọc chuỗi encoder. Nếu cần, proj_decoder ánh xạ chiều đặc trưng. [Vòng thay FFN](../../../src/vicocktail_mohave/model.py#L136) gắn một HierarchicalMoE riêng vào từng lớp E3.

## Bên trong một lớp

[HierarchicalMoE](../../../src/vicocktail_mohave/hmoe.py) nhận tensor batch × số vị trí đích × chiều ẩn. Mỗi vị trí đích có cùng một vector đi vào ba router.

1. Router audio chọn một trong bốn expert audio bằng argmax.
2. Router visual chọn một trong bốn expert visual bằng argmax.
3. Router liên nhóm tạo hai trọng số softmax. Với trọng số 0,7 và 0,3, kết quả là 0,7 lần đầu ra expert audio cộng 0,3 lần đầu ra expert visual.

Mỗi token kích hoạt hai expert trong tám expert mỗi lớp. Cả hai nhóm nhận trạng thái decoder đã có ngữ cảnh. Tên nhóm biểu thị hướng chuyên môn hóa mà loss khuyến khích. Trọng số audio 70% không có nghĩa 70% số từ đến từ âm thanh.

[Forward](../../../src/vicocktail_mohave/model.py#L185) cung cấp mask token và modality cho router khi train. [Transcribe](../../../src/vicocktail_mohave/model.py#L282) dùng chính decoder đó để sinh câu. Không cần huấn luyện thêm một decoder inference.
