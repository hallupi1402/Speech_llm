# 02 · Từ clip tới batch

[train.py](../../../src/vicocktail_mohave/train.py#L227) gọi [load_train_validation](../../../src/vicocktail_mohave/data.py#L33). Dataset là nguyenvulebinh/ViCocktail ở revision cbbfea2e3135d00ec2a1df9303bd4a26b1e802f7. Loader đọc streaming split train, shuffle với seed 11 và buffer 10.000. Cùng thứ tự đó, take lấy 1.024 hàng validation và skip bỏ qua phần này cho train. Buffer là số hàng dành cho xáo trộn, không phải kích thước tập train.

Đây là cách chia nội bộ theo câu. Các đoạn cắt cùng video nguồn có thể nằm ở cả hai phía. Nếu cần đánh giá khả năng tổng quát sang video mới, tạo manifest tách theo video và báo cáo thành một giao thức riêng.

## Lần theo một hàng

1. Hàng chứa sample_id, video và label. [Collator](../../../src/vicocktail_mohave/data.py#L201) xử lý đường dẫn hoặc bytes MP4. Với bytes, file tạm chỉ tồn tại trong lúc tạo batch.
2. AVSRCocktail đọc âm thanh và khung hình từ cùng clip. Hai nhánh có độ dài riêng. Padding giúp ghép batch, còn độ dài thật dùng để tạo mask. Cùng nguồn clip không tự chứng minh đồng bộ môi hay nhãn chính xác.
3. [Chuẩn hóa](../../../src/vicocktail_mohave/text.py) đưa Unicode về NFC, viết thường, thay dấu câu bằng khoảng trắng và gộp khoảng trắng. Giữ dấu tiếng Việt. Tokenizer dùng unigram2048.model và unigram2048_units.txt trong references/viCocktail.
4. Batch trả audios, videos, audio_lengths, video_lengths, labels cùng transcripts và sample_ids. Labels là token văn bản. Số frame không quyết định số token câu trả lời.

## Hai loại biến đổi

[Pool âm thanh](../../../src/vicocktail_mohave/data.py#L78) lấy 512 clip train để trộn thêm tối đa hai giọng nhiễu. Nhãn vẫn là lời người mục tiêu. Video train có crop, lật ngang và che theo thời gian. Validation dùng transform val.

Modality dropout diễn ra trong model sau preprocessing. Với từng câu, E3 chọn chỉ audio 25%, chỉ video 25% hoặc cả hai 50%. Vì vậy clip đủ hai luồng vẫn có thể chỉ đóng góp một luồng ở lần train đó.

Khi nghi lệch câu, đối chiếu sample_id và ref trong manifest qua các mốc, nghe và xem lại chính MP4, rồi kiểm tra từng hàng trước và sau collate. Chỉ nhìn độ dài hyp chưa đủ kết luận nhãn sai.
