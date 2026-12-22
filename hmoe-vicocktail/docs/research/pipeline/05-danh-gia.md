# 05 · Từ checkpoint đến WER

[Trainer](../../../src/vicocktail_mohave/train.py#L395) lưu latest mỗi 500 bước. Validation chạy mỗi 2.000 bước hoặc khi đạt stop_at_step. Nó có thể cập nhật best.pt nếu WER giảm, ghi metrics rồi lưu lại latest. Có checkpoint không đồng nghĩa đã có WER tại mốc đó.

## Ba tập cần phân biệt

| Dữ liệu | Mục đích |
|---|---|
| Validation nội bộ, mặc định 1.024 câu | Chọn checkpoint, theo dõi WER. Khi dùng --validation-eval-samples cần ghi lại số câu thực tế |
| 20 câu cố định | Đọc lỗi của cùng câu qua từng checkpoint. Không dùng thay WER toàn validation |
| [Chín split test](../../../src/vicocktail_mohave/data.py#L14) | Một test gốc và tám tổ hợp SNR −5, 0, 5, 10 dB × một hoặc hai giọng nhiễu |

[Transcribe](../../../src/vicocktail_mohave/model.py#L282) dùng beam size 3, chỉ chấm điểm bằng decoder. Từ SOS, mỗi lượt giữ các tiền tố có điểm tốt để sinh tiếp. Decoder có thể chú ý lại cùng đoạn nguồn. Khi chưa sinh EOS, nó có thể lặp một cụm dù clip đã hết. Beam search cũng có giới hạn độ dài.

[Evaluate](../../../src/vicocktail_mohave/evaluate.py#L116) chuẩn hóa cả ref (nhãn đúng) và hyp (câu sinh), rồi dùng jiwer. WER = (thay + xóa + chèn) / tổng từ ref. Ví dụ ref “tôi đi”, hyp “tôi đi đi đi đi” có ba từ chèn trên hai từ chuẩn, WER 150%. WER không phải phần trăm số câu sai.

## Chẩn đoán EOS ở bước 5.000

Từ thư mục dự án đã cài dependencies và có references, chạy trên bản sao checkpoint. Luôn chỉ rõ validation vì mặc định CLI là all.

~~~bash
export PYTHONPATH="$PWD/references/AVSRCocktail:$PWD/src"
python -m vicocktail_mohave.evaluate --experiment E3   --checkpoint artifacts/runpod-handoff-2026-12-22/E3/latest.pt   --split validation --diagnose-eos --show-examples 20
~~~

- teacher_forced_eos_probability và eos_accuracy đo xác suất và tỷ lệ EOS đứng đầu khi tiền tố đúng. eos_ce_loss và non_eos_ce_loss so lỗi kết thúc với lỗi văn bản. Đây là phép đo, không thêm loss vào trainer.
- natural_eos_rate và forced_eos_rate đo cách câu dừng khi model tự sinh. Code suy ra forced từ độ dài và token cuối, nên cần xem lại chuỗi sát giới hạn nếu nghi ngờ.
- hyp_ref_token_length_ratio_median và p90 đo tỷ lệ độ dài theo token. P90 cao dù trung vị gần 1 gợi ý một nhóm câu dài bất thường.

Nếu EOS tốt với tiền tố đúng nhưng yếu khi tự sinh, kiểm tra các tiền tố sai và beam. Nếu cả hai yếu, kiểm tra nhãn EOS, mask, độ dài và mức học trước khi chỉnh decoding. Giữ cùng tập và beam khi so checkpoint. Cờ --video-off cho phép đo E4 trên cùng trọng số.
