# Dữ liệu và phiên bản

| Artifact | Revision / trạng thái |
| --- | --- |
| Workspace | `exp/haru-vi-avs2s`, HEAD lúc audit `833ede9bc102a01b39cd17ab26629ca0da5ebc8b`. |
| Haru và Haru-4B | Code `69442f20726c72d72c43e8ed09328dfe2aec1772` và checkpoint `8d6e83bcd3701a76fc27a764965665da1df7da78`, Apache-2.0, khoảng 10,5 GB, chưa thấy bản local. [Checkpoint](https://huggingface.co/higurashi-ai/Haru-4B/commit/8d6e83bcd3701a76fc27a764965665da1df7da78). |
| VIVOS | DOI `10.5281/zenodo.7068130`, version 1.0, CC BY-NC-SA 4.0. Archive chính thức khoảng 1,47 GB, chưa tải. [Bản công bố](https://zenodo.org/records/7068130), [bài báo](https://aclanthology.org/W16-5207/). |
| AVSR code và tokenizer | Checkout `../Vietnamese-MoHAVE` ở `ae91016a9d8216fb0f04df9cf24da7e68b07900e`, AVSRCocktail `51107b66864c42687638a00df8dd398ec9210872` (CC BY-NC 4.0), viCocktail tokenizer `ad644a77e8e3177aa7422510302c11de5282fa26`. [AVSRCocktail](https://github.com/nguyenvulebinh/AVSRCocktail/tree/51107b66864c42687638a00df8dd398ec9210872), [ViCocktail](https://github.com/nguyenvulebinh/viCocktail/tree/ad644a77e8e3177aa7422510302c11de5282fa26). |
| AV1 | Tác giả ViCocktail trỏ tới `nguyenvulebinh/AV-HuBERT-CTC-Attention-VI@b8a1fa5d6079701b3f8f791bfd601057fbd23de3`. File cục bộ `../Vietnamese-MoHAVE/artifacts/av1/model.safetensors`, 1.678.737.880 byte, SHA-256 `d08a92df75e0bdf5c66962be362dfe250e40f819f423ea701b5bba822fdf3bea`. License checkpoint chưa được xác định từ model card. [Model card và revision](https://huggingface.co/nguyenvulebinh/AV-HuBERT-CTC-Attention-VI/commit/b8a1fa5d6079701b3f8f791bfd601057fbd23de3). |
| ViCocktail smoke | `../Vietnamese-MoHAVE/artifacts/vicocktail-smoke/test_snr_n5_interferer_1/` có hai MP4 và manifest, pin từ pipeline cũ `cbbfea2e3135d00ec2a1df9303bd4a26b1e802f7`. Quyền phân phối dataset chưa xác minh. [Dataset](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail/tree/cbbfea2e3135d00ec2a1df9303bd4a26b1e802f7). |

## JSONL cho codec smoke

Mỗi dòng có `sample_id`, `source`, `revision`, `split`, `speaker_id`, `duration_s`, `audio_path`, `sample_rate`, `transcript`, `license` và `alignment_provenance`. Đường dẫn tương đối tính từ thư mục chứa manifest. Sample ID duy nhất, split là train, validation hoặc test. Theo cùng nguồn, mỗi speaker chỉ xuất hiện trong một split trên manifest. Nếu ghép nhiều manifest, kiểm tra split trên tập hợp trước khi chia chạy. Transcript VIVOS theo utterance, giữ dấu tiếng Việt và chuẩn hóa NFC. Timestamps từ/âm tiết, dữ liệu AV, hai kênh hội thoại và latent cache sẽ có hợp đồng riêng khi tới các nhánh tương ứng.

Mốc 10 mẫu dùng để kiểm tra chạy được và nghe so từng clip. Đợt đánh giá codec 50–100 utterance cần tài liệu chấm thanh điệu, transcript reference, một ASR cố định để so CER/WER giữa WAV gốc và tái tạo, và mẫu tiếng Anh có quyền dùng làm đối chứng. `+5` điểm phần trăm CER là ngưỡng sàng lọc thăm dò đề xuất trong handoff. Chưa có kết quả từ VIVOS để quyết định gate M1.
