# Kế hoạch tích hợp H-MoE vào Attention Decoder của ViCocktail AV1

Mục tiêu là thay FFN trong Attention Decoder bằng H-MoE kiểu MoHAVE, sau đó dùng ViCocktail để đo WER khi có người nói chen. Đợt triển khai đầu xác minh đường train và giải mã bằng kiểm tra nhỏ. Các file Python đã sửa nằm trong `avsrcocktail/`.

## 1. Repo và điểm sửa

Repo thí nghiệm là `/home/yennguyen/Seminar/Vietnamese-MoHAVE`, nhánh `exp/vi-moe`. Mã nền nằm tại `/home/yennguyen/Seminar/Vietnamese-MoHAVE/references/AVSRCocktail`, ghim commit `51107b66864c42687638a00df8dd398ec9210872`.

`avsrcocktail/` lưu các file Python đã sửa/thêm và giấy phép upstream. Các file giữ đường dẫn tương ứng với submodule để tiện mở và so sánh. `scripts/prepare_avsrcocktail.sh` lấy mã gốc theo commit đã ghim, chép các file thay đổi vào đúng vị trí và in đường dẫn thư mục chạy trong `artifacts/`. Git bỏ qua các thư mục chạy được tạo ra. Bài kiểm tra H-MoE nằm ở `tests/test_hmoe.py`, loader ViCocktail ở `tests/test_vicocktail_input.py`. [Nguồn AVSRCocktail](https://github.com/nguyenvulebinh/AVSRCocktail/tree/51107b66864c42687638a00df8dd398ec9210872)

Các đường dẫn trong bảng tính từ thư mục `references/AVSRCocktail`. Số dòng là số dòng trước khi sửa.

| Nơi đọc | Logic và điểm tích hợp |
| --- | --- |
| `src/avhubert_avsr/avhubert_avsr_model.py:52–66` | Wrapper nhận batch và trả tổng loss từ `E2E.forward()` cho trainer. Có thể giữ nguyên API này vì tổng loss đã được cộng trong E2E. |
| `src/nets/backend/e2e_asr_avhubert.py:78–93,119–159` | Dựng decoder từ config. Encoder tạo memory ở dòng 122–141. CTC dùng memory và transcript ở dòng 143. Attention Decoder nhận token đầu vào, mask và memory ở dòng 151. Dòng 152 tính attention loss và dòng 153 gộp hai loss. Đây là chỗ cộng loss router. |
| `src/nets/backend/transformer/decoder.py:99–114,122–151` | Dòng 109 tạo FFN cho mỗi layer. `Decoder.forward()` nhúng token và chạy stack. Đây là chỗ chọn module FFN và gom loss router từ các layer. |
| `src/nets/backend/transformer/decoder_layer.py:58–121` | Dòng 94 gọi masked self-attention, dòng 107 gọi cross-attention, dòng 114 gọi FFN rồi cộng residual. Khi chọn H-MoE, gọi module mới ở cùng vị trí, với cùng LayerNorm, dropout ngoài FFN và residual. |
| `src/nets/backend/transformer/positionwise_feed_forward.py:21–30` | Dùng lại FFN cũ làm cấu trúc của từng expert. Nó làm việc theo chiều cuối `D → H → D`, với `D=ddim`, `H=dunits`. Mặc định công khai là `1024 → 3072 → 1024` và `dlayers=6`. Lấy giá trị hiệu lực từ config nạp vào model khi chạy kiểm tra. |
| `script/evaluation.py:96–107`, `src/nets/batch_beam_search.py:158`, `src/nets/backend/transformer/decoder.py:153–183,221–223` | Beam search gọi `batch_score() → forward_one_step() → DecoderLayer.forward()` nên vẫn chạy qua FFN đã chọn. Lượt không cache xử lý prefix, lượt có cache đưa `[số hypothesis, 1, D]` qua FFN rồi nối với cache. |
| `src/nets/backend/backbones/avhubert.py:448–489,546–561` | Encoder đã có điểm zero tính năng audio hoặc video trước khi hợp nhất hai luồng. Dùng điểm này để áp dụng quyết định dropout theo mẫu trong chế độ H-MoE. |

Memory decoder có dạng `[B, T, D]`. Cross-attention nhận mask nguồn `[B, 1, T]` từ độ dài video. Self-attention tiếp tục nhận mask nhân quả hiện có. FFN nhận và trả `[B, U, D]` khi train, với `U` là số vị trí token sau padding. Router loss dùng mask riêng `ys_out_pad != ignore_id` có dạng `[B, U]`, vì `add_sos_eos()` dùng EOS để đệm `ys_in_pad` và dùng `ignore_id` để đệm đích. Vị trí dự đoán EOS thật được tính vào thống kê. [Đối chiếu luồng mã AVSRCocktail](../XAC_MINH_AV1_DECODER.md)

## 2. Triển khai theo thứ tự

1. **Đo đường nền và thêm công tắc.** Thêm trường cấu hình lưu được trong checkpoint, dự kiến là `use_hmoe=False`. Khi tắt, tạo đúng module `PositionwiseFeedForward` với các khóa trọng số cũ. Chỉ truyền tùy chọn từ E2E của AV-HuBERT vì decoder cũng được các model Conformer dùng chung. Thêm cách bật trong `script/train.py` cho cả nhánh dựng model từ encoder pretrained và nhánh nạp model có sẵn. Khi resume, dùng cấu hình H-MoE đã lưu nếu người dùng không chỉ định tùy chọn.
2. **Thử H-MoE trên đúng một layer.** Thêm `HierarchicalMoE` cạnh FFN thường. Mỗi block có hai ngân hàng, mỗi ngân hàng bốn FFN. Cùng vector sau cross-attention đi qua hai router `D → 4` và một router cấp nhóm `D → 2`. Chọn argmax trong từng nhóm. Gom token theo expert, bỏ qua expert có nhóm token rỗng, chạy FFN trên các hàng đã chọn và ghi kết quả về đúng vị trí. Trộn `q_audio * y_audio + q_visual * y_visual` với `q = softmax(group_logits)`. Kiểm tra cả hai expert nhận chính vector đó, tổng số lượt token đi qua expert bằng hai lần số token và shape giữ nguyên.
3. **Mở rộng lên toàn decoder.** Sau khi kiểm tra một layer đạt, công tắc sẽ thay FFN ở mọi layer theo `dlayers`. Giữ nguyên cách gọi scorer, cache và thiết lập beam search/CTC prefix scoring. Đường train thu ba loss phụ của từng layer bằng dữ liệu cục bộ của lần forward. Đường giải mã chỉ cần tensor đầu ra và cache như hiện tại.
4. **Tạo mẫu đơn phương thức và nối loss.** Khi model H-MoE train ở chế độ AV, lấy mẫu một quyết định cho mỗi clip. E2E truyền quyết định tới encoder để zero đúng feature stream trước fusion và truyền modality còn lại tới decoder để tính loss. Quyết định này thay thế lượt lấy mẫu dropout mặc định ở nhánh H-MoE để tránh drop hai lần. Dùng lại độ dài và mask thời gian của clip. Khi đánh giá, chế độ AV dùng cả hai luồng. Chế độ audio-only hoặc video-only được cấu hình rõ vẫn giữ ý nghĩa hiện có.

## 3. Loss router và các lựa chọn triển khai

| Loss | Cách tính |
| --- | --- |
| Load balancing, Eq. (11) | Trong từng nhóm, lấy tỷ lệ token hợp lệ được giao cho mỗi expert và xác suất softmax trung bình của expert đó. Nhân theo từng expert, cộng rồi nhân 4. Cộng kết quả của hai nhóm. Dùng mọi token hợp lệ, gồm cả các mẫu AV. |
| Load biasing, Eq. (12)–(14) | Với token thuộc mẫu audio-only, tính `1 - g_audio * Q_audio`, trong đó `g_audio` là tỷ lệ audio đứng đầu theo router cấp nhóm và `Q_audio` là trọng số audio trung bình. Làm tương tự cho video-only rồi cộng. Khi tập con rỗng, hạng tương ứng bằng 0. |
| Router z-loss, Eq. (6) | Trên token hợp lệ, lấy trung bình của `logsumexp(logits)²` cho từng router. Tính bằng FP32 và cộng ba kết quả. |

Tại `E2E.forward()`, tổng loss là `mtlalpha * loss_ctc + (1 - mtlalpha) * loss_att + 0.01 * L_B + 0.01 * L_S + 0.001 * L_Z`. Giữ nhánh xác suất có gradient trong `L_B` và `L_S`, còn tần suất từ argmax dùng để thống kê. Kiểm tra gradient hữu hạn và khác 0 cho từng router trong batch giả có phân tuyến xác định. Kiểm tra riêng `L_B` truyền gradient tới hai router trong nhóm để z-loss không che lỗi mất gradient ở đường xác suất. [MoHAVE §3.1, Eq. (6)](https://arxiv.org/html/2502.10447v2#S3.SS1) · [Figure 3(c), Eq. (10)–(15)](https://arxiv.org/html/2502.10447v2#S4)

Các lựa chọn cần ghi lại trong kết quả triển khai:

- Dùng xác suất bỏ một luồng là 25% tổng cộng trên mỗi mẫu, chia đều thành 12,5% audio-only và 12,5% video-only. 75% còn lại giữ cả hai. Paper nêu tỷ lệ 25%, còn cách chia và lấy mẫu độc lập theo clip là lựa chọn cho bản tích hợp này. [MoHAVE §5.1](https://arxiv.org/html/2502.10447v2#S5.SS1)
- Lấy trung bình từng loại loss qua các layer H-MoE để hệ số loss có cùng ý nghĩa khi thử một hoặc nhiều layer. Áp dụng z-loss cho cả ba router. Batch hoặc tập con thiếu token hợp lệ trả 0 cho thống kê tương ứng.
- Khi nạp checkpoint FFN thường để dựng biến thể H-MoE, nạp các trọng số khớp của encoder, CTC, attention và các phần chung. Khởi tạo mới expert/router và kiểm tra các khóa thiếu hoặc dư giới hạn ở FFN được thay. Khi nạp checkpoint H-MoE, khôi phục trực tiếp expert và router đã lưu. Checkpoint tiếng Việt và tokenizer đi kèm lấy theo trang dự án ViCocktail. Config và `odim` hiệu lực của checkpoint đó vẫn cần kiểm tra khi có artifact. [Trang dự án ViCocktail](https://github.com/nguyenvulebinh/viCocktail)
- Tạo mẫu đơn phương thức là một phần của biến thể H-MoE. Nếu cần tách ảnh hưởng của kiến trúc H-MoE khỏi ảnh hưởng của dropout khi phân tích WER, thêm đối chứng FFN thường với cùng lịch dropout và ghi riêng thí nghiệm đó.

## 4. Kiểm tra nhỏ và tiêu chí đạt

| Kiểm tra | Đạt khi |
| --- | --- |
| FFN thường | Config cũ thiếu `use_hmoe` vẫn chọn FFN thường. So khóa trọng số và output với baseline cố định, và chạy forward/backward cùng đường giải mã trên một model nhỏ. |
| Một layer H-MoE | Dùng hook để ghi expert nào nhận từng token. Mỗi token đi qua đúng một expert audio và một expert visual. So đầu ra với phép trộn tính trực tiếp bằng trọng số router. |
| Toàn decoder và tổng loss | Chạy E2E với tensor giả, dùng encoder nhỏ hoặc encoder giả có cùng hợp đồng tensor, và chạy CTC thật. Xác nhận `loss_ctc`, `loss_att`, loss tổng và gradient của cả ba router ở từng layer. |
| Mask và modality | Ép một batch có đủ AV, audio-only, video-only. Đổi logit ở vị trí padding và xác nhận loss router không đổi. Thử batch thiếu một hoặc cả hai loại đơn phương thức, rồi kiểm tra loss hữu hạn. Xác nhận encoder zero đúng feature stream cho từng mẫu. |
| Giải mã | Chạy beam search ngắn trên memory giả với cả hai cấu hình. So điểm token cuối giữa decoder nhận cả prefix và đường có cache với dropout tắt. Kiểm tra kích thước cache ở hai bước liên tiếp. |
| Lưu và nạp | Lưu rồi nạp lại cấu hình và trọng số của model H-MoE nhỏ. Sau khi nạp, decoder vẫn bật H-MoE và cho kết quả khớp ở chế độ eval. |

Lệnh kiểm tra từ gốc `Vietnamese-MoHAVE` trong môi trường đã cài thư viện của AVSRCocktail:

```bash
git submodule update --init references/AVSRCocktail
run_dir=$(bash scripts/prepare_avsrcocktail.sh)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$run_dir" \
python -m unittest discover -s tests -p test_hmoe.py -v
```

Báo cáo ghi file/hàm đã sửa, cách bật H-MoE, kiểm tra đã chạy và mục chưa xác minh. Script train hiện hỗ trợ `--dataset vicocktail --streaming_dataset`; loader tách validation nhỏ từ train sau shuffle, giữ chín split test ngoài quy trình train. Notebook Kaggle smoke run nằm tại [kaggle_vicocktail_hmoe.ipynb](../notebooks/kaggle_vicocktail_hmoe.ipynb). [Dữ liệu ViCocktail](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail)

## 5. Kết quả triển khai

Các file thay đổi nằm trong [avsrcocktail/](../avsrcocktail) và bài kiểm tra nằm tại [tests/test_hmoe.py](../tests/test_hmoe.py).

| File | Thay đổi |
| --- | --- |
| [hierarchical_moe.py](../avsrcocktail/src/nets/backend/transformer/hierarchical_moe.py) | File mới chứa expert, router và loss phụ. |
| [decoder.py](../avsrcocktail/src/nets/backend/transformer/decoder.py) và [decoder_layer.py](../avsrcocktail/src/nets/backend/transformer/decoder_layer.py) | Chọn loại FFN, gọi nó sau cross-attention và gom loss theo layer. |
| [e2e_asr_avhubert.py](../avsrcocktail/src/nets/backend/e2e_asr_avhubert.py) và [avhubert.py](../avsrcocktail/src/nets/backend/backbones/avhubert.py) | Lấy mẫu modality, zero nhánh tương ứng trước fusion và cộng router loss. |
| [configuration_avhubert_avsr.py](../avsrcocktail/src/avhubert_avsr/configuration_avhubert_avsr.py) và [avhubert_avsr_model.py](../avsrcocktail/src/avhubert_avsr/avhubert_avsr_model.py) | Lưu cờ H-MoE trong config và nạp checkpoint FFN thường hoặc H-MoE. |
| [train.py](../avsrcocktail/script/train.py) | Nối công tắc H-MoE, tokenizer và resume vào CLI upstream. |
| [vicocktail_dataset.py](../avsrcocktail/src/dataset/vicocktail_dataset.py) | Stream split train đã ghim revision, tạo validation holdout và chuyển video bytes thành MP4 tạm theo batch cho collator. |
| [kaggle_vicocktail_hmoe.ipynb](../notebooks/kaggle_vicocktail_hmoe.ipynb) | Clone code, giữ Torch CUDA có sẵn, cài TorchCodec tương thích với phiên bản Torch, tải AV1 và chạy smoke train 5 bước. |

Ví dụ xem đúng các dòng sửa trong decoder:

```bash
git diff --no-index \
  references/AVSRCocktail/src/nets/backend/transformer/decoder.py \
  avsrcocktail/src/nets/backend/transformer/decoder.py
```

- `HierarchicalMoE.forward()` chọn một FFN trong mỗi nhóm và chỉ chạy expert có token được giao. Khi train, nó tính ba loss theo Figure 3(c), Eq. (6), (10)–(15). Router dùng xác suất còn gradient và chỉ số argmax để thống kê tần suất. [MoHAVE](https://arxiv.org/html/2502.10447v2#S4)
- `Decoder.__init__()` chọn FFN theo `use_hmoe`. `Decoder.forward()` và `DecoderLayer.forward()` truyền mask và gom loss theo từng lượt forward. `forward_one_step()` dùng cùng các layer với hợp đồng cache cũ.
- `E2E._sample_modalities()` chọn audio-only, video-only hoặc AV theo từng mẫu. `AVHubertModel.forward_gen()` zero feature tương ứng trước fusion. `E2E.forward()` cộng loss router với CTC/attention, dùng token đích khác `ignore_id` để loại padding.
- `AVHubertAVSR.from_training_checkpoint(path, use_hmoe=True)` chuyển checkpoint FFN thường sang H-MoE, kiểm tra các khóa thay đổi chỉ thuộc FFN, rồi khởi tạo mới expert và router. Các lần nạp checkpoint H-MoE dùng lại cấu hình đã lưu. `script/train.py` nhận `--use_hmoe`, `--tokenizer_model` và `--tokenizer_units`; resume dùng kiến trúc trong checkpoint của lượt train.

Các lựa chọn triển khai theo kế hoạch là 25% tổng xác suất bỏ một luồng, chia đều hai modality, áp dụng z-loss cho ba router, lấy trung bình qua các layer và khởi tạo mới mọi expert. Các nhóm unimodal rỗng đóng góp 0 vào load biasing.

Loader ViCocktail vượt **2/2 kiểm tra CPU**: train/validation tách đúng từ stream giả lập, label bytes đổi thành text và MP4 bytes chỉ được ghi tạm trong thời gian collator chạy. Notebook JSON và Python files qua kiểm tra cú pháp. Bộ H-MoE trước đó đã đạt 5/5 bài kiểm tra CPU như ghi nhận bên trên; lượt này chưa chạy lại được vì môi trường Python hiện thiếu `torchaudio`.

Lệnh tái chạy với checkpoint chính thức từ gốc repo thí nghiệm:

```bash
git submodule update --init references/AVSRCocktail references/viCocktail
run_dir=$(bash scripts/prepare_avsrcocktail.sh)
VICOCKTAIL_AV1_CHECKPOINT="$PWD/artifacts/av1" \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$run_dir" OMP_NUM_THREADS=2 \
python -m unittest discover -s tests -p test_hmoe.py -v
```

Chưa chạy stream từ Hugging Face trong môi trường này, collator trên Kaggle, CUDA FP16, DDP trên hai T4, train thật hoặc WER. Notebook yêu cầu push nhánh lên GitHub và tự điền `REPO_URL`; repo local hiện chưa có remote. Chín split test và evaluator WER vẫn là bước riêng sau smoke/train.
