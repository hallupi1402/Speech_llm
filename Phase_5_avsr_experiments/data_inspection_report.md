# ViCocktail sample inspection

## Scope

Streamed up to 5 examples from [`nguyenvulebinh/ViCocktail`](https://huggingface.co/datasets/nguyenvulebinh/ViCocktail), config `default`, split `test_snr_n5_interferer_1`. The shared terminal output contains full metadata for 4 examples; the fifth is truncated.

## Observed

- WebDataset examples expose `label`, `length`, `sample_id`, and `video` as binary fields; `__key__` and `__url__` are strings.
- `label` decodes to Vietnamese transcript text. It is separate from the MP4, not an embedded subtitle.
- The `video` bytes contain H.264 video and AAC audio. In the 4 complete examples, video is 96×96 at 25 FPS; audio is 16 kHz, mono.
- Container durations were 8.32, 4.32, 5.952, and 10.24 seconds.
- `length` decoded only as byte strings (`206`, `100`, `147`, `252`); its unit and relation to media duration are not yet confirmed.

## Preliminary assessment

The media dimensions and rates look compatible with an AV-HuBERT-style AVSR input, which is promising for MoHAVE. However, the 96×96 frame size alone does not prove the frames are mouth-region crops. Transcript/audio alignment, the meaning of `length`, and the exact MoHAVE loader and Vietnamese tokenizer requirements remain unchecked. MoHAVE's paper reports experiments on LRS3 and MuAViC, not ViCocktail, so fine-tuning compatibility is not established by this sample check alone ([MoHAVE paper](https://arxiv.org/abs/2502.10447)).

## Next checks

1. View a few frames to confirm they are aligned mouth crops.
2. Listen to each clip and compare it with `label`.
3. Inspect per-stream frame counts/durations and determine what `length` measures.
4. Compare the sample layout and Vietnamese text handling with the selected MoHAVE training pipeline.
