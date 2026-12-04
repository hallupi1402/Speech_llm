import os
import sys
os.sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__))))
import torch
from datasets import load_from_disk
from src.dataset.avhubert_dataset import load_audio, load_video, cut_or_pad, AudioTransform, VideoTransform, DataCollator
from src.dataset.vicocktail_dataset import load_vicocktail_datasets, ViCocktailDataCollator
from src.tokenizer.spm_tokenizer import TextTransform
from src.avhubert_avsr.avhubert_avsr_model import AVHubertAVSR, get_beam_search_decoder
from src.avhubert_avsr.configuration_avhubert_avsr import AVHubertAVSRConfig
from transformers import TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_callback import TrainerState
from src.custom_trainer import AVSRTrainer
from transformers.trainer_utils import IntervalStrategy, get_last_checkpoint
import safetensors.torch
import datasets
import time
import argparse
import hashlib
import glob
import json
import statistics
import math

os.environ["HF_HUB_ETAG_TIMEOUT"] = "600"  # seconds
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"
os.environ.setdefault("WANDB_PROJECT", "mcorec")


def _module_digest(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class CheckSmokeOptimizerStep(TrainerCallback):
    def __init__(self, accelerator):
        self.accelerator = accelerator

    def on_step_end(self, args, state, control, **kwargs):
        if self.accelerator.optimizer_step_was_skipped:
            raise FloatingPointError(f"[HMOE_SMOKE] step={state.global_step}: FP16 optimizer update skipped")
        print(f"[HMOE_SMOKE] step={state.global_step}: FP16 optimizer updated", flush=True)


class HMoESmokeTrainer(AVSRTrainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        e2e = self.accelerator.unwrap_model(model).avsr
        metrics = e2e.smoke_metrics
        if metrics is None:
            raise AssertionError("Smoke batch did not report H-MoE metrics")

        mode_names = {(True, True): "AV", (True, False): "audio", (False, True): "video"}
        mode = mode_names[metrics["mode"]]
        step = self.state.global_step + 1
        scaler = self.accelerator.scaler
        scale = scaler.get_scale() if scaler is not None else 1.0
        step_context = f"step={step} mode={mode} grad_scale={scale:g}"
        route_log = []
        router_norms = []
        for index, layer in enumerate(e2e.decoder.decoders):
            moe = layer.feed_forward
            routes = moe.last_smoke_routing
            valid_count = routes["valid_tokens"]
            if sum(routes["audio_counts"]) != valid_count or sum(routes["visual_counts"]) != valid_count:
                raise AssertionError(f"Decoder layer {index}: expert routing count mismatch")
            route_log.append(f"L{index}:A{routes['audio_counts']}/V{routes['visual_counts']}")

            for name in ("audio_router", "visual_router", "group_router"):
                grad = getattr(moe, name).weight.grad
                context = f"{step_context} decoder layer {index} {name}"
                if grad is None:
                    raise AssertionError(f"{context}: missing gradient")
                if not torch.isfinite(grad).all():
                    raise FloatingPointError(f"{context}: gradient contains NaN or Inf")
                norm = float(grad.detach().float().norm().item()) / scale
                if norm == 0:
                    raise AssertionError(f"{context}: zero gradient")
                router_norms.append(norm)

            for group in ("audio", "visual"):
                experts = getattr(moe, f"{group}_experts")
                for expert_index, count in enumerate(routes[f"{group}_counts"]):
                    if not count:
                        continue
                    grads = [
                        param.grad for param in experts[expert_index].parameters()
                        if param.grad is not None
                    ]
                    if not grads or not all(torch.isfinite(grad).all() for grad in grads):
                        raise FloatingPointError(
                            f"{step_context} decoder layer {index} {group} expert {expert_index}: missing/non-finite gradient"
                        )
                    if not any(float(grad.detach().float().norm().item()) > 0 for grad in grads):
                        raise AssertionError(
                            f"Decoder layer {index} {group} expert {expert_index}: zero gradient"
                        )

        print(
            f"[HMOE_SMOKE] {step_context} "
            f"loss={metrics['loss']:.5f} ctc={metrics['loss_ctc']:.5f} "
            f"att={metrics['loss_att']:.5f} "
            f"router_bal={metrics['router_losses'][0]:.5f} "
            f"router_bias={metrics['router_losses'][1]:.5f} "
            f"router_z={metrics['router_losses'][2]:.5f} "
            f"router_grad_min={min(router_norms):.3e} routes={' '.join(route_log)}",
            flush=True,
        )
        return loss


class BenchmarkTrainer(AVSRTrainer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.clip_frames = []

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.clip_frames.extend(inputs["video_lengths"].tolist())
        return super().training_step(model, inputs, num_items_in_batch)


class BenchmarkSteps(TrainerCallback):
    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.seconds = []
        self.skipped = 0

    def on_step_end(self, args, state, control, **kwargs):
        self.skipped += int(self.accelerator.optimizer_step_was_skipped)
        if state.global_step >= 10:
            torch.cuda.synchronize()
            now = time.perf_counter()
            if state.global_step > 10:
                self.seconds.append(now - self.last_step)
            self.last_step = now


class Stage1Pilot(TrainerCallback):
    log_tag = "PILOT"

    def __init__(self, accelerator, stop_step):
        self.accelerator = accelerator
        self.stop_step = stop_step
        self.skipped = 0
        self.consecutive_skips = 0

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        skipped = self.accelerator.optimizer_step_was_skipped
        self.skipped += int(skipped)
        self.consecutive_skips = self.consecutive_skips + 1 if skipped else 0
        if skipped or state.global_step % 100 == 0 or state.global_step == self.stop_step:
            print(f"[{self.log_tag}] step={state.global_step} skipped={self.skipped} "
                  f"lr={optimizer.param_groups[0]['lr']:.8g} "
                  f"scale={self.accelerator.scaler.get_scale():g} "
                  f"peak_reserved_gib={torch.cuda.max_memory_reserved() / 2**30:.2f}", flush=True)
        if self.consecutive_skips >= 5:
            raise FloatingPointError("Five consecutive skipped optimizer updates")
        if state.global_step == self.stop_step:
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "train_loss"):
            if key in logs and not math.isfinite(logs[key]):
                raise FloatingPointError(f"step={state.global_step} non-finite {key}")


class Stage1Checks(Stage1Pilot):
    log_tag = "STAGE1"

    def on_step_end(self, args, state, control, **kwargs):
        super().on_step_end(args, state, control, **kwargs)
        if state.global_step == self.stop_step:
            control.should_evaluate = True
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        print(f"[STAGE1_CHECKPOINT_SAVED] {state.global_step}", flush=True)


@torch.inference_mode()
def validation_wer(model, rows, collator, tokenizer, step, *, tag="PILOT_WER"):
    from jiwer import process_words

    model.eval()
    if model.avsr.proj_decoder is not None:
        raise ValueError("Pilot beam search expects equal encoder and decoder dimensions")
    beam = get_beam_search_decoder(model.avsr, tokenizer.token_list).eval().to(model.device)
    references, predictions, ids = [], [], []
    for row in rows:
        batch = collator([row])
        features = model.avsr.encoder(
            input_features=batch["audios"].to(model.device),
            video=batch["videos"].to(model.device),
        ).last_hidden_state.squeeze(0)
        hypotheses = beam(features)
        prediction = tokenizer.post_process(hypotheses[0].yseq[1:].cpu()) if hypotheses else ""
        predictions.append(prediction.replace("<eos>", "").strip())
        references.append(row["label"])
        ids.append(str(row.get("sample_id")))
    if len(ids) != 32:
        raise RuntimeError("Expected 32 validation clips")
    result = process_words(references, predictions)
    print(f"[{tag}] " + json.dumps({
        "step": step, "clips": len(ids), "wer": result.wer,
        "errors": result.substitutions + result.deletions + result.insertions,
        "words": result.hits + result.substitutions + result.deletions,
        "sample_digest": hashlib.sha256(str(ids).encode()).hexdigest(),
    }), flush=True)
    return result.wer


class Stage1Trainer(AVSRTrainer):
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if not hasattr(self, "wer_rows"):
            self.wer_rows = list(self.eval_dataset.take(32))
        was_training = self.model.training
        try:
            wer = validation_wer(
                self.model, self.wer_rows, self.valid_data_collator, self.wer_tokenizer,
                self.state.global_step, tag="STAGE1_WER",
            )
        finally:
            self.model.train(was_training)
        metrics = {f"{metric_key_prefix}_wer": wer}
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics

# NCCL_DEBUG=WARN OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node 2 script/train.py \
# --streaming_dataset \
# --include_mcorec \
# --batch_size 6 \
# --max_steps 400000 \
# --gradient_accumulation_steps 2 \
# --save_steps 2000 \
# --eval_steps 2000 \
# --log_interval 25 \
# --learning_rate 1e-4 \
# --warmup_steps 4000 \
# --checkpoint_name mcorec_finetuning \
# --model_name_or_path ./model-bin/avsr_cocktail \
# --output_dir ./model-bin



def load_avsr_dataset(cache_dir='data-bin/cache', include_mcorec=False, streaming=False):
    # streaming=True to avoid downloading all dataset at once, but it can be crash if network is unstable
    # streaming=False to download all dataset at once, it take time and around 1.5TB disk space. More stable.

    def format_sample(sample):
        sample['label'] = str(sample['label'], encoding='utf-8')
        sample['length'] = int(sample['length'])
        sample['sample_id'] = str(sample['sample_id'], encoding='utf-8')
        return sample
    
    # Load dataset
    finished_loading = False
    try_times = 0
    max_try_times = 5

    while not finished_loading:
        try:
            # Load dataset. It's quite bigdataset and sometime downloading can break. You can simple retry.
            lrs2 = datasets.load_dataset("nguyenvulebinh/AVYT", "lrs2", streaming=streaming, cache_dir=cache_dir).remove_columns(['__key__', '__url__'])
            vox2 = datasets.load_dataset("nguyenvulebinh/AVYT", "vox2", streaming=streaming, cache_dir=cache_dir).remove_columns(['__key__', '__url__'])
            avyt = datasets.load_dataset("nguyenvulebinh/AVYT", "avyt", streaming=streaming, cache_dir=cache_dir).remove_columns(['__key__', '__url__'])
            avyt_mix = datasets.load_dataset("nguyenvulebinh/AVYT", "avyt-mix", streaming=streaming, cache_dir=cache_dir).remove_columns(['__key__', '__url__'])
            # Load mcorec dataset. Ensure you have permission to use this dataset.
            if include_mcorec:
                print("Loading MCoRec dataset")
                mcorec_dataset = datasets.load_dataset("MCoRecChallenge/MCoRec", streaming=streaming, cache_dir=cache_dir).remove_columns(['__key__', '__url__'])
            finished_loading = True
        except Exception as e:
            try_times += 1
            if try_times >= max_try_times:
                raise e
            time.sleep(10)
    
    if not streaming:
        # That mean above datasets are already downloaded and cached
        list_datasets = [lrs2, vox2, avyt, avyt_mix]
        if include_mcorec:
            list_datasets.append(mcorec_dataset)
        for ds in list_datasets:
            for split in ds.keys():
                split_size = len(ds[split])
                if split_size > 10000:
                    num_shards = max(20, split_size // 10000)
                else:
                    num_shards = 1
                ds[split] = ds[split].to_iterable_dataset(num_shards=num_shards)
                print(f"Split {split} has {split_size} samples and {ds[split].num_shards} shards")

    if include_mcorec:
        map_dataset_probabilities = {
            "lrs2": 0.25,
            "vox2": 0.10,
            "avyt": 0.20,
            "avyt-mix": 0.25,
            "mcorec": 0.2,
        }
    else:
        map_dataset_probabilities = {
            "lrs2": 0.3,
            "vox2": 0.2,
            "avyt": 0.25,
            "avyt-mix": 0.25,
        }
    
    map_datasets = {
        "lrs2": {
            "probabilities": map_dataset_probabilities["lrs2"],
            "dataset": {
                "train": datasets.concatenate_datasets([
                    lrs2["train"], 
                    lrs2["pretrain"]
                ]),
                "valid": datasets.concatenate_datasets([
                    lrs2["valid"], 
                    lrs2["test_snr_0_interferer_2"]
                ]) if not include_mcorec else None
            },
        },
        "vox2": {
            "probabilities": map_dataset_probabilities["vox2"],
            "dataset": {
                "train": vox2["dev"],
                "valid": None,
            },
        },
        "avyt": {
            "probabilities": map_dataset_probabilities["avyt"],
            "dataset": {
                "train": datasets.concatenate_datasets([
                    avyt['talking'], 
                    avyt['silent']
                ]),
                "valid": None,
            },
        },
        "avyt-mix": {
            "probabilities": map_dataset_probabilities["avyt-mix"],
            "dataset": {
                "train": avyt_mix["train"],
                "valid": avyt_mix["test"] if not include_mcorec else None,
            },
        },
        "mcorec": {
            "probabilities": map_dataset_probabilities["mcorec"] if include_mcorec else 0,
            "dataset": {
                "train": mcorec_dataset["train"] if include_mcorec else None,
                "valid": mcorec_dataset["valid"] if include_mcorec else None,
            },
        }
    }
    print("map_datasets\n", map_datasets)
    
    train_dataset = datasets.interleave_datasets([item['dataset']['train'] for item in map_datasets.values() if item['dataset']['train'] is not None], 
                                                 seed=11,
                                                 probabilities=[item['probabilities'] for item in map_datasets.values() if item['dataset']['train'] is not None], 
                                                 stopping_strategy='all_exhausted')
    valid_dataset = datasets.interleave_datasets([item['dataset']['valid'] for item in map_datasets.values() if item['dataset']['valid'] is not None],
                                                 stopping_strategy='first_exhausted')
    
    train_dataset = train_dataset.map(format_sample)
    valid_dataset = valid_dataset.map(format_sample)
    
    # load lrs2 for interference speech
    # interference_speech = None
    print("Loading interference speech dataset. Actual file around 10GB need to download. This may take a while...")
    interference_speech = datasets.load_dataset("nguyenvulebinh/AVYT", "lrs2", cache_dir=cache_dir, data_files='lrs2/lrs2-train-*.tar').remove_columns(['__key__', '__url__'])['train']
    return train_dataset, valid_dataset, interference_speech


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--streaming_dataset", action="store_true", default=False)
    parser.add_argument("--include_mcorec", action="store_true", default=False)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--max_steps", type=int, default=400000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--save_steps", type=int, default=2000)
    parser.add_argument("--eval_steps", type=int, default=2000)
    parser.add_argument("--log_interval", type=int, default=25)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=4000)
    parser.add_argument("--resume_from_checkpoint", action="store_true", default=False)
    parser.add_argument("--use_hmoe", action="store_true")
    parser.add_argument("--dataset", choices=("avyt", "vicocktail"), default="avyt")
    parser.add_argument("--dataset_revision", default="cbbfea2e3135d00ec2a1df9303bd4a26b1e802f7")
    parser.add_argument("--validation_samples", type=int, default=1024)
    parser.add_argument("--shuffle_buffer", type=int, default=10000)
    parser.add_argument("--dataloader_num_workers", type=int, default=10)
    parser.add_argument("--save_total_limit", type=int, default=500)
    parser.add_argument("--freeze_encoder", action="store_true")
    parser.add_argument("--train_decoder_only", action="store_true")
    parser.add_argument("--hmoe_smoke_check", action="store_true")
    parser.add_argument("--smoke_fp16", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--pilot_stop_step", type=int, default=0)
    parser.add_argument("--stage1_long", action="store_true")
    parser.add_argument("--train_row_offset", type=int, default=0)
    parser.add_argument("--tokenizer_model")
    parser.add_argument("--tokenizer_units")
    parser.add_argument("--checkpoint_name", type=str, default="avsr_avhubert_ctcattn")
    parser.add_argument("--model_name_or_path", type=str, default="./model-bin/avsr_cocktail") # Or None to train from scratch
    parser.add_argument("--report_to", type=str, default="none") # wandb or none
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), f"model-bin"))

    args = parser.parse_args()
    if args.smoke_fp16 and not args.hmoe_smoke_check:
        parser.error("--smoke_fp16 requires --hmoe_smoke_check")
    if args.hmoe_smoke_check and (
        not args.use_hmoe
        or not args.train_decoder_only
        or args.dataset != "vicocktail"
        or args.max_steps < 5
        or args.batch_size != 1
        or args.gradient_accumulation_steps != 1
    ):
        parser.error("H-MoE smoke check requires ViCocktail H-MoE decoder-only training, batch 1, and at least 5 steps")
    if args.train_row_offset < 0 or (args.train_row_offset and args.dataset != "vicocktail"):
        parser.error("--train_row_offset must be nonnegative and applies to ViCocktail only")
    if args.pilot_stop_step and not (
        args.dataset == "vicocktail" and args.train_decoder_only
        and args.warmup_steps < args.pilot_stop_step < args.max_steps
        and not (args.resume_from_checkpoint or args.benchmark or args.hmoe_smoke_check)
    ):
        parser.error("Pilot requires a fresh ViCocktail decoder run ending after warmup")
    if args.stage1_long and (
        args.dataset != "vicocktail" or not args.train_decoder_only
        or args.hmoe_smoke_check or args.benchmark or args.pilot_stop_step
        or args.batch_size != 2 or args.gradient_accumulation_steps != 1
        or args.eval_steps != args.save_steps or args.validation_samples < 32
    ):
        parser.error("Stage 1 requires ViCocktail decoder training, batch 2, and matching save/eval intervals")
    if args.hmoe_smoke_check or args.benchmark or args.pilot_stop_step or args.stage1_long:
        set_seed(42)

    streaming_dataset = True if args.streaming_dataset else False
    include_mcorec = True if args.include_mcorec else False
    batch_size = args.batch_size
    max_steps = args.max_steps
    gradient_accumulation_steps = args.gradient_accumulation_steps
    save_steps = args.save_steps
    eval_steps = args.eval_steps
    log_interval = args.log_interval
    learning_rate = args.learning_rate
    warmup_steps = args.warmup_steps
    resume_from_checkpoint = True if args.resume_from_checkpoint else False
    checkpoint_name = args.checkpoint_name
    model_name_or_path = args.model_name_or_path # Or None to train from scratch
    output_dir = os.path.join(args.output_dir, checkpoint_name)
    report_to = args.report_to
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)


    # Load text transform
    sp_model_path = args.tokenizer_model or os.path.join(os.path.dirname(os.path.dirname(__file__)), "src/tokenizer/spm/unigram/unigram5000.model")
    dict_path = args.tokenizer_units or os.path.join(os.path.dirname(os.path.dirname(__file__)), "src/tokenizer/spm/unigram/unigram5000_units.txt")
    text_transform = TextTransform(
        sp_model_path=sp_model_path,
        dict_path=dict_path,
    )
    
    # Load from pretrained checkpoint
    if resume_from_checkpoint:
        model_name_or_path = get_last_checkpoint(output_dir)
        if model_name_or_path is None:
            parser.error(f"No training checkpoint found in {output_dir}")
        if args.stage1_long:
            required = ("config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt",
                        "scaler.pt", "rng_state.pth")
            if not all(os.path.isfile(os.path.join(model_name_or_path, file)) for file in required):
                parser.error(f"Incomplete stage 1 checkpoint: {model_name_or_path}")
            state = TrainerState.load_from_json(os.path.join(model_name_or_path, "trainer_state.json"))
            if (state.max_steps != max_steps or state.train_batch_size != batch_size
                    or not state.best_model_checkpoint or not os.path.isdir(state.best_model_checkpoint)):
                parser.error("Resume requires the original stage 1 schedule, batch size and best checkpoint")
        avsr_model = AVHubertAVSR.from_training_checkpoint(model_name_or_path)
        if args.stage1_long and avsr_model.config.use_hmoe != args.use_hmoe:
            parser.error("Resume requires the same decoder architecture")
        if args.use_hmoe and not avsr_model.config.use_hmoe:
            parser.error("To convert a dense checkpoint to H-MoE, start a new run with --model_name_or_path")
    elif model_name_or_path is not None and os.path.exists(model_name_or_path):
        print("Loading pretrained model from", model_name_or_path)
        avsr_model = AVHubertAVSR.from_training_checkpoint(model_name_or_path, use_hmoe=args.use_hmoe)
    else:
        # Load from scratch
        print("Loading model from scratch")
        avsr_config = AVHubertAVSRConfig(odim=len(text_transform.token_list), use_hmoe=args.use_hmoe)
        avsr_model = AVHubertAVSR(avsr_config)
        
        # Load pretrained encoder checkpoint
        encoder_pretrained_checkpoint = "nguyenvulebinh/avhubert_encoder_large_noise_pt_noise_ft_433h" # AVHubert encoder original (https://facebookresearch.github.io/av_hubert/)
        print("Loading pretrained encoder from", encoder_pretrained_checkpoint)
        encoder_pretrained = avsr_model.avsr.encoder.from_pretrained(
            encoder_pretrained_checkpoint, 
            cache_dir=os.path.join(os.path.dirname(os.path.dirname(__file__)), "model-bin")
        )
        avsr_model.avsr.encoder.load_state_dict(encoder_pretrained.state_dict())

    if avsr_model.config.odim != len(text_transform.token_list):
        parser.error("Tokenizer vocabulary size differs from the checkpoint odim")
    if args.train_decoder_only:
        avsr_model.requires_grad_(False)
        avsr_model.avsr.decoder.requires_grad_(True)
        if avsr_model.avsr.proj_decoder is not None:
            avsr_model.avsr.proj_decoder.requires_grad_(True)

        # Trainer calls model.train() again before each step.
        def keep_frozen_in_eval(module, inputs):
            module.eval()

        avsr_model.avsr.encoder.register_forward_pre_hook(keep_frozen_in_eval)
        avsr_model.avsr.ctc.register_forward_pre_hook(keep_frozen_in_eval)
    elif args.freeze_encoder:
        avsr_model.avsr.encoder.requires_grad_(False)
    print("Trainable parameters:", sum(p.numel() for p in avsr_model.parameters() if p.requires_grad))
    print("Encoder / CTC / decoder trainable:", *(
        any(p.requires_grad for p in module.parameters())
        for module in (avsr_model.avsr.encoder, avsr_model.avsr.ctc, avsr_model.avsr.decoder)
    ))
    encoder_digest = None
    if args.benchmark:
        avsr_model.avsr.benchmark_av = True
    if args.hmoe_smoke_check:
        if any(param.requires_grad for param in avsr_model.avsr.encoder.parameters()):
            parser.error("H-MoE smoke check requires the encoder to be frozen")
        avsr_model.avsr.hmoe_smoke_check = True
        for layer in avsr_model.avsr.decoder.decoders:
            layer.feed_forward.enable_smoke_tracking()
        encoder_digest = _module_digest(avsr_model.avsr.encoder)
    
    # Load dataset
    if args.dataset == "vicocktail":
        if not streaming_dataset:
            parser.error("ViCocktail currently uses streaming; pass --streaming_dataset")
        train_dataset, valid_dataset = load_vicocktail_datasets(
            revision=args.dataset_revision,
            validation_samples=args.validation_samples,
            shuffle_buffer=args.shuffle_buffer,
        )
        if args.train_row_offset:
            train_dataset = train_dataset.skip(args.train_row_offset)
        interference_dataset = None
        collator_type = ViCocktailDataCollator
    else:
        train_dataset, valid_dataset, interference_dataset = load_avsr_dataset(streaming=streaming_dataset, include_mcorec=include_mcorec)
        collator_type = DataCollator
        
    train_av_data_collator = collator_type(
        text_transform=text_transform,
        audio_transform=AudioTransform(subset="train", speech_dataset=interference_dataset),
        video_transform=VideoTransform(subset="train"),
    )
    valid_av_data_collator = collator_type(
        text_transform=text_transform,
        audio_transform=AudioTransform(subset="test"),
        video_transform=VideoTransform(subset="test"),
    )
    
    
    print("train_dataset\n", train_dataset)
    print("valid_dataset\n", valid_dataset)
    
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        logging_dir=os.path.join(output_dir, "log"),
        # group_by_length=True,
        # length_column_name='length',
        label_names = ["labels"],
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        # auto_find_batch_size = True,
        # max_grad_norm=0.1,
        eval_strategy=IntervalStrategy.NO if args.hmoe_smoke_check or args.benchmark or args.pilot_stop_step else IntervalStrategy.STEPS,
        save_strategy=IntervalStrategy.NO if args.benchmark or args.pilot_stop_step else IntervalStrategy.STEPS,
        max_steps = max_steps,
        gradient_accumulation_steps=gradient_accumulation_steps,
        metric_for_best_model="wer" if args.stage1_long else "loss",
        load_best_model_at_end=args.stage1_long,
        greater_is_better=False,
        fp16=args.smoke_fp16 or not args.hmoe_smoke_check,
        gradient_checkpointing=False, 
        ddp_find_unused_parameters=True if avsr_model.config.use_hmoe else None,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        # save_only_model=True, # WARNING: this will save only model and not optimizer, scheduler, etc.
        save_steps=5 if args.hmoe_smoke_check else save_steps,
        eval_steps=eval_steps,
        logging_steps=1 if args.hmoe_smoke_check else log_interval,
        logging_nan_inf_filter=not (args.pilot_stop_step or args.stage1_long),
        learning_rate=learning_rate,
        weight_decay=0.005,
        warmup_steps=0 if args.hmoe_smoke_check else warmup_steps,
        save_total_limit=args.save_total_limit,
        ignore_data_skip=args.dataset != "vicocktail",
        dataloader_drop_last=True,
        dataloader_pin_memory=True,
        # save_safetensors=False,
        report_to="none" if args.hmoe_smoke_check else report_to,  # enable logging to W&B,
        # report_to="none",
        run_name=checkpoint_name,  # name of the W&B run (optional)
        accelerator_config={
            "dispatch_batches": False
        }
        # dispatch_batches=False
        # ddp_find_unused_parameters=True
    )
    
    trainer_class = AVSRTrainer
    if args.stage1_long:
        trainer_class = Stage1Trainer
    elif args.benchmark:
        trainer_class = BenchmarkTrainer
    elif args.hmoe_smoke_check:
        trainer_class = HMoESmokeTrainer
    trainer = trainer_class(
        model=avsr_model,
        data_collator=train_av_data_collator,
        valid_data_collator=valid_av_data_collator,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
    )

    if args.smoke_fp16 or args.benchmark or args.pilot_stop_step or args.stage1_long:
        scaler = trainer.accelerator.scaler
        if scaler is None:
            raise RuntimeError("Expected an FP16 GradScaler")
        if not resume_from_checkpoint:
            scaler_state = scaler.state_dict()
            scaler_state["scale"] = 1024.0
            scaler.load_state_dict(scaler_state)
        if args.smoke_fp16:
            trainer.add_callback(CheckSmokeOptimizerStep(trainer.accelerator))

    if args.benchmark:
        benchmark = BenchmarkSteps(trainer.accelerator)
        trainer.add_callback(benchmark)
    if args.pilot_stop_step:
        pilot = Stage1Pilot(trainer.accelerator, args.pilot_stop_step)
        trainer.add_callback(pilot)
        validation_wer(avsr_model, valid_dataset.take(32), valid_av_data_collator, text_transform, 0)
    if args.stage1_long:
        trainer.wer_tokenizer = text_transform
        trainer.add_callback(Stage1Checks(trainer.accelerator, max_steps))
    if args.hmoe_smoke_check or args.benchmark or args.pilot_stop_step or args.stage1_long:
        torch.cuda.reset_peak_memory_stats()
    if not resume_from_checkpoint:
        trainer.train()
    else:
        print(f"Resuming from checkpoint: {model_name_or_path}", flush=True)
        trainer.train(resume_from_checkpoint=model_name_or_path)

    if args.pilot_stop_step:
        step = trainer.state.global_step
        if step != args.pilot_stop_step:
            raise RuntimeError(f"Pilot stopped early at step {step}")
        print(f"[PILOT_COMPLETE] steps={step} skipped={pilot.skipped} "
              f"peak_allocated_gib={torch.cuda.max_memory_allocated() / 2**30:.2f} "
              f"peak_reserved_gib={torch.cuda.max_memory_reserved() / 2**30:.2f}", flush=True)
        validation_wer(avsr_model, valid_dataset.take(32), valid_av_data_collator, text_transform, step)
    elif args.benchmark:
        if len(benchmark.seconds) != args.max_steps - 10 or not trainer.clip_frames:
            raise RuntimeError("Incomplete benchmark timings")
        frames = sorted(trainer.clip_frames)
        print("[BENCHMARK] " + json.dumps({
            "gpu": torch.cuda.get_device_name(),
            "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "steps": trainer.state.global_step,
            "skipped_updates": benchmark.skipped,
            "timed_steps": len(benchmark.seconds),
            "mean_seconds": statistics.mean(benchmark.seconds),
            "median_seconds": statistics.median(benchmark.seconds),
            "clips": len(frames),
            "clip_frames_p90": frames[(9 * len(frames) - 1) // 10],
            "clip_frames_max": frames[-1],
            "clip_frames_digest": hashlib.sha256(str(trainer.clip_frames).encode()).hexdigest(),
            "grad_scale": trainer.accelerator.scaler.get_scale(),
        }), flush=True)
    elif args.dataset == "vicocktail":
        if args.stage1_long:
            if not trainer.state.best_model_checkpoint or trainer.state.best_metric is None:
                raise RuntimeError("Stage 1 completed without a validation checkpoint")
            print(f"[STAGE1_BEST] checkpoint={trainer.state.best_model_checkpoint} "
                  f"wer={trainer.state.best_metric:.6f}", flush=True)
        if args.hmoe_smoke_check:
            print(
                f"[HMOE_SMOKE] GPU={torch.cuda.get_device_name()} "
                f"peak_allocated_gib={torch.cuda.max_memory_allocated() / 2**30:.2f} "
                f"peak_reserved_gib={torch.cuda.max_memory_reserved() / 2**30:.2f}",
                flush=True,
            )
            required_modes = {(True, True), (True, False), (False, True)}
            missing_modes = required_modes - avsr_model.avsr.smoke_modes_seen
            if missing_modes:
                raise AssertionError(f"Smoke check did not exercise modalities: {sorted(missing_modes)}")
            if _module_digest(avsr_model.avsr.encoder) != encoder_digest:
                raise AssertionError("Frozen AV-HuBERT encoder weights changed during smoke training")
            step = trainer.state.global_step
            saved_checkpoint = os.path.join(output_dir, f"checkpoint-{step}")
            required_files = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
            if not all(os.path.isfile(os.path.join(saved_checkpoint, name)) for name in required_files):
                raise AssertionError(f"Incomplete smoke checkpoint: {saved_checkpoint}")
            has_weights = (
                os.path.isfile(os.path.join(saved_checkpoint, "model.safetensors"))
                or os.path.isfile(os.path.join(saved_checkpoint, "pytorch_model.bin"))
                or bool(glob.glob(os.path.join(saved_checkpoint, "model-*.safetensors")))
            )
            if not has_weights:
                raise AssertionError(f"Smoke checkpoint has no model weights: {saved_checkpoint}")
            print(f"[HMOE_SMOKE] encoder unchanged; complete checkpoint at {saved_checkpoint}", flush=True)
        trainer.save_model(os.path.join(output_dir, "final"))
