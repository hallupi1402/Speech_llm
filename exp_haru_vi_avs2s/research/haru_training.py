"""Differentiable Haru forward for dense teacher-forced clips."""

import torch


def teacher_forced_hidden(
    model, prompt_embeddings, text_ids, model_raw, user_raw, model_mask, user_mask,
):
    """Predict model frames 0..T-1; the final user frame has no in-clip target."""
    batch, frames = text_ids.shape
    if (
        frames < 1 or prompt_embeddings.ndim != 3 or prompt_embeddings.shape[0] != batch
        or prompt_embeddings.shape[1] < 1
        or model_raw.shape != (batch, frames, model.config.latent_dim)
        or user_raw.shape != model_raw.shape
        or model_mask.shape != text_ids.shape or user_mask.shape != text_ids.shape
    ):
        raise ValueError("Expected a nonempty prompt and aligned dense text, latents and masks")
    history = model.embed(
        text_ids[:, :-1], model_raw[:, :-1], user_raw[:, :-1],
        model_mask[:, :-1], user_mask[:, :-1],
    )
    inputs = torch.cat((prompt_embeddings, history), dim=1)
    hidden = model.lm(inputs_embeds=inputs, use_cache=False).last_hidden_state
    return hidden[:, -frames:]


@torch.no_grad()
def teacher_forcing_parity(
    model, prompt_embeddings, text_ids, model_raw, user_raw, model_mask, user_mask, supervised,
):
    """Compare the dense forward with official cached steps on identical inputs."""
    full = teacher_forced_hidden(
        model, prompt_embeddings, text_ids, model_raw, user_raw, model_mask, user_mask,
    ).float()
    cache = model.new_cache()
    positions = [model(prompt_embeddings, cache)[:, -1:]]
    step_embeddings = []
    for frame in range(text_ids.shape[1] - 1):
        sl = slice(frame, frame + 1)
        position = model.embed(
            text_ids[:, sl], model_raw[:, sl], user_raw[:, sl],
            model_mask[:, sl], user_mask[:, sl],
        )
        step_embeddings.append(position)
        positions.append(model(position, cache))
    cached = torch.cat(positions, dim=1).float()
    full_logits = model.logits(full[:, supervised].to(model.dtype))
    cached_logits = model.logits(cached[:, supervised].to(model.dtype))
    if not all(torch.isfinite(value).all() for value in (full, cached, full_logits, cached_logits)):
        return {"passed": False, "reason": "non-finite hidden states or logits"}

    def relative_error(actual, reference):
        return float((actual - reference).norm() / reference.norm().clamp_min(1e-12))

    hidden_error = relative_error(full, cached)
    logits_error = relative_error(full_logits, cached_logits)
    cosine = float(torch.nn.functional.cosine_similarity(full, cached, dim=-1).min())
    metrics = {
        "hidden_relative_rms": hidden_error,
        "supervised_logits_relative_rms": logits_error,
        "hidden_frame_min_cosine": cosine,
        "supervised_top1_agreement": float(
            (full_logits.argmax(-1) == cached_logits.argmax(-1)).float().mean()
        ),
        "max_relative_rms": 0.08,
        "min_hidden_cosine": 0.99,
        "passed": hidden_error <= 0.08 and logits_error <= 0.08 and cosine >= 0.99,
    }
    if metrics["passed"] or not step_embeddings:
        return metrics

    history = model.embed(
        text_ids[:, :-1], model_raw[:, :-1], user_raw[:, :-1],
        model_mask[:, :-1], user_mask[:, :-1],
    )
    cache = model.new_cache()
    prefix = model(prompt_embeddings, cache)[:, -1:]
    chunked = torch.cat((prefix, model(history, cache)), dim=1).float()
    cache = model.new_cache()
    prefix = model(prompt_embeddings, cache)[:, -1:]
    fixed = torch.cat([prefix, *(model(frame, cache) for frame in history.split(1, dim=1))], dim=1).float()
    whole_cached = model(torch.cat((prompt_embeddings, history), dim=1), model.new_cache())
    errors_by_frame = (full - cached).norm(dim=-1) / cached.norm(dim=-1).clamp_min(1e-12)
    metrics["diagnostic"] = {
        "batched_vs_frame_embeddings_relative_rms": relative_error(
            history.float(), torch.cat(step_embeddings, dim=1).float(),
        ),
        "cached_hidden_effect_of_batched_embeddings_relative_rms": relative_error(fixed, cached),
        "dense_vs_whole_cached_relative_rms": relative_error(full, whole_cached[:, -text_ids.shape[1]:].float()),
        "dense_vs_cached_chunk_relative_rms": relative_error(full, chunked),
        "cached_chunk_vs_cached_frames_relative_rms": relative_error(chunked, fixed),
        "first_frame_relative_rms": float(errors_by_frame[:, 0].max()),
        "worst_frame": int(errors_by_frame.max(dim=0).values.argmax()),
        "worst_frame_relative_rms": float(errors_by_frame.max()),
    }
    return metrics
