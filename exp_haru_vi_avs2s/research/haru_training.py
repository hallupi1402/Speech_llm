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
