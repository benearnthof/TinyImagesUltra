"""
Autoregressive image sampling for TorchTitan models.
"""

import torch

from src.utils.evaluation import sample_token

from .model import TinyImagesModel


@torch.no_grad()
def generate_completion(
    model: TinyImagesModel,
    prefix: torch.Tensor,
    total_length: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:

    if prefix.ndim != 2 or prefix.shape[1] == 0:
        raise ValueError("Expected prefix of shape [B, T]")

    if total_length < prefix.shape[1]:
        raise ValueError("total_length is shorter than prefix")

    if total_length > model.config.max_context_length + 1:
        raise ValueError("Requested length exceeds model context")

    batch_size, prefix_len = prefix.shape

    tokens = prefix.new_empty((batch_size, total_length))
    tokens[:, :prefix_len] = prefix

    positions = torch.arange(
        total_length,
        device=prefix.device,
        dtype=torch.int32,
    )

    for pos in range(prefix_len, total_length):

        # TorchTitan operates on flattened token sequences.
        context = tokens[:, :pos].reshape(-1)

        # Reset positions for each individual image.
        context_positions = (
            positions[:pos]
            .unsqueeze(0)
            .expand(batch_size, -1)
            .reshape(-1)
        )

        attention_metadata = model._get_attention_metadata(
            positions=context_positions,
        )

        logits = model(
            context,
            positions=context_positions,
            attention_metadata=attention_metadata,
        )

        # Restore the batch dimension.
        logits = logits.reshape(batch_size, pos, -1)

        next_token = sample_token(
            logits[:, -1, :],
            temperature=temperature,
            top_k=top_k,
        )

        tokens[:, pos:pos + 1] = next_token

    return tokens