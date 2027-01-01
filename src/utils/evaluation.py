from pathlib import Path
from itertools import islice

import torch
import torch.nn.functional as F

from torchvision.utils import save_image, make_grid


def tokens_to_images(tokens, config):
    """Convert serialized byte tokens into RGB images."""

    if config.order == "pixel":
        images = tokens.reshape(
            -1,
            config.height,
            config.width,
            config.channels,
        )

        images = images.permute(0, 3, 1, 2)

    elif config.order == "channel":
        images = tokens.reshape(
            -1,
            config.channels,
            config.height,
            config.width,
        )

    else:
        raise ValueError(f"Unknown order: {config.order}")

    return images.float() / 255.0


def sample_token(logits, temperature=1.0, top_k=None):
    """Sample one token per batch element."""

    if temperature < 0:
        raise ValueError("Temperature must be nonnegative")

    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits.float() / temperature

    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be positive")

        k = min(top_k, logits.shape[-1])
        threshold = torch.topk(logits, k).values[:, -1:]

        logits = logits.masked_fill(
            logits < threshold,
            float("-inf"),
        )

    probabilities = F.softmax(logits, dim=-1)

    return torch.multinomial(probabilities, num_samples=1)


@torch.inference_mode()
def generate_completion(
    model,
    prefix,
    total_length,
    temperature=1.0,
    top_k=None,
    use_cache=True,
):
    """Autoregressively complete an image."""

    if prefix.ndim != 2 or prefix.shape[1] == 0:
        raise ValueError("Expected nonempty prefix of shape [B, T]")

    if total_length < prefix.shape[1]:
        raise ValueError("total_length is shorter than prefix")

    if total_length > model.config.max_seq_len:
        raise ValueError("Requested length exceeds image context")

    was_training = model.training
    model.eval()

    try:
        B, prefix_len = prefix.shape

        # Preallocate output rather than repeatedly concatenating.
        tokens = prefix.new_empty((B, total_length))
        tokens[:, :prefix_len] = prefix

        cache = None

        for pos in range(prefix_len, total_length):
            if use_cache:
                if cache is None:
                    # Prefill.
                    context = tokens[:, :pos]
                else:
                    # Decode one token.
                    context = tokens[:, pos - 1:pos]

                logits, cache = model(
                    context,
                    last_token_only=True,
                    kv_cache=cache,
                    use_cache=True,
                )

            else:
                # Uncached reference implementation.
                context = tokens[:, :pos]

                # Crop to the maximum supported context.
                context = context[:, -model.config.max_seq_len:]

                logits = model(
                    context,
                    last_token_only=True,
                )

            next_token = sample_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
            )

            tokens[:, pos:pos + 1] = next_token

        return tokens

    finally:
        model.train(was_training)


@torch.inference_mode()
def evaluate(model, dataloader, device, max_batches=10):
    """Evaluate teacher-forced next-token prediction."""

    if max_batches < 1:
        raise ValueError("max_batches must be positive")

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    try:
        for tokens, _ in islice(dataloader, max_batches):
            tokens = tokens.to(device, non_blocking=True)

            x = tokens[:, :-1]
            y = tokens[:, 1:]

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )

            total_loss += loss.item()

            total_correct += (
                logits.argmax(dim=-1) == y
            ).sum().item()

            total_tokens += y.numel()

        if total_tokens == 0:
            raise ValueError("No evaluation batches processed")

        return (
            total_loss / total_tokens,
            total_correct / total_tokens,
        )

    finally:
        model.train(was_training)

# TorchTitan extension of render_completions
@torch.inference_mode()
def save_completion_grid(
    tokens,
    generated,
    config,
    step,
    output_dir="outputs/eval",
):
    """Save ground truth, conditioning and generated images."""

    if tokens.shape != generated.shape:
        raise ValueError(
            "Original and generated tokens must have the same shape"
        )

    if config.order != "pixel":
        raise ValueError(
            "Top-half completion requires pixel order."
        )

    prefix_len = (
        (config.height // 2)
        * config.width
        * config.channels
    )

    if prefix_len < 1:
        raise ValueError("Image must have at least two rows")

    originals = tokens_to_images(tokens, config)

    masked = tokens.clone()
    masked[:, prefix_len:] = 0

    masked_images = tokens_to_images(masked, config)
    completions = tokens_to_images(generated, config)

    # Each row:
    # ground truth | conditioning | completion
    comparison = torch.stack(
        [originals, masked_images, completions],
        dim=1,
    ).flatten(0, 1)

    grid = make_grid(
        comparison.cpu(),
        nrow=3,
        padding=2,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / f"step_{step:07d}.png"

    save_image(grid, path)

    return path


@torch.inference_mode()
def render_completions(
    model,
    tokens,
    config,
    device,
    step,
    output_dir="outputs/eval",
    num_images=4,
    temperature=1.0,
    top_k=None,
    use_cache=True,
):
    """Generate and save image completions."""

    if num_images < 1:
        raise ValueError("num_images must be positive")

    if config.order != "pixel":
        raise ValueError(
            "Top-half completion requires pixel order."
        )

    tokens = tokens[:num_images].to(device)

    prefix_len = (
        (config.height // 2)
        * config.width
        * config.channels
    )

    if prefix_len < 1:
        raise ValueError("Image must have at least two rows")

    prefix = tokens[:, :prefix_len]

    generated = generate_completion(
        model=model,
        prefix=prefix,
        total_length=config.max_seq_len,
        temperature=temperature,
        top_k=top_k,
        use_cache=use_cache,
    )

    return save_completion_grid(
        tokens=tokens,
        generated=generated,
        config=config,
        step=step,
        output_dir=output_dir,
    )