from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image, make_grid


def tokens_to_images(tokens, config):
    """Convert pixel-first byte tokens to normalized RGB images."""

    if config.order != "pixel":
        raise ValueError("Image rendering currently requires pixel order.")

    images = tokens.reshape(
        -1,
        config.height,
        config.width,
        config.channels,
    )

    return images.permute(0, 3, 1, 2).float() / 255.0


@torch.inference_mode()
def generate_completion(
    model,
    prefix,
    total_length,
    temperature=1.0,
    top_k=None,
):
    """Autoregressively generate the remaining image tokens."""

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    tokens = prefix

    while tokens.shape[1] < total_length:
        logits = model(tokens)[:, -1, :]

        logits = logits / temperature

        if top_k is not None:
            k = min(top_k, logits.shape[-1])
            threshold = torch.topk(logits, k).values[:, -1:]

            logits = logits.masked_fill(
                logits < threshold,
                float("-inf"),
            )

        probabilities = F.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1,
        )

        tokens = torch.cat([tokens, next_token], dim=1)

    return tokens


@torch.inference_mode()
def evaluate(
    model,
    dataloader,
    device,
    max_batches,
):
    """Evaluate next-token prediction on held-out data."""

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for batch_idx, (tokens, _) in enumerate(dataloader):
        if batch_idx >= max_batches:
            break

        tokens = tokens.to(device)

        x = tokens[:, :-1]
        y = tokens[:, 1:]

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )

        total_loss += loss.item()
        total_correct += (logits.argmax(dim=-1) == y).sum().item()
        total_tokens += y.numel()

    if total_tokens == 0:
        raise ValueError("No evaluation batches were processed.")

    model.train()

    return (
        total_loss / total_tokens,
        total_correct / total_tokens,
    )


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
):
    """Save ground truth, masked inputs and generated completions."""

    model.eval()

    tokens = tokens[:num_images].to(device)

    seq_len = config.height * config.width * config.channels

    prefix_len = (
        (config.height // 2)
        * config.width
        * config.channels
    )

    # Only the top half is passed to the model.
    prefix = tokens[:, :prefix_len]

    generated = generate_completion(
        model=model,
        prefix=prefix,
        total_length=seq_len,
        temperature=temperature,
        top_k=top_k,
    )

    # Black out the bottom half for visualization.
    masked = tokens.clone()
    masked[:, prefix_len:] = 0

    originals = tokens_to_images(tokens, config)
    masked_images = tokens_to_images(masked, config)
    completions = tokens_to_images(generated, config)

    # Each row contains:
    # ground truth | masked input | generated completion
    comparison = torch.stack(
        [originals, masked_images, completions],
        dim=1,
    )

    comparison = comparison.flatten(0, 1)

    grid = make_grid(
        comparison.cpu(),
        nrow=3,
        padding=2,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / f"step_{step:07d}.png"

    save_image(grid, path)

    model.train()

    return path