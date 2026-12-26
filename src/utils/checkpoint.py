from pathlib import Path
from dataclasses import asdict
import random

import torch

from model import ImageTransformer, TransformerConfig


def save_checkpoint(
    path,
    model,
    optimizer,
    config,
    epoch,
    batch_idx,
    global_step,
    args,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(config),

        "epoch": epoch,
        "batch_idx": batch_idx,
        "global_step": global_step,

        "args": vars(args),

        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }

    # Save to a temporary file before replacing the old checkpoint.
    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)

    print(f"Checkpoint saved: {path}")


def load_checkpoint(path, device):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    config = TransformerConfig(**checkpoint["config"])

    model = ImageTransformer(config).to(device)
    model.load_state_dict(checkpoint["model"])

    print(
        f"Checkpoint loaded: {path} | "
        f"Epoch: {checkpoint['epoch']} | "
        f"Step: {checkpoint['global_step']}"
    )

    return model, config, checkpoint


def restore_rng_state(checkpoint):
    torch.set_rng_state(checkpoint["torch_rng_state"])
    random.setstate(checkpoint["python_rng_state"])

    cuda_state = checkpoint.get("cuda_rng_state")

    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)