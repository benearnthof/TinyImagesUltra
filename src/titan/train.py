"""
TorchTitan training entry point for TinyImagesUltra.

    torchrun --standalone --nproc_per_node=1 \
        -m src.titan.train --recipe debug

TorchTitan Trainer handles training steps, optimizers, gradient accumulation,
checkpointing, and distributed execution.

TODO: Doublecheck with slurm
"""

import argparse
import logging
from pathlib import Path

import torch

from torch.distributed.elastic.multiprocessing.errors import record

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.observability import structured_logger as sl
from torchtitan.observability.logging import init_logger
from torchtitan.trainer import Trainer

from . import recipes


logger = logging.getLogger(__name__)


RECIPES = {
    "overfit": recipes.overfit,
    "debug": recipes.debug,
    "cifar10_small": recipes.cifar10_small,
    "cifar10_medium": recipes.cifar10_medium,
    "cifar10_large": recipes.cifar10_large,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TinyImagesUltra using TorchTitan."
    )

    parser.add_argument(
        "--recipe",
        type=str,
        choices=RECIPES.keys(),
        default="debug",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Override the number of training steps.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs/titan",
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=5000,
        help="Save a full checkpoint every N training steps.",
    )

    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=3,
        help="Number of recent checkpoints to retain. 0 keeps all.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint in the output directory.",
    )

    parser.add_argument(
        "--resume-step",
        type=int,
        default=None,
        help="Resume from a specific checkpoint step.",
    )

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Trainer.Config:
    config = RECIPES[args.recipe]()

    if args.steps is not None:
        if args.steps < 1:
            raise ValueError("steps must be positive")

        config.training.steps = args.steps

    config.dump_folder = args.output_dir

    # checkpoint config
    if args.checkpoint_interval < 1:
        raise ValueError("checkpoint interval must be positive")

    if args.keep_checkpoints < 0 or args.keep_checkpoints == 1:
        raise ValueError(
            "keep-checkpoints must be 0 or at least 2"
        )

    if args.resume_step is not None:
        if not args.resume:
            raise ValueError("--resume-step requires --resume")

        if args.resume_step < 1:
            raise ValueError("resume step must be positive")

    checkpoint_dir = Path(config.dump_folder) / "checkpoint"

    # validate checkpoint dir
    if args.resume:
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"No checkpoint directory found: {checkpoint_dir}"
            )

        if args.resume_step is not None:
            checkpoint_path = (
                checkpoint_dir / f"step-{args.resume_step}"
            )

            if not checkpoint_path.is_dir():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                )

        elif not any(checkpoint_dir.glob("step-*")):
            raise FileNotFoundError(
                f"No checkpoints found in: {checkpoint_dir}"
            )

    elif checkpoint_dir.exists():
        raise FileExistsError(
            f"Checkpoint directory already exists: {checkpoint_dir}. "
            "Use --resume or choose a different output directory."
        )

    # default checkpoint manager
    config.checkpointer = CheckpointManager.Config(
        # enable=True,
        folder="checkpoint",
        interval=args.checkpoint_interval,
        keep_latest_k=args.keep_checkpoints,
        last_save_model_only=False,
        async_mode="disabled",
        load_step=(
            args.resume_step
            if args.resume_step is not None
            else -1
        ),
    )

    # Revalidate after applying CLI overrides.
    config.__post_init__()

    return config


@record
def main() -> None:
    init_logger()

    args = parse_args()
    config = build_config(args)

    logger.info("Starting TinyImagesUltra")
    logger.info("Recipe: %s", args.recipe)
    logger.info("Training steps: %d", config.training.steps)
    logger.info("Output directory: %s", config.dump_folder)
    logger.info("Checkpoint interval: %d", args.checkpoint_interval)
    logger.info("Checkpoint retention: %d", args.keep_checkpoints)

    if args.resume:
        logger.info(
            "Resuming from checkpoint: %s",
            args.resume_step
            if args.resume_step is not None
            else "latest",
        )
    else:
        logger.info("Starting a new training run")

    sl.init_structured_logger(
        source="training",
        output_dir=config.dump_folder,
        enable=config.debug.enable_structured_logging,
    )

    trainer: Trainer | None = None

    try:
        # Builds the training engine, model, optimizer,
        # dataloader and distributed infrastructure.
        trainer = config.build()

        # Delegate the entire training loop to TorchTitan.
        trainer.train()

    finally:
        try:
            if trainer is not None:
                trainer.close()

        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()