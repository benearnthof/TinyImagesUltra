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

import torch

from torch.distributed.elastic.multiprocessing.errors import record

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

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Trainer.Config:
    config = RECIPES[args.recipe]()

    if args.steps is not None:
        if args.steps < 1:
            raise ValueError("steps must be positive")

        config.training.steps = args.steps

    config.dump_folder = args.output_dir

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