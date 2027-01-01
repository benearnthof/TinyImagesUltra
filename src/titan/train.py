"""
TorchTitan training entry point for TinyImagesUltra.

Single GPU:

    torchrun --standalone --nproc_per_node=1 \
        -m src.titan.train --recipe debug

Replicated data parallelism:

    torchrun --standalone --nproc_per_node=8 \
        -m src.titan.train --recipe cifar10_large \
        --dp-replicate 8 --dp-shard 1

Fully sharded data parallelism:

    torchrun --standalone --nproc_per_node=8 \
        -m src.titan.train --recipe cifar10_large \
        --dp-replicate 1 --dp-shard 8

Hybrid sharded data parallelism:

    torchrun --standalone --nproc_per_node=8 \
        -m src.titan.train --recipe cifar10_large \
        --dp-replicate 2 --dp-shard 4

TorchTitan handles the training loop, optimizer, gradient
accumulation, checkpointing and distributed execution.

For now, only single-node data parallelism is supported.
"""

import argparse
import logging
import os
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

    # Data parallelism

    parser.add_argument(
        "--dp-replicate",
        type=int,
        default=1,
        help="Data-parallel replication degree.",
    )

    parser.add_argument(
        "--dp-shard",
        type=int,
        default=1,
        help="Data-parallel sharding degree.",
    )

    # Checkpointing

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


def validate_parallelism(args: argparse.Namespace) -> None:
    """
    Validate the single-node data-parallel configuration.

    torchrun supplies WORLD_SIZE and LOCAL_WORLD_SIZE through
    environment variables before the training process starts.
    """

    if args.dp_replicate < 1:
        raise ValueError("--dp-replicate must be positive")

    if args.dp_shard < 1:
        raise ValueError("--dp-shard must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    local_world_size = int(
        os.environ.get("LOCAL_WORLD_SIZE", str(world_size))
    )

    if world_size != local_world_size:
        raise ValueError(
            "Only single-node training is currently supported. "
            f"WORLD_SIZE={world_size}, "
            f"LOCAL_WORLD_SIZE={local_world_size}"
        )

    dp_degree = args.dp_replicate * args.dp_shard

    if dp_degree != world_size:
        raise ValueError(
            "Data-parallel degrees must match WORLD_SIZE. "
            f"Got {args.dp_replicate} * {args.dp_shard} "
            f"= {dp_degree}, but WORLD_SIZE={world_size}."
        )


def validate_checkpoint_args(
    args: argparse.Namespace,
    checkpoint_dir: Path,
) -> None:
    """
    Validate checkpoint options before initializing TorchTitan.

    This function only reads the filesystem. Checkpoint directory
    creation is delegated to TorchTitan's checkpoint manager.
    """

    if args.checkpoint_interval < 1:
        raise ValueError(
            "checkpoint interval must be positive"
        )

    if args.keep_checkpoints < 0 or args.keep_checkpoints == 1:
        raise ValueError(
            "keep-checkpoints must be 0 or at least 2"
        )

    if args.resume_step is not None:
        if not args.resume:
            raise ValueError(
                "--resume-step requires --resume"
            )

        if args.resume_step < 1:
            raise ValueError(
                "resume step must be positive"
            )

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


def build_config(args: argparse.Namespace) -> Trainer.Config:
    validate_parallelism(args)

    config = RECIPES[args.recipe](
        dp_replicate=args.dp_replicate,
        dp_shard=args.dp_shard,
    )

    if args.steps is not None:
        if args.steps < 1:
            raise ValueError("steps must be positive")

        config.training.steps = args.steps

    config.dump_folder = args.output_dir

    checkpoint_dir = Path(config.dump_folder) / "checkpoint"

    validate_checkpoint_args(
        args=args,
        checkpoint_dir=checkpoint_dir,
    )

    config.checkpointer = CheckpointManager.Config(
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

    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    dp_degree = args.dp_replicate * args.dp_shard

    logger.info("Starting TinyImagesUltra")
    logger.info("Recipe: %s", args.recipe)
    logger.info("Training steps: %d", config.training.steps)
    logger.info("Output directory: %s", config.dump_folder)

    logger.info("World size: %d", world_size)
    logger.info("DP replication degree: %d", args.dp_replicate)
    logger.info("DP sharding degree: %d", args.dp_shard)
    logger.info("Total DP degree: %d", dp_degree)

    logger.info(
        "Tokens per microbatch per DP rank: %d",
        config.training.num_tokens_per_microbatch_per_dp_rank,
    )

    logger.info(
        "Global tokens per microbatch: %d",
        config.training.num_tokens_per_microbatch_per_dp_rank
        * dp_degree,
    )

    logger.info(
        "Checkpoint interval: %d",
        args.checkpoint_interval,
    )

    logger.info(
        "Checkpoint retention: %d",
        args.keep_checkpoints,
    )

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
        # TorchTitan initializes the model, distributed
        # infrastructure, dataloaders and optimizer.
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