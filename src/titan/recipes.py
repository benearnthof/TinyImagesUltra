"""
Training recipes for TinyImagesUltra.

A recipe combines:
    - Model flavor
    - Dataset and dataloader
    - Optimizer and learning rate scheduler
    - Training duration and batch size
    - Mixed precision
    - Parallelism
    - Activation rematerialization

Initial distributed experiments are restricted to data parallelism:
    - Replicated data parallelism
    - Fully sharded data parallelism
    - Hybrid sharded data parallelism
"""

from collections.abc import Sequence
from dataclasses import dataclass

from torchtitan.components.optim import (
    AdamW,
    Optim,
    OptimizersContainer,
    LRSchedulersContainer,
)
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.checkpointer import CheckpointManager

from torchtitan.config import PrecisionConfig
from torchtitan.config.configs import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.trainer import Trainer

from .dataset import CIFAR10, ImageSpec, build_dataloader
from .flavors import MODEL_FLAVORS
from .validation import ImageValidator


# Byte tokenizer

class ByteTokenizer(BaseTokenizer):
    """
    Identity tokenizer for byte-serialized images.

    Each pixel-channel value is already an integer token in [0, 255].
    No external vocabulary or tokenizer assets are required.

    Text encoding and decoding are provided for interface compatibility
    with TorchTitan. The image dataloader bypasses these methods.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        tokenizer_path: str,
    ):
        super().__init__()

        del config, tokenizer_path

        self.bos_id = None
        self.eos_id = None

    def encode(self, text: str, **kwargs) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: Sequence[int], **kwargs) -> str:
        return bytes(tokens).decode("utf-8", errors="replace")

    def get_vocab_size(self) -> int:
        return 256


# Parallelism

def build_parallelism_config(
    *,
    dp_replicate: int = 1,
    dp_shard: int = 1,
) -> ParallelismConfig:
    """
    Construct a data-parallel-only configuration.

    The total data-parallel degree is:

        dp_replicate * dp_shard

    All other parallelism dimensions remain disabled.
    """

    if dp_replicate < 1:
        raise ValueError("dp_replicate must be positive")

    if dp_shard < 1:
        raise ValueError("dp_shard must be positive")

    return ParallelismConfig(
        data_parallel_replicate_degree=dp_replicate,
        data_parallel_shard_degree=dp_shard,
        tensor_parallel_degree=1,
        pipeline_parallel_degree=1,
        context_parallel_degree=1,
        expert_parallel_degree=1,
        enable_sequence_parallel=False,
    )


# Shared recipe builder

def _build_recipe(
    *,
    flavor: str,
    spec: ImageSpec,
    batch_size: int,
    steps: int,
    lr: float,
    warmup_steps: int,
    dataset: str = "cifar10",
    root: str = "./data",
    attn_backend: str = "flex",
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    max_norm: float = 1.0,
    seed: int = 42,
    limit: int | None = None,
    validation_freq: int = 1000,
    validation_steps: int = 20,
    dp_replicate: int = 1,
    dp_shard: int = 1,
) -> Trainer.Config:

    if flavor not in MODEL_FLAVORS:
        raise ValueError(f"Unknown model flavor: {flavor}")

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if steps < 1:
        raise ValueError("steps must be positive")

    if validation_freq < 1:
        raise ValueError("validation_freq must be positive")

    if validation_steps != -1 and validation_steps < 1:
        raise ValueError(
            "validation_steps must be -1 or positive"
        )

    # Data parallelism
    parallelism = build_parallelism_config(
        dp_replicate=dp_replicate,
        dp_shard=dp_shard,
    )

    # Model
    model = MODEL_FLAVORS[flavor](
        attn_backend,
        parallelism=parallelism,
    )

    # Training dataset
    #
    # Dataset preparation is handled by setup.sh.
    # Distributed workers must never download the dataset.
    dataloader = build_dataloader(
        spec=spec,
        root=root,
        dataset=dataset,
        split="train",
        download=False,
        seed=seed,
        shuffle=True,
        repeat=True,
        limit=limit,
    )

    # Validation dataset
    validation_dataloader = build_dataloader(
        spec=spec,
        root=root,
        dataset=dataset,
        split="test",
        download=False,
        seed=seed,
        shuffle=False,
        repeat=validation_steps != -1,
    )

    # Checkpoint manager
    checkpointer = CheckpointManager.Config(
        folder="checkpoint",
        interval=5000,
        keep_latest_k=3,
        last_save_model_only=False,
        async_mode="disabled",
    )

    # The batch size is defined per data-parallel rank.
    #
    # Global batch size:
    #
    #     batch_size * dp_replicate * dp_shard
    #
    # This assumes no additional gradient accumulation.
    num_tokens_per_microbatch = (
        batch_size * spec.sequence_length
    )

    return Trainer.Config(
        model=model,

        tokenizer=ByteTokenizer.Config(),

        loss=CrossEntropyLoss.Config(
            global_vocab_size=256,
        ),

        dataloader=dataloader,

        validator=ImageValidator.Config(
            freq=validation_freq,
            steps=validation_steps,
            dataloader=validation_dataloader,
        ),

        parallelism=parallelism,

        checkpointer=checkpointer,

        training=TrainingConfig(
            steps=steps,
            num_tokens_per_microbatch_per_dp_rank=(
                num_tokens_per_microbatch
            ),
            disable_accelerator_graphs=True,
        ),

        precision=PrecisionConfig(
            dtype="float32",
            param_dtype="bfloat16",
            reduce_dtype="float32",
        ),

        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=".*",
                        lr=lr,
                        betas=betas,
                        eps=1e-8,
                        weight_decay=weight_decay,
                        fused=True,
                    ),
                ],
            ),

            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=warmup_steps,
                decay_type="cosine",
                min_lr_factor=0.1,
            ),

            max_norm=max_norm,
        ),

        activation_remat=None,
    )


# Debug

def debug(
    *,
    dp_replicate: int = 1,
    dp_shard: int = 1,
) -> Trainer.Config:
    """
    Small model for integration testing and debugging.
    """

    return _build_recipe(
        flavor="debug",
        spec=CIFAR10,
        batch_size=2,
        steps=100,
        lr=3e-4,
        warmup_steps=10,
        dp_replicate=dp_replicate,
        dp_shard=dp_shard,
    )


def overfit(
    *,
    dp_replicate: int = 1,
    dp_shard: int = 1,
) -> Trainer.Config:
    """
    Overfit four fixed CIFAR-10 images.

    Intended for verifying the correctness of the model,
    data pipeline and optimization process.
    """

    return _build_recipe(
        flavor="cifar10_small",
        spec=CIFAR10,
        batch_size=4,
        steps=5000,
        lr=3e-4,
        warmup_steps=20,
        weight_decay=0.0,
        limit=4,
        dp_replicate=dp_replicate,
        dp_shard=dp_shard,
    )


# CIFAR-10

def cifar10_small(
    *,
    dp_replicate: int = 1,
    dp_shard: int = 1,
) -> Trainer.Config:
    """
    Initial CIFAR-10 training baseline.
    """

    return _build_recipe(
        flavor="cifar10_small",
        spec=CIFAR10,
        batch_size=16,
        steps=10_000,
        lr=3e-4,
        warmup_steps=500,
        dp_replicate=dp_replicate,
        dp_shard=dp_shard,
    )


def cifar10_medium(
    *,
    dp_replicate: int = 1,
    dp_shard: int = 1,
) -> Trainer.Config:
    """
    Larger CIFAR-10 model under the same optimization regime.
    """

    return _build_recipe(
        flavor="cifar10_medium",
        spec=CIFAR10,
        batch_size=16,
        steps=10_000,
        lr=3e-4,
        warmup_steps=500,
        dp_replicate=dp_replicate,
        dp_shard=dp_shard,
    )


def cifar10_large(
    *,
    dp_replicate: int = 1,
    dp_shard: int = 1,
) -> Trainer.Config:
    """
    Larger CIFAR-10 model under the same optimization regime.
    """

    return _build_recipe(
        flavor="cifar10_large",
        spec=CIFAR10,
        batch_size=16,
        steps=10_000,
        lr=3e-4,
        warmup_steps=500,
        dp_replicate=dp_replicate,
        dp_shard=dp_shard,
    )