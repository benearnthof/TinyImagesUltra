"""
TorchTitan uses "Grain" for its data loading infrastructure. 
This separates soruces, sample processing, batching, and loading into independently configurable components.
Loader state and data-parallel sharding are also already supported.
We construct autoregressive samples with simple token shifting.
Meaning given a byte-serialized image
x = (x_0, x_1, ..., x_L)
we get input 
x_0:L-1
and target
x_1:L
respectively

The components we need to provide to correctly integrate with grain are:
ImageSource
ImageProcessor
SingleDatasetConfig
GrainDataLoader

"""
# our own custom dataset for byte-serialized images
from src.utils.bytedataset import ByteImageDataset

from dataclasses import dataclass
from typing import Any

import numpy as np

from torchtitan.config import Configurable
from torchtitan.components.data import (
    DatasetBuildContext,
    GrainDataLoader,
    RandomAccessDataSource,
    SampleProcessor,
    SingleDatasetConfig,
    TextSequence,
    TextCollator,
)

import grain.python as grain

class ImageSource(Configurable, RandomAccessDataSource):

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        root: str = "./data"
        dataset: str = "cifar10"
        split: str = "train"
        order: str = "pixel"
        download: bool = True
        limit: int | None = None

    def __init__(self, config: Config):
        self.dataset = ByteImageDataset(
            root=config.root,
            dataset=config.dataset,
            split=config.split,
            order=config.order,
            download=config.download,
        )

        if config.limit is not None and config.limit < 1:
            raise ValueError("limit must be positive")

        self.size = (
            len(self.dataset)
            if config.limit is None
            else min(config.limit, len(self.dataset))
        )

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        tokens, label = self.dataset[index]

        return {
            "tokens": np.asarray(tokens, dtype=np.int64),
            "label": int(label),
        }


class ImageProcessor(SampleProcessor):

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        context: DatasetBuildContext,
    ):
        del config, context

    def __call__(
        self,
        sample: dict[str, Any],
        rng: np.random.Generator,
    ) -> TextSequence:

        del rng

        tokens = sample["tokens"]

        if len(tokens) < 2:
            raise ValueError("Image must contain at least two tokens")
        # we return a TextSequence such that we're able to re-use microbatching etc
        return TextSequence(
            input_ids=tokens[:-1],
            labels=tokens[1:],
        )

# need to extend TextCollator such that we don't end up training on
# large amounts of padding
class ImageCollator(TextCollator):

    @dataclass(kw_only=True, slots=True)
    class Config(TextCollator.Config):
        sequence_length: int

    def __init__(
        self,
        config: Config,
        *,
        context: DatasetBuildContext,
    ):
        super().__init__(config, context=context)

        self.sequence_length = config.sequence_length
        self.num_tokens_per_microbatch = (
            context.num_tokens_per_microbatch
        )

        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")

        if self.sequence_length > self.num_tokens_per_microbatch:
            raise ValueError("Image exceeds microbatch token budget")

    def num_rows_per_microbatch(self) -> int:
        return (
            self.num_tokens_per_microbatch
            // self.sequence_length
        )


@dataclass(frozen=True, kw_only=True, slots=True)
class ImageSpec:
    height: int
    width: int
    channels: int = 3
    order: str = "pixel"

    @property
    def num_tokens(self) -> int:
        return self.height * self.width * self.channels

    @property
    def sequence_length(self) -> int:
        return self.num_tokens - 1

CIFAR10 = ImageSpec(
    height=32,
    width=32,
)

IMAGENET64 = ImageSpec(
    height=64,
    width=64,
)

# return grain config object instead of preinstantiated dataloader
def build_dataloader(
    *,
    spec: ImageSpec = CIFAR10,
    root: str = "./data",
    dataset: str = "cifar10",
    split: str = "train",
    download: bool = True,
    seed: int = 42,
    shuffle: bool = True,
    repeat: bool = True,
    limit: int | None = None,
) -> GrainDataLoader.Config:

    image_dataset = SingleDatasetConfig(
        source=ImageSource.Config(
            root=root,
            dataset=dataset,
            split=split,
            order=spec.order,
            download=download,
            limit=limit,
        ),
        processor=ImageProcessor.Config(),
    )

    return GrainDataLoader.Config(
        dataset=image_dataset,
        collator=ImageCollator.Config(
            sequence_length=spec.sequence_length,
        ),
        seed=seed,
        shuffle=shuffle,
        repeat=repeat,
        read_options=grain.ReadOptions(
            num_threads=4,
            prefetch_buffer_size=32,
        ),
        num_prefetch_microbatches=2,
    )

cifar10_train = build_dataloader(
    spec=CIFAR10,
    dataset="cifar10",
    split="train",
    download=True,
)

imagenet64_train = build_dataloader(
    spec=IMAGENET64,
    root="./data/imagenet64",
    dataset="imagenet64",
    split="train",
    download=False,
)

# TODO: investigate correctness w.r.t trainer token budget and padding etc
