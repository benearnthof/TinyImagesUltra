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
"""

from dataclasses import dataclass
from typing import TypedDict

import torch
from torch.utils.data import Dataset

from src.utils.bytedataset import ByteImageDataset


class ImageSample(TypedDict):
    input: torch.Tensor
    target: torch.Tensor
    label: int


@dataclass
class ImageDatasetConfig:
    root: str = "./data"
    dataset: str = "cifar10"
    split: str = "train"
    order: str = "pixel"
    download: bool = True


class AutoregressiveImageDataset(Dataset):
    def __init__(self, config: ImageDatasetConfig):
        self.config = config

        self.dataset = ByteImageDataset(
            root=config.root,
            dataset=config.dataset,
            split=config.split,
            order=config.order,
            download=config.download,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> ImageSample:
        tokens, label = self.dataset[index]

        tokens = torch.as_tensor(tokens, dtype=torch.long)
        # dictionary makes it easy to extend sample format later
        return {
            "input": tokens[:-1],
            "target": tokens[1:],
            "label": int(label),
        }

# model currently expects flattened token sequences
class ImageCollator:
    def __call__(
        self,
        samples: list[ImageSample],
    ) -> dict[str, torch.Tensor]:

        inputs = torch.stack([s["input"] for s in samples])
        targets = torch.stack([s["target"] for s in samples])

        labels = torch.tensor(
            [s["label"] for s in samples],
            dtype=torch.long,
        )

        batch_size, seq_len = inputs.shape

        positions = torch.arange(seq_len).repeat(batch_size)

        return {
            "input": inputs.flatten(),
            "target": targets.flatten(),
            "positions": positions,
            "label": labels,
        }

from torch.utils.data import DataLoader

def build_dataloader(
    config: ImageDatasetConfig,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = True,
    seed: int = 42,
) -> DataLoader:

    dataset = AutoregressiveImageDataset(config)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=ImageCollator(),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        generator=generator,
        persistent_workers=num_workers > 0,
    )