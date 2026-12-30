import torch

from titan.dataset import (
    ImageDatasetConfig,
    AutoregressiveImageDataset,
    build_dataloader,
)


def test_cifar10_sample():

    config = ImageDatasetConfig(
        dataset="cifar10",
        split="train",
        download=True,
    )

    dataset = AutoregressiveImageDataset(config)
    sample = dataset[0]

    assert len(dataset) == 50_000

    assert sample["input"].shape == (3071,)
    assert sample["target"].shape == (3071,)

    assert sample["input"].dtype == torch.long
    assert sample["target"].dtype == torch.long

    assert 0 <= sample["label"] < 10

    # Verify the autoregressive shift.
    torch.testing.assert_close(
        sample["input"][1:],
        sample["target"][:-1],
    )

    assert sample["input"].min() >= 0
    assert sample["input"].max() <= 255


def test_cifar10_batch():

    config = ImageDatasetConfig(
        dataset="cifar10",
        split="train",
        download=True,
    )

    loader = build_dataloader(
        config,
        batch_size=4,
        num_workers=0,
    )

    batch = next(iter(loader))

    assert batch["input"].shape == (4 * 3071,)
    assert batch["target"].shape == (4 * 3071,)
    assert batch["positions"].shape == (4 * 3071,)
    assert batch["label"].shape == (4,)

    # Every image must start at position zero.
    assert torch.all(
        batch["positions"].view(4, 3071)[:, 0] == 0
    )