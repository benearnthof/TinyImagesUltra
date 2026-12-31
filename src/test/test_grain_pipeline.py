"""
Integration tests for the TinyImagesUltra Grain data pipeline.

Tests the complete path from image files to TorchTitan
training microbatches, including checkpoint restoration.
"""

import numpy as np
import pytest
import torch

from PIL import Image

from src.titan.dataset import (
    ImageSpec,
    ImageSource,
    build_dataloader,
)
from src.titan.recipes import ByteTokenizer
from torchtitan.components.loss import IGNORE_INDEX


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def image_dataset(tmp_path):
    """
    Create eight deterministic 2x2 RGB images.

    Each image contains 12 byte tokens, giving us an
    autoregressive sequence length of 11.
    """
    root = tmp_path / "images"
    root.mkdir()

    for i in range(8):
        pixels = (
            np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
            + i * 16
        )

        Image.fromarray(pixels).save(root / f"{i:02d}.png")

    return root


@pytest.fixture
def image_spec():
    return ImageSpec(
        height=2,
        width=2,
        channels=3,
        order="pixel",
    )


@pytest.fixture
def loader_config(image_dataset, image_spec):
    return build_dataloader(
        spec=image_spec,
        root=str(image_dataset),
        dataset="folder",
        download=False,
        shuffle=False,
        repeat=True,
        seed=42,
    )


def make_loader(config, spec, batch_size=2):
    tokenizer = ByteTokenizer(
        ByteTokenizer.Config(),
        tokenizer_path="",
    )

    return config.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=tokenizer,
        max_context_length=spec.sequence_length,
        num_tokens_per_microbatch=(
            batch_size * spec.sequence_length
        ),
    )


@pytest.fixture
def loader(loader_config, image_spec):
    dataloader = make_loader(loader_config, image_spec)

    yield dataloader

    dataloader.close()


# ---------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------

def test_image_source(image_dataset):
    source = ImageSource(
        ImageSource.Config(
            root=str(image_dataset),
            dataset="folder",
            download=False,
        )
    )

    assert len(source) == 8

    sample = source[0]

    assert sample["tokens"].shape == (12,)
    assert sample["tokens"].dtype == np.int64

    np.testing.assert_array_equal(
        sample["tokens"],
        np.arange(12),
    )


def test_image_source_limit(image_dataset):
    source = ImageSource(
        ImageSource.Config(
            root=str(image_dataset),
            dataset="folder",
            download=False,
            limit=4,
        )
    )

    assert len(source) == 4


def test_invalid_source_limit(image_dataset):
    with pytest.raises(ValueError):
        ImageSource(
            ImageSource.Config(
                root=str(image_dataset),
                dataset="folder",
                download=False,
                limit=0,
            )
        )


# ---------------------------------------------------------------------
# Grain microbatch
# ---------------------------------------------------------------------

def test_microbatch_shape(loader, image_spec):
    batch = next(iter(loader))

    length = image_spec.sequence_length
    budget = 2 * length

    assert batch.input.shape == (budget,)
    assert batch.labels.shape == (budget,)
    assert batch.positions.shape == (budget,)
    assert batch.padding_mask.shape == (budget,)

    assert batch.input.dtype == torch.long
    assert batch.labels.dtype == torch.long
    assert batch.positions.dtype == torch.long
    assert batch.padding_mask.dtype == torch.bool


def test_autoregressive_shift(loader, image_spec):
    batch = next(iter(loader))

    length = image_spec.sequence_length

    for i in range(2):
        start = i * length
        end = start + length

        inputs = batch.input[start:end]
        labels = batch.labels[start:end]

        # Each synthetic image contains consecutive byte values.
        torch.testing.assert_close(
            labels,
            inputs + 1,
        )


def test_position_reset(loader, image_spec):
    batch = next(iter(loader))

    length = image_spec.sequence_length

    expected = torch.arange(length).repeat(2)

    torch.testing.assert_close(
        batch.positions,
        expected,
    )


def test_no_padding(loader, image_spec):
    batch = next(iter(loader))

    assert not batch.padding_mask.any()
    assert not (batch.labels == IGNORE_INDEX).any()

    assert batch.input.numel() == (
        2 * image_spec.sequence_length
    )


def test_loss_token_count(loader, image_spec):
    batch = next(iter(loader))

    expected = 2 * image_spec.sequence_length

    assert batch.loss_token_counts.sum().item() == expected


def test_image_boundaries(loader, image_spec):
    batch = next(iter(loader))

    length = image_spec.sequence_length

    # First image: bytes 0..11
    torch.testing.assert_close(
        batch.input[:length],
        torch.arange(0, 11),
    )

    torch.testing.assert_close(
        batch.labels[:length],
        torch.arange(1, 12),
    )

    # Second image: bytes 16..27
    torch.testing.assert_close(
        batch.input[length:],
        torch.arange(16, 27),
    )

    torch.testing.assert_close(
        batch.labels[length:],
        torch.arange(17, 28),
    )


# ---------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------

def test_loader_checkpoint(loader_config, image_spec):
    loader = make_loader(loader_config, image_spec)

    try:
        iterator = iter(loader)

        # Consume two microbatches.
        next(iterator)
        next(iterator)

        state = loader.state_dict()

        # This is the batch we expect after restoring.
        expected = next(iterator)

    finally:
        loader.close()

    restored = make_loader(loader_config, image_spec)

    try:
        restored.load_state_dict(state)

        actual = next(iter(restored))

        torch.testing.assert_close(
            actual.input,
            expected.input,
        )

        torch.testing.assert_close(
            actual.labels,
            expected.labels,
        )

        torch.testing.assert_close(
            actual.positions,
            expected.positions,
        )

        torch.testing.assert_close(
            actual.padding_mask,
            expected.padding_mask,
        )

    finally:
        restored.close()


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------

def test_deterministic_shuffle(loader_config, image_spec):
    loader_config.shuffle = True

    loader_a = make_loader(loader_config, image_spec)
    loader_b = make_loader(loader_config, image_spec)

    try:
        iterator_a = iter(loader_a)
        iterator_b = iter(loader_b)

        for _ in range(4):
            batch_a = next(iterator_a)
            batch_b = next(iterator_b)

            torch.testing.assert_close(
                batch_a.input,
                batch_b.input,
            )

            torch.testing.assert_close(
                batch_a.labels,
                batch_b.labels,
            )

    finally:
        loader_a.close()
        loader_b.close()


# ---------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------

def test_insufficient_token_budget(
    loader_config,
    image_spec,
):
    tokenizer = ByteTokenizer(
        ByteTokenizer.Config(),
        tokenizer_path="",
    )

    with pytest.raises(ValueError):
        loader_config.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=tokenizer,
            max_context_length=image_spec.sequence_length,
            num_tokens_per_microbatch=(
                image_spec.sequence_length - 1
            ),
        )

def test_non_divisible_token_budget(
    loader_config,
    image_spec,
):
    tokenizer = ByteTokenizer(
        ByteTokenizer.Config(),
        tokenizer_path="",
    )

    length = image_spec.sequence_length
    budget = 2 * length + 3

    loader = loader_config.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=tokenizer,
        max_context_length=length,
        num_tokens_per_microbatch=budget,
    )

    try:
        batch = next(iter(loader))

        assert batch.input.numel() == budget

        assert not batch.padding_mask[:2 * length].any()
        assert batch.padding_mask[2 * length:].all()

        assert (
            batch.labels[2 * length:] == IGNORE_INDEX
        ).all()

        assert batch.loss_token_counts.sum().item() == (
            2 * length
        )

    finally:
        loader.close()
