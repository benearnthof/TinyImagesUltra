import numpy as np

from titan.dataset import (
    ImageSource,
    ImageProcessor,
    ImageCollator,
    CIFAR10,
    IMAGENET64,
    build_dataloader,
)

from torchtitan.components.data import (
    SingleDatasetConfig,
    GrainDataLoader,
)


def test_cifar10_source():

    config = ImageSource.Config(
        root="./data",
        dataset="cifar10",
        split="train",
        order="pixel",
        download=True,
    )

    source = config.build()

    assert len(source) == 50_000

    sample = source[0]

    assert sample["tokens"].shape == (3072,)
    assert sample["tokens"].dtype == np.int64

    assert 0 <= sample["label"] < 10

    assert sample["tokens"].min() >= 0
    assert sample["tokens"].max() <= 255

import grain.python as grain

from torchtitan.components.data import (
    DatasetBuildContext,
    TextSequence,
)


def make_test_context(
    max_context_length: int = 3072,
    num_tokens_per_microbatch: int = 3071,
) -> DatasetBuildContext:

    return DatasetBuildContext(
        tokenizer=None,
        max_context_length=max_context_length,
        num_tokens_per_microbatch=num_tokens_per_microbatch,
        read_options=grain.ReadOptions(),
    )

def test_cifar10_processor():

    source = ImageSource.Config(
        dataset="cifar10",
        split="train",
        download=True,
    ).build()

    processor = ImageProcessor.Config().build(
        context=make_test_context(),
    )

    sample = source[0]

    result = processor(
        sample,
        rng=np.random.default_rng(42),
    )

    assert isinstance(result, TextSequence)

    assert result.input_ids.shape == (3071,)
    assert result.labels.shape == (3071,)

    assert result.input_ids.dtype == np.int64
    assert result.labels.dtype == np.int64

    # Verify the autoregressive shift.
    np.testing.assert_array_equal(
        result.input_ids[1:],
        result.labels[:-1],
    )

    # Verify against the original image.
    np.testing.assert_array_equal(
        result.input_ids,
        sample["tokens"][:-1],
    )

    np.testing.assert_array_equal(
        result.labels,
        sample["tokens"][1:],
    )


import torch


def test_cifar10_collator():

    batch_size = 4
    seq_len = CIFAR10.sequence_length

    context = make_test_context(
        max_context_length=CIFAR10.num_tokens,
        num_tokens_per_microbatch=batch_size * seq_len,
    )

    collator = ImageCollator.Config(
        sequence_length=seq_len,
    ).build(context=context)

    assert collator.num_rows_per_microbatch() == batch_size

    processor = ImageProcessor.Config().build(
        context=context,
    )

    rng = np.random.default_rng(42)

    samples = [
        processor(
            {
                "tokens": rng.integers(
                    0, 256,
                    size=CIFAR10.num_tokens,
                    dtype=np.int64,
                ),
                "label": i,
            },
            rng=rng,
        )
        for i in range(batch_size)
    ]

    batch = collator(samples)

    assert batch.input.shape == (batch_size * seq_len,)
    assert batch.labels.shape == (batch_size * seq_len,)
    assert batch.positions.shape == (batch_size * seq_len,)
    assert batch.padding_mask.shape == (batch_size * seq_len,)

    assert batch.input.dtype == torch.long
    assert batch.labels.dtype == torch.long

    # Each image must start at position zero.
    positions = batch.positions.view(batch_size, seq_len)

    assert torch.all(positions[:, 0] == 0)

    # No padding is expected with an exact token budget.
    assert not batch.padding_mask.any()

def test_cifar10_dataloader_config():

    config = build_dataloader(
        spec=CIFAR10,
        dataset="cifar10",
        split="train",
        download=False,
    )

    assert isinstance(config, GrainDataLoader.Config)

    assert config.seed == 42
    assert config.shuffle
    assert config.repeat

    assert isinstance(
        config.dataset,
        SingleDatasetConfig,
    )

    assert isinstance(
        config.dataset.source,
        ImageSource.Config,
    )

    assert isinstance(
        config.dataset.processor,
        ImageProcessor.Config,
    )

    assert isinstance(
        config.collator,
        ImageCollator.Config,
    )

    assert config.collator.sequence_length == 3071

# # TODO: test imagenet64 compat
# def test_imagenet64_dataloader_config():

#     config = build_dataloader(
#         spec=IMAGENET64,
#         root="./data/imagenet64",
#         dataset="imagenet64",
#         split="train",
#         download=False,
#     )

#     assert IMAGENET64.num_tokens == 12288
#     assert IMAGENET64.sequence_length == 12287

#     assert config.dataset.source.dataset == "imagenet64"
#     assert config.collator.sequence_length == 12287

def test_cifar10_grain_loader():

    batch_size = 4
    seq_len = CIFAR10.sequence_length

    config = build_dataloader(
        spec=CIFAR10,
        dataset="cifar10",
        split="train",
        download=True,
        repeat=False,
        shuffle=False,
    )

    loader = config.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        max_context_length=CIFAR10.num_tokens,
        num_tokens_per_microbatch=batch_size * seq_len,
    )

    try:
        batch = next(iter(loader))

        assert batch.input.shape == (batch_size * seq_len,)
        assert batch.labels.shape == (batch_size * seq_len,)

        positions = batch.positions.view(batch_size, seq_len)

        assert torch.all(positions[:, 0] == 0)

        assert batch.loss_token_counts.item() == (
            batch_size * seq_len
        )

    finally:
        loader.close()

def test_dataloader_checkpoint():

    batch_size = 4
    seq_len = CIFAR10.sequence_length

    config = build_dataloader(
        spec=CIFAR10,
        dataset="cifar10",
        download=True,
        shuffle=True,
        repeat=True,
    )

    def make_loader():
        return config.build(
            dp_world_size=1,
            dp_rank=0,
            tokenizer=None,
            max_context_length=CIFAR10.num_tokens,
            num_tokens_per_microbatch=batch_size * seq_len,
        )

    loader = make_loader()

    try:
        iterator = iter(loader)

        # Advance the loader.
        for _ in range(3):
            next(iterator)

        state = loader.state_dict()

        expected = next(iterator)

        restored = make_loader()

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

        finally:
            restored.close()

    finally:
        loader.close()

