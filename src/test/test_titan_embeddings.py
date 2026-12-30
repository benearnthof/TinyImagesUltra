import pytest
import torch

from modules import (
    FactorizedPositionEmbedding as ReferenceEmbedding,
)

from titan.embeddings import FactorizedPositionEmbedding


@pytest.mark.parametrize("order", ["pixel", "channel"])
def test_embedding_equivalence(order):

    height = 32
    width = 32
    channels = 3
    dim = 256

    reference = ReferenceEmbedding(
        height=height,
        width=width,
        channels=channels,
        dim=dim,
        order=order,
    )

    embedding = FactorizedPositionEmbedding(
        height=height,
        width=width,
        channels=channels,
        dim=dim,
        order=order,
    )

    embedding.row_embedding.load_state_dict(
        reference.row_embedding.state_dict()
    )

    embedding.col_embedding.load_state_dict(
        reference.col_embedding.state_dict()
    )

    embedding.channel_embedding.load_state_dict(
        reference.channel_embedding.state_dict()
    )

    tokens = torch.zeros(
        2,
        height * width * channels,
        dtype=torch.long,
    )

    expected = reference(tokens)
    actual = embedding(tokens)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0,
    )

@pytest.mark.parametrize("order", ["pixel", "channel"])
def test_embedding_offset(order):

    embedding = FactorizedPositionEmbedding(
        height=32,
        width=32,
        channels=3,
        dim=256,
        order=order,
    )

    tokens = torch.zeros(1, 3072, dtype=torch.long)

    full = embedding(tokens)

    offset = 123
    length = 256

    chunk = embedding(
        tokens[:, offset:offset + length],
        offset=offset,
    )

    torch.testing.assert_close(
        chunk,
        full[offset:offset + length],
    )
