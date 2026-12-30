from functools import partial

import torch
import torch.nn as nn

from titan.embeddings import FactorizedPositionEmbedding


def test_position_embeddings():

    torch.manual_seed(42)

    config = FactorizedPositionEmbedding.Config(
        height=32,
        width=32,
        channels=3,
        dim=128,
        order="pixel",
        param_init={
            "row": partial(nn.init.normal_, std=0.02),
            "col": partial(nn.init.normal_, std=0.02),
            "channel": partial(nn.init.normal_, std=0.02),
        },
    )

    embedding = config.build()
    embedding.init_states()

    positions = torch.arange(3072)

    output = embedding(positions)

    assert output.shape == (3072, 128)
    assert torch.isfinite(output).all()

    # Check the first pixel's three channels.
    torch.testing.assert_close(
        output[0],
        embedding.row[0]
        + embedding.col[0]
        + embedding.channel[0],
    )

    # Check the transition to the next pixel.
    torch.testing.assert_close(
        output[3],
        embedding.row[0]
        + embedding.col[1]
        + embedding.channel[0],
    )

    # Check the transition to the next row.
    torch.testing.assert_close(
        output[96],
        embedding.row[1]
        + embedding.col[0]
        + embedding.channel[0],
    )
