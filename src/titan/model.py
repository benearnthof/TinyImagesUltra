"""
Because we are trying to model raw byte (pre-tokenized) sequences we can reuse a lot of the llama3 architecture.
https://github.com/pytorch/torchtitan/blob/main/torchtitan_recipes/models/llama3.py
and of course any specialized components the llama3 implementation interacts with.
Individual transformer layers are then customizable via `flavors.py`
Respective llama3 implementation here: 
Decoder https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/decoder.py
Flavors https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/llama3/flavors.py
"""

from dataclasses import dataclass

import torch

from torchtitan.models.common.decoder import Decoder

from .embeddings import FactorizedPositionEmbedding


class ImageTransformer(Decoder):

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        height: int = 32
        width: int = 32
        channels: int = 3
        order: str = "pixel"

    def __init__(self, config: Config):
        super().__init__(config)

        self.position_embeddings = FactorizedPositionEmbedding(
            height=config.height,
            width=config.width,
            channels=config.channels,
            dim=config.dim,
            order=config.order,
        )
    # we only need to reimplement the forward pass to support our embeddings
    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        offset: int = 0,
    ) -> torch.Tensor:
    # support explicit positions 
        if positions is None:
            positions = torch.arange(
                offset,
                offset + tokens.shape[-1],
                device=tokens.device,
            )

        rows, cols, channels = self.get_coordinates(
            positions
        )

        return (
            self.row_embedding(rows)
            + self.col_embedding(cols)
            + self.channel_embedding(channels)
        )