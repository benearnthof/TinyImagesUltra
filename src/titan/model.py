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


class TinyImagesModel(Decoder):

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        position_embeddings: FactorizedPositionEmbedding.Config

    def __init__(self, config: Config):
        super().__init__(config)

        self.position_embeddings = (
            config.position_embeddings.build()
        )

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata=None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):

        if positions is None:
            positions = (
                torch.arange(
                    tokens.numel(),
                    device=tokens.device,
                )
                % self.config.max_context_length
            )

        h = self.tok_embeddings(tokens)
        h = h + self.position_embeddings(positions)

        return self.forward_embeddings(
            h,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )