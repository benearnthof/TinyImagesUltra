
from dataclasses import dataclass

import torch
import torch.nn as nn

from modules import (
    FactorizedPositionEmbedding,
    TransformerBlock,
)


@dataclass
class TransformerConfig:
    height: int = 32
    width: int = 32
    channels: int = 3

    vocab_size: int = 256

    dim: int = 256
    n_heads: int = 8
    n_layers: int = 8
    mlp_ratio: int = 4

    dropout: float = 0.0
    order: str = "pixel"

    @property
    def max_seq_len(self) -> int:
        return self.height * self.width * self.channels


class ImageTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.config = config

        if config.channels != 3:
            raise ValueError("Currently only RGB images are supported")

        self.token_embed = nn.Embedding(
            config.vocab_size,
            config.dim,
        )

        self.position_embed = FactorizedPositionEmbedding(
            height=config.height,
            width=config.width,
            dim=config.dim,
            order=config.order,
        )

        self.embed_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=config.dim,
                n_heads=config.n_heads,
                hidden_dim=config.dim * config.mlp_ratio,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout,
            )
            for _ in range(config.n_layers)
        ])

        self.norm = nn.LayerNorm(config.dim)

        self.head = nn.Linear(
            config.dim,
            config.vocab_size,
            bias=False,
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape

        if T > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {T} exceeds "
                f"maximum {self.config.max_seq_len}"
            )

        x = self.token_embed(tokens)
        x = x + self.position_embed(T)
        x = self.embed_dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        logits = self.head(x)

        return logits
