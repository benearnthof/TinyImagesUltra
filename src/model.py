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
    n_heads: int = 4
    n_layers: int = 24
    mlp_ratio: int = 4

    dropout: float = 0.0
    order: str = "pixel"
    attention_backend: str = "manual"

    @property
    def max_seq_len(self):
        return self.height * self.width * self.channels


class ImageTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.dim,
        )

        self.position_embedding = FactorizedPositionEmbedding(
            height=config.height,
            width=config.width,
            channels=config.channels,
            dim=config.dim,
            order=config.order,
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=config.dim,
                n_heads=config.n_heads,
                max_seq_len=config.max_seq_len,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
                attention_backend=config.attention_backend,
            )
            for _ in range(config.n_layers)
        ])

        self.ln_f = nn.LayerNorm(config.dim)

        self.lm_head = nn.Linear(
            config.dim,
            config.vocab_size,
            bias=False,
        )

    def forward(
        self,
        tokens,
        last_token_only=False,
        kv_cache=None,
        use_cache=False,
    ):
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError("Expected nonempty tokens of shape [B, T]")

        if kv_cache is not None and not use_cache:
            raise ValueError("kv_cache requires use_cache=True")

        if kv_cache is not None:
            if len(kv_cache) != len(self.blocks):
                raise ValueError("Invalid number of layer caches")

            offset = kv_cache[0][0].shape[2]
        else:
            offset = 0

        if offset + tokens.shape[1] > self.config.max_seq_len:
            raise ValueError("Sequence exceeds maximum context length")

        x = self.token_embedding(tokens)
        x = x + self.position_embedding(tokens, offset=offset)

        new_cache = []

        for i, block in enumerate(self.blocks):
            if use_cache:
                layer_cache = (
                    kv_cache[i] if kv_cache is not None else None
                )

                x, layer_cache = block(
                    x,
                    kv_cache=layer_cache,
                    use_cache=True,
                )

                new_cache.append(layer_cache)
            else:
                x = block(x)

        # Only project the final token during generation.
        if last_token_only:
            x = x[:, -1:, :]

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if use_cache:
            return logits, new_cache

        return logits