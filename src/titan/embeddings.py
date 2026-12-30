from dataclasses import dataclass

import torch
import torch.nn as nn

from torchtitan.models.base.module import Module


class FactorizedPositionEmbedding(Module):

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        height: int
        width: int
        channels: int
        dim: int
        order: str = "pixel"

    def __init__(self, config: Config):
        super().__init__()

        self.height = config.height
        self.width = config.width
        self.channels = config.channels
        self.dim = config.dim
        self.order = config.order
        # let torchtitan handle initialization -> init as empty tensors
        self.row = nn.Parameter(
            torch.empty(config.height, config.dim)
        )

        self.col = nn.Parameter(
            torch.empty(config.width, config.dim)
        )

        self.channel = nn.Parameter(
            torch.empty(config.channels, config.dim)
        )

    def get_coordinates(
        self,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        if self.order == "pixel":
            channel = positions % self.channels
            col = (positions // self.channels) % self.width
            row = positions // (self.width * self.channels)

        elif self.order == "channel":
            col = positions % self.width
            row = (positions // self.width) % self.height
            channel = positions // (self.height * self.width)

        else:
            raise ValueError(f"Unknown order: {self.order}")

        return row, col, channel

    def forward(
        self,
        positions: torch.Tensor,
    ) -> torch.Tensor:

        row, col, channel = self.get_coordinates(positions)

        return (
            self.row[row]
            + self.col[col]
            + self.channel[channel]
        )
