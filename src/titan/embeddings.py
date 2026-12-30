"""
The current implementation precomputes coordinate indices using torch.meshgrid and registers them as buffers.
This is fine for a basic implementation but not ideal for large-scale distributed training. 
Considering TorchTitan's model initialization lifecycle we might run into trouble when initializing on the meta device.
Specifically, TT provides an init mechanism through `param_init` and `init_states`, including support for device-dependent buffer init.
To make use of this, and not reinvent the wheel unnecessarily, we can either retain precomputed coordinate buffers and implement their init explicitly,
or compute the coordinates directly from sequence positions. The latter should scale better because it is cheap enough for 3 channel images and requires 
no changes beyond passing the correct size of the training images to the function.
This also avoids persitent positional buffers, simplifies meta-device construction, and makes serialization order explicit. 
"""

import torch
import torch.nn as nn


class FactorizedPositionEmbedding(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        channels: int,
        dim: int,
        order: str = "pixel",
    ):
        super().__init__()

        if order not in ("pixel", "channel"):
            raise ValueError(f"Unknown order: {order}")

        self.height = height
        self.width = width
        self.channels = channels
        self.order = order

        self.max_seq_len = height * width * channels

        self.row_embedding = nn.Embedding(height, dim)
        self.col_embedding = nn.Embedding(width, dim)
        self.channel_embedding = nn.Embedding(channels, dim)
        # parameter initialization is handled via config later

    def get_coordinates(
        self,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        if self.order == "pixel":
            rows = positions // (self.width * self.channels)

            cols = (
                positions // self.channels
            ) % self.width

            channels = positions % self.channels

        else:
            channels = positions // (
                self.height * self.width
            )

            rows = (
                positions // self.width
            ) % self.height

            cols = positions % self.width

        return rows, cols, channels

    def forward(
        self,
        tokens: torch.Tensor,
        offset: int = 0,
    ) -> torch.Tensor:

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
