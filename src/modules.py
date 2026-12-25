
import torch
import torch.nn as nn


class FactorizedPositionEmbedding(nn.Module):
    """Learned row, column and channel embeddings."""

    def __init__(
        self,
        height: int,
        width: int,
        dim: int,
        order: str = "pixel",
    ):
        super().__init__()

        if order not in ("pixel", "channel"):
            raise ValueError(f"Unknown order: {order}")

        self.height = height
        self.width = width
        self.order = order

        self.row_embed = nn.Embedding(height, dim)
        self.col_embed = nn.Embedding(width, dim)
        self.channel_embed = nn.Embedding(3, dim)

        # Precompute spatial coordinates for each sequence position.
        positions = torch.arange(height * width * 3)

        if order == "pixel":
            channel = positions % 3
            row = positions // (width * 3)
            col = (positions // 3) % width
        else:
            channel = positions // (height * width)
            row = (positions // width) % height
            col = positions % width

        self.register_buffer("row_ids", row)
        self.register_buffer("col_ids", col)
        self.register_buffer("channel_ids", channel)

    def forward(self, seq_len: int) -> torch.Tensor:
        return (
            self.row_embed(self.row_ids[:seq_len])
            + self.col_embed(self.col_ids[:seq_len])
            + self.channel_embed(self.channel_ids[:seq_len])
        )


class CausalSelfAttention(nn.Module):
    """Standard multi-head causal self-attention."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        max_seq_len: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # True entries are allowed to attend.
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # [B, T, C] -> [B, heads, T, head_dim]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Explicit attention matrix: [B, heads, T, T]
        scores = (q @ k.transpose(-2, -1)) * self.head_dim**-0.5

        scores = scores.masked_fill(
            ~self.causal_mask[:T, :T],
            float("-inf"),
        )

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = attn @ v

        # [B, heads, T, head_dim] -> [B, T, C]
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden_dim: int,
        max_seq_len: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.attn = CausalSelfAttention(
            dim=dim,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

        self.ffn = FeedForward(
            dim=dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
