import torch
import torch.nn as nn
import torch.nn.functional as F


class FactorizedPositionEmbedding(nn.Module):
    def __init__(
        self,
        height,
        width,
        channels,
        dim,
        order="pixel",
    ):
        super().__init__()

        if order not in ("pixel", "channel"):
            raise ValueError(f"Unknown order: {order}")

        self.row_embedding = nn.Embedding(height, dim)
        self.col_embedding = nn.Embedding(width, dim)
        self.channel_embedding = nn.Embedding(channels, dim)

        if order == "pixel":
            row, col, channel = torch.meshgrid(
                torch.arange(height),
                torch.arange(width),
                torch.arange(channels),
                indexing="ij",
            )
        else:
            channel, row, col = torch.meshgrid(
                torch.arange(channels),
                torch.arange(height),
                torch.arange(width),
                indexing="ij",
            )

        self.register_buffer("rows", row.flatten())
        self.register_buffer("cols", col.flatten())
        self.register_buffer("channels", channel.flatten())

    def forward(self, tokens, offset=0):
        end = offset + tokens.shape[1]

        return (
            self.row_embedding(self.rows[offset:end])
            + self.col_embedding(self.cols[offset:end])
            + self.channel_embedding(self.channels[offset:end])
        )


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        max_seq_len,
        dropout=0.0,
    ):
        super().__init__()

        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_seq_len = max_seq_len

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(
                max_seq_len,
                max_seq_len,
                dtype=torch.bool,
            )),
            persistent=False,
        )

    def forward(self, x, kv_cache=None, use_cache=False):
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        past_len = 0

        if kv_cache is not None:
            if not use_cache:
                raise ValueError("kv_cache requires use_cache=True")

            past_k, past_v = kv_cache
            past_len = past_k.shape[2]

            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        total_len = past_len + T

        if total_len > self.max_seq_len:
            raise ValueError("Attention context exceeds maximum length")

        scores = (
            q @ k.transpose(-2, -1)
        ) * (self.head_dim ** -0.5)

        # Query positions must be aligned with their absolute
        # positions in the cached sequence.
        mask = self.causal_mask[
            past_len:total_len,
            :total_len,
        ]

        scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.resid_dropout(self.proj(out))

        if use_cache:
            return out, (k, v)

        return out


class FeedForward(nn.Module):
    def __init__(self, dim, mlp_ratio=4, dropout=0.0):
        super().__init__()

        hidden_dim = int(dim * mlp_ratio)

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        max_seq_len,
        mlp_ratio=4,
        dropout=0.0,
    ):
        super().__init__()

        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        self.attn = CausalSelfAttention(
            dim=dim,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

        self.mlp = FeedForward(
            dim=dim,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

    def forward(self, x, kv_cache=None, use_cache=False):
        if use_cache:
            attn_out, new_cache = self.attn(
                self.ln1(x),
                kv_cache=kv_cache,
                use_cache=True,
            )
        else:
            attn_out = self.attn(self.ln1(x))

        x = x + attn_out
        x = x + self.mlp(self.ln2(x))

        if use_cache:
            return x, new_cache

        return x