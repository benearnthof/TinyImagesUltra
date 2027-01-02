"""
flavors.py provides custom modules for our purposes. 
This reuses as much as possible from the llama example here: 
https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/llama3/flavors.py
And assumes that TinyImagesModel.Config exposes height, width, channels, and order.
"""

from collections.abc import Callable
from functools import partial

import torch.nn as nn

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan.models.common import (
    Linear,
    RMSNorm,
    VocabParallelEmbedding,
    compute_ffn_hidden_dim,
)

from torchtitan.models.common.config_utils import (
    get_attention_config,
    make_ffn_config,
    make_gqa_config,
)

from torchtitan.models.common.decoder_sharding import (
    lm_head_sharding_config,
    norm_sharding_config,
    token_embedding_sharding_config,
    replicated_state_sharding_config,
)

from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.models.llama3.model import Llama3TransformerBlock

from .embeddings import FactorizedPositionEmbedding
from .model import TinyImagesModel

# adopting the llama3 initialization for now (depthwise init)
_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=0.02),
    "bias": nn.init.zeros_,
}

_NORM_INIT = {
    "weight": nn.init.ones_,
}

_EMBEDDING_INIT = {
    "weight": partial(nn.init.normal_, std=1.0),
}

_POSITION_INIT = {
    "row": partial(nn.init.normal_, std=0.02),
    "col": partial(nn.init.normal_, std=0.02),
    "channel": partial(nn.init.normal_, std=0.02),
}


def _output_linear_init(dim: int) -> dict[str, Callable]:
    std = dim**-0.5

    return {
        "weight": partial(
            nn.init.trunc_normal_,
            std=std,
            a=-3 * std,
            b=3 * std,
        ),
        "bias": nn.init.zeros_,
    }


def _depth_init(layer_id: int) -> dict[str, Callable]:
    return {
        "weight": partial(
            nn.init.trunc_normal_,
            std=depth_scaled_std(0.02, layer_id),
        ),
        "bias": nn.init.zeros_,
    }

# best part of torchtitan: we do not need to implement any layers ourselves
def _build_layers(
    *,
    n_layers: int,
    dim: int,
    n_heads: int,
    n_kv_heads: int,
    hidden_dim: int,
    attn_backend: str,
    enable_sp: bool,
) -> list[Llama3TransformerBlock.Config]:

    inner_attention = get_attention_config(attn_backend)
    norm_sharding = norm_sharding_config(enable_sp=enable_sp)

    layers = []

    for layer_id in range(n_layers):
        layers.append(
            Llama3TransformerBlock.Config(
                attention_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    param_init=_NORM_INIT,
                    sharding_config=norm_sharding,
                ),
                ffn_norm=RMSNorm.Config(
                    normalized_shape=dim,
                    param_init=_NORM_INIT,
                    sharding_config=norm_sharding,
                ),
                attention=make_gqa_config(
                    dim=dim,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    wqkv_param_init=_LINEAR_INIT,
                    wo_param_init=_depth_init(layer_id),
                    inner_attention=inner_attention,
                    # rope=None since we use our own pos-embeddings
                    rope=None,
                    enable_sp=enable_sp,
                ),
                feed_forward=make_ffn_config(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    w13_param_init=_LINEAR_INIT,
                    w2_param_init=_depth_init(layer_id),
                    enable_sp=enable_sp,
                ),
            )
        )

    return layers

# general model config can then be implemented like so
def build_model_config(
    *,
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    height: int,
    width: int,
    channels: int = 3,
    vocab_size: int = 256,
    order: str = "pixel",
    attn_backend: str = "flex",
    # tt modules allow us to abstract away any parallelism to the respective config
    parallelism: ParallelismConfig,
) -> TinyImagesModel.Config:

    assert dim % n_heads == 0
    assert n_heads % n_kv_heads == 0

    seq_len = height * width * channels
    enable_sp = parallelism.enable_sequence_parallel

    hidden_dim = compute_ffn_hidden_dim(
        dim,
        multiple_of=256,
    )

    return TinyImagesModel.Config(
        dim=dim,
        vocab_size=vocab_size,
        max_context_length=seq_len,

        position_embeddings=FactorizedPositionEmbedding.Config(
            height=height,
            width=width,
            channels=channels,
            dim=dim,
            order=order,
            param_init=_POSITION_INIT,
            # name: dense_param_placement(tp=spmd.R)
            # https://github.com/pytorch/torchtitan/blob/eb8fe12d034994add0e9d53be8de28ece2d914a6/torchtitan/models/common/decoder_sharding.py#L239
            sharding_config=replicated_state_sharding_config(
                "row",
                "col",
                "channel",
            ),
        ),

        tok_embeddings=VocabParallelEmbedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
            param_init=_EMBEDDING_INIT,
            sharding_config=token_embedding_sharding_config(
                enable_sp=enable_sp,
            ),
        ),

        norm=RMSNorm.Config(
            normalized_shape=dim,
            param_init=_NORM_INIT,
            sharding_config=norm_sharding_config(
                enable_sp=enable_sp,
            ),
        ),

        lm_head=Linear.Config(
            in_features=dim,
            out_features=vocab_size,
            param_init=_output_linear_init(dim),
            sharding_config=lm_head_sharding_config(),
        ),

        layers=_build_layers(
            n_layers=n_layers,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            hidden_dim=hidden_dim,
            attn_backend=attn_backend,
            enable_sp=enable_sp,
        ),
    )

# finally, we can define the actual model "flavors" e.g. configs that
# specify the actual sizes of input data & transformer modules
def _debugmodel(
    attn_backend: str,
    *,
    parallelism: ParallelismConfig,
) -> TinyImagesModel.Config:

    return build_model_config(
        dim=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        height=32,
        width=32,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )


def _cifar10_small(
    attn_backend: str,
    *,
    parallelism: ParallelismConfig,
) -> TinyImagesModel.Config:

    return build_model_config(
        dim=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=4,
        height=32,
        width=32,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )


def _cifar10_medium(
    attn_backend: str,
    *,
    parallelism: ParallelismConfig,
) -> TinyImagesModel.Config:

    return build_model_config(
        dim=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=4,
        height=32,
        width=32,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )

def _cifar10_large(
    attn_backend: str,
    *,
    parallelism: ParallelismConfig,
) -> TinyImagesModel.Config:

    return build_model_config(
        dim=512,
        n_layers=32,
        n_heads=8,
        n_kv_heads=4,
        height=32,
        width=32,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )


def _imagenet64_medium(
    attn_backend: str,
    *,
    parallelism: ParallelismConfig,
) -> TinyImagesModel.Config:

    return build_model_config(
        dim=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=4,
        height=64,
        width=64,
        attn_backend=attn_backend,
        parallelism=parallelism,
    )

MODEL_FLAVORS = {
    "debug": _debugmodel,
    "cifar10_small": _cifar10_small,
    "cifar10_medium": _cifar10_medium,
    "cifar10_large": _cifar10_large,
    "imagenet64_medium": _imagenet64_medium,
}