"""
Regression tests for causal attention and packed image isolation.

Tests:
    1. Future-token invariance
    2. Cross-image isolation
    3. Packed vs. independent execution
    4. Factorized positional embedding consistency

Requires CUDA for TorchTitan's compiled FlexAttention backend.
"""

import pytest
import torch

from torchtitan.config.parallelism import ParallelismConfig

from src.titan.flavors import build_model_config


HEIGHT = 8
WIDTH = 16
CHANNELS = 3

SEQ_LEN = HEIGHT * WIDTH * CHANNELS
VOCAB_SIZE = 256


@pytest.fixture(scope="module")
def model():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for FlexAttention")

    torch.manual_seed(42)

    config = build_model_config(
        dim=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        height=HEIGHT,
        width=WIDTH,
        channels=CHANNELS,
        vocab_size=VOCAB_SIZE,
        order="pixel",
        attn_backend="flex",
        parallelism=ParallelismConfig(),
    )

    model = config.build().cuda()

    # Initialize parameters using TorchTitan's initialization logic.
    model.init_states()

    model.eval()

    return model


@pytest.fixture
def tokens():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(42)

    return torch.randint(
        low=0,
        high=VOCAB_SIZE,
        size=(2 * SEQ_LEN,),
        generator=generator,
        device="cuda",
        dtype=torch.long,
    )


def make_positions(num_images: int, device):
    """
    Construct packed positions with a reset at each image boundary.

    Example:
        [0, 1, ..., L-1, 0, 1, ..., L-1]
    """
    return torch.arange(
        SEQ_LEN,
        device=device,
        dtype=torch.long,
    ).repeat(num_images)


@torch.no_grad()
def forward(model, tokens, positions):
    """
    Execute the actual model using TorchTitan's native
    attention metadata construction.
    """
    metadata = model._get_attention_metadata(
        positions=positions,
    )

    assert metadata, "No attention metadata was generated"

    return model(
        tokens=tokens,
        positions=positions,
        attention_metadata=metadata,
    )


def perturb(tokens):
    """
    Change every token while preserving the valid byte range.
    """
    return (tokens + 127) % VOCAB_SIZE


def test_future_token_invariance(model, tokens):
    """
    Changing future tokens must not affect earlier logits.
    """
    positions = make_positions(2, tokens.device)

    cutoff = SEQ_LEN // 2

    modified = tokens.clone()
    modified[cutoff:] = perturb(modified[cutoff:])

    original_logits = forward(model, tokens, positions)
    modified_logits = forward(model, modified, positions)

    torch.testing.assert_close(
        original_logits[:cutoff],
        modified_logits[:cutoff],
        atol=1e-5,
        rtol=1e-5,
    )


def test_cross_image_isolation(model, tokens):
    """
    Changing image A must not affect image B.
    """
    positions = make_positions(2, tokens.device)

    modified = tokens.clone()
    modified[:SEQ_LEN] = perturb(modified[:SEQ_LEN])

    original_logits = forward(model, tokens, positions)
    modified_logits = forward(model, modified, positions)

    torch.testing.assert_close(
        original_logits[SEQ_LEN:],
        modified_logits[SEQ_LEN:],
        atol=1e-5,
        rtol=1e-5,
    )


def test_packed_vs_unpacked(model, tokens):
    """
    Processing two packed images must be equivalent to
    processing each image independently.
    """
    packed_positions = make_positions(2, tokens.device)
    single_positions = make_positions(1, tokens.device)

    packed_logits = forward(
        model,
        tokens,
        packed_positions,
    )

    logits_a = forward(
        model,
        tokens[:SEQ_LEN],
        single_positions,
    )

    logits_b = forward(
        model,
        tokens[SEQ_LEN:],
        single_positions,
    )

    independent_logits = torch.cat(
        [logits_a, logits_b],
        dim=0,
    )

    torch.testing.assert_close(
        packed_logits,
        independent_logits,
        atol=1e-4,
        rtol=1e-4,
    )


@torch.no_grad()
def test_position_embedding_reset(model, tokens):
    """
    Corresponding byte positions in different images must
    receive identical factorized positional embeddings.
    """
    positions = make_positions(2, tokens.device)

    embeddings = model.position_embeddings(positions)

    torch.testing.assert_close(
        embeddings[:SEQ_LEN],
        embeddings[SEQ_LEN:],
        atol=0,
        rtol=0,
    )