import pytest
import torch
import torch.nn.functional as F

from model import ImageTransformer, TransformerConfig


@pytest.fixture
def config():
    return TransformerConfig(
        height=4,
        width=4,
        channels=3,
        vocab_size=256,
        dim=64,
        n_heads=4,
        n_layers=2,
        mlp_ratio=4,
        dropout=0.0,
        order="pixel",
    )


@pytest.fixture
def model(config):
    torch.manual_seed(42)
    return ImageTransformer(config)


@pytest.fixture
def tokens(config):
    torch.manual_seed(42)

    return torch.randint(
        0,
        config.vocab_size,
        (2, config.height * config.width * config.channels),
    )


def test_output_shape(model, tokens, config):
    logits = model(tokens)

    assert logits.shape == (
        tokens.shape[0],
        tokens.shape[1],
        config.vocab_size,
    )


def test_output_dtype(model, tokens):
    logits = model(tokens)

    assert logits.dtype == torch.float32


def test_output_finite(model, tokens):
    logits = model(tokens)

    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_batch_size(model, config, batch_size):
    seq_len = config.height * config.width * config.channels

    tokens = torch.randint(
        0, config.vocab_size, (batch_size, seq_len)
    )

    logits = model(tokens)

    assert logits.shape == (
        batch_size,
        seq_len,
        config.vocab_size,
    )


def test_causal_mask(model, tokens):
    """Future tokens must not influence earlier predictions."""

    model.eval()

    prefix_len = tokens.shape[1] // 2

    modified = tokens.clone()
    modified[:, prefix_len:] = (
        modified[:, prefix_len:] + 1
    ) % 256

    with torch.no_grad():
        original_logits = model(tokens)
        modified_logits = model(modified)

    torch.testing.assert_close(
        original_logits[:, :prefix_len],
        modified_logits[:, :prefix_len],
        atol=1e-5,
        rtol=1e-5,
    )


def test_backward_pass(model, tokens, config):
    x = tokens[:, :-1]
    y = tokens[:, 1:]

    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        y.reshape(-1),
    )

    loss.backward()

    assert torch.isfinite(loss)

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, (
                f"Missing gradient: {name}"
            )
            assert torch.isfinite(param.grad).all(), (
                f"Non-finite gradient: {name}"
            )


def test_optimizer_step(model, tokens, config):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4
    )

    before = [
        p.detach().clone() for p in model.parameters()
    ]

    x = tokens[:, :-1]
    y = tokens[:, 1:]

    optimizer.zero_grad(set_to_none=True)

    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, config.vocab_size),
        y.reshape(-1),
    )

    loss.backward()
    optimizer.step()

    assert any(
        not torch.equal(old, new.detach())
        for old, new in zip(before, model.parameters())
    )


def test_overfit_single_batch(model, tokens, config):
    """The model should be able to memorize a small batch."""

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3
    )

    x = tokens[:, :-1]
    y = tokens[:, 1:]

    losses = []

    for _ in range(20):
        optimizer.zero_grad(set_to_none=True)

        logits = model(x)

        loss = F.cross_entropy(
            logits.reshape(-1, config.vocab_size),
            y.reshape(-1),
        )

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.8


def test_eval_deterministic(model, tokens):
    model.eval()

    with torch.no_grad():
        first = model(tokens)
        second = model(tokens)

    torch.testing.assert_close(first, second)


def test_state_dict_roundtrip(model, tokens, config):
    model.eval()

    with torch.no_grad():
        expected = model(tokens)

    restored = ImageTransformer(config)
    restored.load_state_dict(model.state_dict())
    restored.eval()

    with torch.no_grad():
        actual = restored(tokens)

    torch.testing.assert_close(expected, actual)


@pytest.mark.parametrize("order", ["pixel", "channel"])
def test_serialization_order(order):
    config = TransformerConfig(
        height=4,
        width=4,
        channels=3,
        dim=64,
        n_heads=4,
        n_layers=2,
        order=order,
    )

    model = ImageTransformer(config)

    tokens = torch.randint(0, 256, (2, 48))
    logits = model(tokens)

    assert logits.shape == (2, 48, 256)
    assert torch.isfinite(logits).all()

@torch.no_grad()
def test_last_token_only(model, tokens):
    model.eval()

    full = model(tokens)

    last = model(
        tokens,
        last_token_only=True,
    )

    torch.testing.assert_close(
        full[:, -1:, :],
        last,
        atol=1e-5,
        rtol=1e-5,
    )


@torch.no_grad()
def test_kv_cache_equivalence(model, tokens):
    model.eval()

    full_logits = model(tokens)

    prefix_len = tokens.shape[1] // 2

    # Prefill.
    logits, cache = model(
        tokens[:, :prefix_len],
        use_cache=True,
    )

    torch.testing.assert_close(
        logits,
        full_logits[:, :prefix_len],
        atol=1e-5,
        rtol=1e-5,
    )

    # Decode the remaining tokens one at a time.
    for pos in range(prefix_len, tokens.shape[1]):
        logits, cache = model(
            tokens[:, pos:pos + 1],
            kv_cache=cache,
            use_cache=True,
        )

        torch.testing.assert_close(
            logits,
            full_logits[:, pos:pos + 1],
            atol=1e-5,
            rtol=1e-5,
        )

        for k, v in cache:
            assert k.shape[2] == pos + 1
            assert v.shape[2] == pos + 1


@torch.no_grad()
def test_cached_last_token(model, tokens):
    model.eval()

    prefix_len = tokens.shape[1] // 2

    _, cache = model(
        tokens[:, :prefix_len],
        use_cache=True,
        last_token_only=True,
    )

    cached_logits, _ = model(
        tokens[:, prefix_len:prefix_len + 1],
        kv_cache=cache,
        use_cache=True,
        last_token_only=True,
    )

    reference = model(
        tokens[:, :prefix_len + 1],
        last_token_only=True,
    )

    torch.testing.assert_close(
        cached_logits,
        reference,
        atol=1e-5,
        rtol=1e-5,
    )


def test_context_limit(model, config):
    tokens = torch.zeros(
        1,
        config.max_seq_len + 1,
        dtype=torch.long,
    )

    with pytest.raises(ValueError):
        model(tokens)