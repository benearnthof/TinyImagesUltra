import pytest
import torch
import torch.nn.functional as F

from torchtitan.config.parallelism import ParallelismConfig

from titan.flavors import MODEL_FLAVORS


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="FlexAttention backward requires CUDA",
)
def test_debug_model():

    torch.manual_seed(42)

    device = torch.device("cuda")

    config = MODEL_FLAVORS["debug"](
        attn_backend="flex",
        parallelism=ParallelismConfig(),
    )

    model = config.build().to(device)
    model.init_states()

    batch_size = 2
    seq_len = config.max_context_length

    tokens = torch.randint(
        0,
        config.vocab_size,
        (batch_size, seq_len),
        device=device,
    )

    positions = torch.arange(
        seq_len,
        device=device,
    ).repeat(batch_size)

    # TorchTitan uses flattened, packed token sequences.
    tokens = tokens.flatten()

    metadata = model._get_attention_metadata(positions)

    logits = model(
        tokens,
        positions=positions,
        attention_metadata=metadata,
    )

    assert logits.shape == (
        batch_size * seq_len,
        config.vocab_size,
    )

    assert torch.isfinite(logits).all()

    print(f"Input shape:  {tokens.shape}")
    print(f"Output shape: {logits.shape}")

    print(
        f"Parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    targets = torch.randint(
        0,
        config.vocab_size,
        (batch_size * seq_len,),
        device=device,
    )

    loss = F.cross_entropy(logits, targets)

    assert torch.isfinite(loss)

    loss.backward()

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        assert parameter.grad is not None, (
            f"Missing gradient: {name}"
        )

        assert torch.isfinite(parameter.grad).all(), (
            f"Non-finite gradient: {name}"
        )

    print(f"Loss: {loss.item():.4f}")


def test_meta_initialization():

    config = MODEL_FLAVORS["debug"](
        attn_backend="flex",
        parallelism=ParallelismConfig(),
    )

    with torch.device("meta"):
        model = config.build()

    assert all(
        p.is_meta
        for p in model.parameters()
    )

    model.to_empty(device="cpu")
    model.init_states(buffer_device=torch.device("cpu"))

    assert all(
        not p.is_meta
        for p in model.parameters()
    )

    assert all(
        torch.isfinite(p).all()
        for p in model.parameters()
    )