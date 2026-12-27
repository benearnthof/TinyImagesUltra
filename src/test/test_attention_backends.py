import pytest
import torch

from model import ImageTransformer, TransformerConfig


@pytest.mark.parametrize("backend", ["sdpa"])
def test_attention_backend_equivalence(backend):
    torch.manual_seed(42)
    config = dict(height=4, width=4, channels=3, dim=64, n_heads=4, n_layers=2)
    reference = ImageTransformer(TransformerConfig(**config))
    candidate = ImageTransformer(TransformerConfig(**config, attention_backend=backend))
    candidate.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, 256, (2, 48))
    expected = reference(tokens)
    actual = candidate(tokens)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for p, q in zip(reference.parameters(), candidate.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)


def test_sdpa_cached_chunk():
    config = TransformerConfig(height=4, width=4, dim=64, n_heads=4,
                               n_layers=2, attention_backend="sdpa")
    model = ImageTransformer(config).eval()
    tokens = torch.randint(0, 256, (2, 48))
    with torch.no_grad():
        full = model(tokens)
        _, cache = model(tokens[:, :10], use_cache=True)
        chunk, _ = model(tokens[:, 10:20], kv_cache=cache, use_cache=True)
    torch.testing.assert_close(chunk, full[:, 10:20], atol=1e-5, rtol=1e-5)
