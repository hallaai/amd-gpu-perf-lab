"""The optimized model variants must compute the same function as the originals, otherwise a
speed-up in e06 would be meaningless. GPU required."""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch", reason="PyTorch not installed")

from pyperf.models import (DCNv2, EmbeddingBagClassifier, GPTConfig, MaskedMeanClassifier, MiniGPT,  # noqa: E402
                           TritonBagClassifier,
                           make_tabular_data, make_text_data)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm GPU")


def test_three_embedding_classifiers_agree() -> None:
    V, D = 5000, 32
    ids, _ = make_text_data(64, V, 24, seed=3)
    ids = ids.cuda()
    torch.manual_seed(0)
    a = MaskedMeanClassifier(V, D).cuda()
    b = EmbeddingBagClassifier(V, D).cuda()
    c = TritonBagClassifier(V, D).cuda()
    with torch.no_grad():
        b.bag.weight.copy_(a.embedding.weight)
        c.weight.copy_(a.embedding.weight)
        for m in (b, c):
            m.classifier.load_state_dict(a.classifier.state_dict())
        ra, rb, rc = a(ids), b(ids), c(ids)
    assert torch.allclose(ra, rb, atol=1e-5) and torch.allclose(ra, rc, atol=1e-5)


def test_text_data_padding_and_labels() -> None:
    ids, y = make_text_data(1000, 10_000, 32, seed=0)
    assert ids.shape == (1000, 32) and set(y.unique().tolist()) <= {0, 1}
    assert int(ids.max()) < 10_000 and int(make_text_data(500, 300, 16, seed=1)[0].max()) < 300  # regression: ids < vocab
    lengths = (ids != 0).sum(1)
    assert lengths.min() >= 8                            # max_len // 4
    # padding is only at the tail: once a 0 appears, the rest of the row is 0
    first_pad = torch.where(ids == 0, torch.arange(32), 32).min(1).values
    assert torch.all(lengths == first_pad)


def test_dcn_shapes_and_label_rate() -> None:
    X, y = make_tabular_data(50_000, seed=0)
    assert X.shape == (50_000, 35)
    assert 0.05 < y.mean().item() < 0.25                 # imbalanced like "ordered = 1"
    assert DCNv2().cuda()(X[:16].cuda()).shape == (16,)


def test_sdpa_equals_textbook_attention() -> None:
    cfg = GPTConfig(vocab=50, seq=64, n_layer=2, n_head=4, d=64)
    torch.manual_seed(0)
    fast = MiniGPT(cfg, use_sdpa=True).cuda()
    slow = MiniGPT(cfg, use_sdpa=False).cuda()
    slow.load_state_dict(fast.state_dict(), strict=False)
    idx = torch.randint(0, 50, (3, 64), device="cuda")
    with torch.no_grad():
        assert torch.allclose(fast(idx, idx), slow(idx, idx), atol=1e-4)
        # regression: training passes non-contiguous slices of one (B, T+1) chunk
        chunk = torch.randint(0, 50, (3, 65), device="cuda")
        loss = fast(chunk[:, :-1], chunk[:, 1:])
        assert torch.isfinite(loss)
        # regression: with GPT-2 init the first loss is ~ln(vocab), not ~250
        assert abs(float(loss) - math.log(50)) < 0.5
