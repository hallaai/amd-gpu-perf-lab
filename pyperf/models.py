"""The three training workloads, chosen because each one is limited by something different:

1. Bag-of-embeddings text classifier - the model from examples/torch_embeddings.ipynb, scaled up to a
   realistic vocabulary. Memory-bound: gathers and scatters table rows, almost no math.
2. DCNv2 ranker - a deep & cross network for tabular ranking (3 cross layers + MLP 128-64).
   Tiny matrices (35 features), so each kernel finishes in microseconds and the
   step is dominated by launch overhead and CPU<->GPU synchronization.
3. MiniGPT - a nanoGPT-sized decoder (6 layers, 384 wide, 256 context). Compute-bound: GEMMs and
   attention, so tensor cores, mixed precision and fused attention matter.

Data is synthetic but shaped like the real thing (Zipf-distributed tokens, 35 standardized tabular
features with interactions, character-level text), so throughput numbers transfer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels.triton_embbag import embedding_bag_mean

# ------------------------------------------------------------------------------------------------
# 1. Bag-of-embeddings classifier
# ------------------------------------------------------------------------------------------------


def make_text_data(n: int, vocab: int, max_len: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids (n, max_len) right-padded with 0, and labels (n,).

    Background tokens follow a Zipf-like law (a few ids are extremely frequent, as in real text,
    which creates "hot rows" in the embedding table). 20% of positions carry a class-specific token
    (even id -> class 0, odd id -> class 1) so the task is learnable.
    """
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (n,), generator=g)
    lengths = torch.randint(max_len // 4, max_len + 1, (n,), generator=g)
    u = torch.rand(n, max_len, generator=g)
    background = ((vocab - 1) ** u).long().clamp(1, vocab - 1)           # log-uniform ~ Zipf(1)
    # Signal ids must stay < vocab: an out-of-range id reads past the embedding table, which on AMD
    # is a hardware memory exception that poisons every later GPU call in the process.
    n_signal = max(2, min(5000, (vocab - 2) // 2))
    signal = torch.randint(1, n_signal, (n, max_len), generator=g) * 2 + labels[:, None]
    use_signal = torch.rand(n, max_len, generator=g) < 0.2
    ids = torch.where(use_signal, signal, background)
    ids = torch.where(torch.arange(max_len)[None, :] < lengths[:, None], ids, torch.zeros_like(ids))
    return ids, labels


class MaskedMeanClassifier(nn.Module):
    """The notebook model with its padding fix (section 6: masked mean): nn.Embedding + masked mean."""

    def __init__(self, vocab: int, dim: int, classes: int = 2, sparse: bool = False) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim, padding_idx=0, sparse=sparse)
        self.classifier = nn.Linear(dim, classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(ids)                                  # (B, L, D) materialized
        mask = (ids != 0).unsqueeze(-1).to(emb.dtype)
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.classifier(pooled)


class EmbeddingBagClassifier(nn.Module):
    """Same math through nn.EmbeddingBag: one fused gather+mean kernel, padding excluded."""

    def __init__(self, vocab: int, dim: int, classes: int = 2, sparse: bool = False) -> None:
        super().__init__()
        self.bag = nn.EmbeddingBag(vocab, dim, mode="mean", padding_idx=0, sparse=sparse)
        self.classifier = nn.Linear(dim, classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.bag(ids))


class TritonBagClassifier(nn.Module):
    """Same math through our Triton kernel (pyperf/kernels/triton_embbag.py)."""

    def __init__(self, vocab: int, dim: int, classes: int = 2) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab, dim))
        with torch.no_grad():
            self.weight[0].zero_()
        self.classifier = nn.Linear(dim, classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.classifier(embedding_bag_mean(ids, self.weight, pad=0))


# ------------------------------------------------------------------------------------------------
# 2. DCNv2 ranker
# ------------------------------------------------------------------------------------------------
N_FEATURES = 35  # dense tabular features


def make_tabular_data(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardized features and ~12% positive labels driven by feature interactions (what the cross
    network is for: e.g. distance x dinner-time x cuisine affinity)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, N_FEATURES, generator=g)
    logit = (1.2 * X[:, 0] - 0.8 * X[:, 6] + 0.9 * X[:, 0] * X[:, 12] - 0.7 * X[:, 6] * X[:, 29]
             + 0.5 * X[:, 3] * X[:, 4] * X[:, 5] - 2.3)
    y = (torch.rand(n, generator=g) < torch.sigmoid(logit)).float()
    return X, y


class CrossNet(nn.Module):
    def __init__(self, dim: int, layers: int) -> None:
        super().__init__()
        self.w = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for lin in self.w:
            x = x0 * lin(x) + x          # DCNv2 cross layer: x0 * (W x + b) + x
        return x


class DCNv2(nn.Module):
    def __init__(self, in_dim: int = N_FEATURES, cross_layers: int = 3, deep: tuple[int, ...] = (128, 64)) -> None:
        super().__init__()
        self.cross = CrossNet(in_dim, cross_layers)
        layers, d = [], in_dim
        for h in deep:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.deep = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim + deep[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.cross(x), self.deep(x)], dim=-1)).squeeze(-1)


# ------------------------------------------------------------------------------------------------
# 3. MiniGPT (nanoGPT "shakespeare_char" size)
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GPTConfig:
    vocab: int = 65
    seq: int = 256
    n_layer: int = 6
    n_head: int = 6
    d: int = 384


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig, use_sdpa: bool) -> None:
        super().__init__()
        self.cfg, self.use_sdpa = cfg, use_sdpa
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d)
        self.proj = nn.Linear(cfg.d, cfg.d)
        self.register_buffer("causal", torch.tril(torch.ones(cfg.seq, cfg.seq, dtype=torch.bool)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H = self.cfg.n_head
        q, k, v = (t.view(B, T, H, C // H).transpose(1, 2) for t in self.qkv(x).split(C, dim=2))
        if self.use_sdpa:
            # One fused kernel (FlashAttention / memory-efficient attention): the (T x T) score
            # matrix lives only in on-chip memory, tile by tile.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Textbook attention: materializes B*H*T*T scores in DRAM, then softmax, then @ V.
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(C // H))
            att = att.masked_fill(~self.causal[:T, :T], float("-inf"))
            y = F.softmax(att, dim=-1) @ v
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, use_sdpa: bool) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d), nn.LayerNorm(cfg.d)
        self.attn = Attention(cfg, use_sdpa)
        self.mlp = nn.Sequential(nn.Linear(cfg.d, 4 * cfg.d), nn.GELU(approximate="tanh"), nn.Linear(4 * cfg.d, cfg.d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MiniGPT(nn.Module):
    def __init__(self, cfg: GPTConfig, use_sdpa: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d)
        self.pos = nn.Embedding(cfg.seq, cfg.d)
        self.blocks = nn.ModuleList([Block(cfg, use_sdpa) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d)
        self.head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        self.head.weight = self.tok.weight      # weight tying, as in GPT-2
        # GPT-2 init (std 0.02). PyTorch's default N(0, 1) embedding, tied to the output layer, gives
        # logits with std ~sqrt(d) = 20 and a first loss of ~250 instead of ln(vocab) = 4.2.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        # reshape, not view: targets is often a slice like chunk[:, 1:], which is not contiguous
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.pos.weight.numel()

    def flops_per_token(self) -> float:
        """Training FLOPs per token, as in the PaLM/nanoGPT MFU estimate: 6N (forward + backward
        through every weight) + 12*L*d*T for the attention score/value products."""
        c = self.cfg
        return 6 * self.n_params() + 12 * c.n_layer * c.d * c.seq


def make_char_data(text: str) -> tuple[torch.Tensor, int]:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long), len(chars)
