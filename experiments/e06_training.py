"""E06 - training-step optimization ladders for three models with three different bottlenecks.

  embedding  examples/torch_embeddings.ipynb classifier at realistic size (200k vocab, 128-dim, 64 tokens,
             batch 2048). Memory/gather-bound and, as written in the notebook, input-pipeline-bound.
  dcnv2      a DCNv2 ranker (3 cross layers + MLP 128-64)
             (35 features, batch 8192). Launch- and sync-bound: kernels are microseconds long.
  minigpt    nanoGPT shakespeare-char size transformer (6 x 384, context 256, batch 64).
             Compute-bound: GEMMs and attention.

Every variant trains the same number of steps from the same seed; we report step time, throughput,
peak memory, the final loss (so a speed-up that breaks training is visible), and from a short
profiler run: GPU kernels launched per step and GPU-busy % (kernel time / step time). GPU-busy %
far below 100 means the GPU is waiting for the CPU (Python, data loading, launches, syncs).

Run: python -m experiments.e06_training [embedding|dcnv2|minigpt|all]
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, Dataset

from pyperf.bench import device_info, is_gpu_row, peaks, results_dir, save, self_device_us, table
from pyperf.models import (DCNv2, EmbeddingBagClassifier, GPTConfig, MaskedMeanClassifier, MiniGPT, TritonBagClassifier,
                           make_char_data, make_tabular_data, make_text_data)

WARMUP, STEPS, PROFILE_STEPS = 8, 40, 3
# Bounded run-ahead: wait for the GPU every SYNC_EVERY steps. On ROCm 7.2 / V710 the MiniGPT fp32
# variants segfaulted (in libhsa-runtime64, from the autograd thread) once the CPU had queued ~25
# steps (tens of thousands of kernels) ahead of a slow GPU. Real training loops are bounded the same
# way by loss.item() logging. Measured cost on MiniGPT v0: 240 vs 235 ms/step, within noise.
SYNC_EVERY = 8


@dataclass
class Variant:
    name: str
    build: Callable[[], Callable[[], torch.Tensor]]   # returns a zero-arg train step that returns the loss
    items_per_step: int
    device: str = "cuda"
    setup: Callable[[], None] | None = None           # process-wide switches (BLAS library, TunableOp) ...
    teardown: Callable[[], None] | None = None        # ... undone after the variant so they do not leak


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _run_steps(step: Callable[[], torch.Tensor], n: int, device: str) -> list[torch.Tensor]:
    losses = []
    for i in range(n):
        losses.append(step())
        if (i + 1) % SYNC_EVERY == 0:
            _sync(device)
    return losses


def run_variant(workload: str, v: Variant, extra: Callable[[], dict] | None = None) -> dict:
    torch.manual_seed(0)
    if v.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    try:
        if v.setup:
            v.setup()
        step = v.build()
        losses = _run_steps(step, WARMUP, v.device)
        _sync(v.device)
        t0 = time.perf_counter()
        losses += _run_steps(step, STEPS, v.device)
        _sync(v.device)
        step_ms = (time.perf_counter() - t0) * 1e3 / STEPS
    except Exception as exc:
        if v.teardown:
            v.teardown()
        return {"workload": workload, "variant": v.name, "error": f"{type(exc).__name__}: {exc}"[:200]}
    row = {"workload": workload, "variant": v.name, "step_ms": step_ms,
           "items_per_s": v.items_per_step / (step_ms * 1e-3),
           "loss_end": float(torch.stack([torch.as_tensor(x).float().cpu() for x in losses[-5:]]).mean())}
    if v.device == "cuda":
        row["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1e6
        row.update(_gpu_activity(step, step_ms))
    if extra:
        row.update(extra())
    if v.teardown:
        v.teardown()
    print(f"  {v.name:<52} {step_ms:9.2f} ms/step  {row['items_per_s']:>12,.0f}/s  "
          f"busy={row.get('gpu_busy_pct', float('nan')):5.1f}%  kernels/step={row.get('kernels_per_step', 0):6.0f}  "
          f"loss={row['loss_end']:.4f}")
    return row


def _gpu_activity(step: Callable[[], torch.Tensor], step_ms: float) -> dict:
    """Kernel time and launches per step from a short profiler capture (outside the timed loop)."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(PROFILE_STEPS):
            step()
        torch.cuda.synchronize()
    gpu = [a for a in prof.key_averages() if is_gpu_row(a)]
    kernel_ms = sum(self_device_us(a) for a in gpu) / 1e3 / PROFILE_STEPS
    launches = sum(a.count for a in gpu) / PROFILE_STEPS
    top = sorted(gpu, key=lambda a: -self_device_us(a))[:3]
    return {"gpu_busy_pct": min(100.0, 100 * kernel_ms / step_ms), "kernels_per_step": launches,
            "kernel_ms_per_step": kernel_ms, "top_kernels": [a.key[:80] for a in top]}


def _reset_compile() -> None:
    torch._dynamo.reset()


# ------------------------------------------------------------------------------------------------
# 1. Bag-of-embeddings classifier (examples/torch_embeddings.ipynb)
# ------------------------------------------------------------------------------------------------
V, D, L, B_EMB, N_EMB = 200_000, 128, 64, 2048, 120_000


class _ListDataset(Dataset):
    """Exactly the notebook's pattern: samples are Python lists of token ids."""

    def __init__(self, samples: list[tuple[list[int], int]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[list[int], int]:
        return self.samples[i]


def _collate_with_padding(batch):
    seqs, labels = zip(*batch)
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s, dtype=torch.long) for s in seqs], batch_first=True)
    return ids, torch.tensor(labels, dtype=torch.long)


def embedding_variants() -> tuple[list[Variant], Callable[[torch.nn.Module], dict]]:
    ids_cpu, y_cpu = make_text_data(N_EMB, V, L, seed=0)
    ids_gpu, y_gpu = ids_cpu.cuda(), y_cpu.cuda()
    eval_ids, eval_y = (t.cuda() for t in make_text_data(8192, V, L, seed=1))
    state: dict = {}

    def gpu_batches() -> Callable[[], tuple[torch.Tensor, torch.Tensor]]:
        g = torch.Generator(device="cuda").manual_seed(0)

        def nxt():
            idx = torch.randint(0, N_EMB, (B_EMB,), device="cuda", generator=g)
            return ids_gpu[idx], y_gpu[idx]
        return nxt

    def make_step(model, opts, nxt, compile_model=False):
        state["model"] = model
        fwd = torch.compile(model) if compile_model else model

        def step():
            ids, y = nxt()
            loss = F.cross_entropy(fwd(ids), y)
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            for o in opts:
                o.step()
            return loss.detach()
        return step

    def v0():
        lengths = (ids_cpu != 0).sum(1).tolist()
        samples = [(row[:n], int(lbl)) for row, n, lbl in zip(ids_cpu.tolist(), lengths, y_cpu.tolist())]
        loader = DataLoader(_ListDataset(samples), batch_size=B_EMB, shuffle=True, collate_fn=_collate_with_padding)
        it = {"it": iter(loader)}
        model = MaskedMeanClassifier(V, D).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        state["model"] = model

        def step():
            try:
                ids, y = next(it["it"])
            except StopIteration:
                it["it"] = iter(loader)
                ids, y = next(it["it"])
            ids, y = ids.cuda(), y.cuda()
            opt.zero_grad()
            loss = F.cross_entropy(model(ids), y)
            loss.backward()
            opt.step()
            return loss.item()                  # notebook bookkeeping: a CPU<->GPU sync every step
        return step

    def v1():
        m = MaskedMeanClassifier(V, D).cuda()
        return make_step(m, [torch.optim.Adam(m.parameters(), lr=1e-2)], gpu_batches())

    def v2(fused: bool):
        def build():
            m = EmbeddingBagClassifier(V, D).cuda()
            return make_step(m, [torch.optim.Adam(m.parameters(), lr=1e-2, fused=fused)], gpu_batches())
        return build

    def v3():
        m = EmbeddingBagClassifier(V, D, sparse=True).cuda()
        opts = [torch.optim.SparseAdam(list(m.bag.parameters()), lr=1e-2),
                torch.optim.Adam(m.classifier.parameters(), lr=1e-2)]
        return make_step(m, opts, gpu_batches())

    def v4():
        m = TritonBagClassifier(V, D).cuda()
        return make_step(m, [torch.optim.Adam(m.parameters(), lr=1e-2, fused=True)], gpu_batches())

    def v5():
        _reset_compile()
        m = MaskedMeanClassifier(V, D).cuda()
        return make_step(m, [torch.optim.Adam(m.parameters(), lr=1e-2, fused=True)], gpu_batches(), compile_model=True)

    def accuracy() -> dict:
        with torch.no_grad():
            pred = state["model"](eval_ids).argmax(1)
        return {"eval_acc": float((pred == eval_y).float().mean())}

    return [
        Variant("v0 notebook: DataLoader+collate, Embedding+mask-mean, .item()", v0, B_EMB),
        Variant("v1 data on GPU, no per-step sync", v1, B_EMB),
        Variant("v2 nn.EmbeddingBag (fused gather+mean)", v2(False), B_EMB),
        Variant("v2f nn.EmbeddingBag + fused Adam", v2(True), B_EMB),
        Variant("v3 EmbeddingBag sparse grads + SparseAdam", v3, B_EMB),
        Variant("v4 Triton fused bag fwd/bwd + fused Adam", v4, B_EMB),
        Variant("v5 torch.compile(mask-mean model) + fused Adam", v5, B_EMB),
    ], lambda: accuracy()


# ------------------------------------------------------------------------------------------------
# 2. DCNv2 ranker
# ------------------------------------------------------------------------------------------------
N_TAB, B_TAB = 1_000_000, 8192


def dcn_variants() -> list[Variant]:
    X, y = make_tabular_data(N_TAB, seed=0)
    Xn = (X - X.mean(0, keepdim=True)) / X.std(0, keepdim=True).clamp_min(1e-6)
    pos_weight = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)])

    def cpu_style(device: str):
        """The original loop: data on the CPU, index a batch, (move it), one float(loss) per step."""
        def build():
            model = DCNv2().to(device)
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
            opt = torch.optim.Adam(model.parameters(), lr=3e-3)
            perm = torch.randperm(N_TAB, generator=torch.Generator().manual_seed(0))
            pos = {"s": 0}

            def step():
                s = pos["s"] % (N_TAB - B_TAB)
                pos["s"] += B_TAB
                idx = perm[s:s + B_TAB]
                xb, yb = Xn[idx].to(device), y[idx].to(device)
                loss = loss_fn(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                return float(loss.detach())     # as in dcn.py: total += float(loss.detach()) * len(idx)
            return step
        return build

    def gpu_style(amp=False, fused=False, compile_mode=None, batch=B_TAB):
        def build():
            if compile_mode:
                _reset_compile()
            Xg, yg = Xn.cuda(), y.cuda()
            model = DCNv2().cuda()
            fwd = torch.compile(model, mode=compile_mode) if compile_mode else model
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.cuda())
            opt = torch.optim.Adam(model.parameters(), lr=3e-3, fused=fused)
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            g = torch.Generator(device="cuda").manual_seed(0)

            def step():
                idx = torch.randint(0, N_TAB, (batch,), device="cuda", generator=g)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = loss_fn(fwd(Xg[idx]), yg[idx])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                return loss.detach()
            return step
        return build

    # The DCN's weight-gradient GEMMs are (35 x 8192) @ (8192 x 35): a tiny output and a long K. A
    # heuristic that picks one big output tile leaves almost the whole GPU idle (seen on rocBLAS).
    # Three BLAS-level fixes, each switched on only for its variant:
    blas_api = getattr(torch.backends.cuda, "preferred_blas_library", None)
    default_blas = str(blas_api()).split(".")[-1].lower() if blas_api else None
    tun = getattr(torch.cuda, "tunable", None)

    def use_lt():
        blas_api(backend="cublaslt")            # cuBLASLt on NVIDIA, hipBLASLt on AMD

    def restore_blas():
        blas_api(backend=default_blas)

    def tunable_on():
        tun.enable(True)
        tun.tuning_enable(True)
        tun.set_max_tuning_iterations(20)
        tun.set_filename(str(results_dir() / "e06_dcn_tunableop.csv"))

    def tunable_off():
        tun.enable(False)

    threads = os.cpu_count()
    blas_fixes = [
        Variant("v8 v4 + preferred_blas_library=cublaslt (hipBLASLt on AMD)", gpu_style(fused=True), B_TAB,
                setup=use_lt, teardown=restore_blas),
        Variant("v9 v4 + TunableOp (benchmark every BLAS solution per shape)", gpu_style(fused=True), B_TAB,
                setup=tunable_on, teardown=tunable_off),
        Variant("v10 v4 + torch.compile max-autotune (Triton GEMM templates)",
                gpu_style(fused=True, compile_mode="max-autotune-no-cudagraphs"), B_TAB),
    ] if blas_api and tun else []
    return [
        Variant(f"v0 original: CPU, {threads} threads", cpu_style("cpu"), B_TAB, device="cpu"),
        Variant("v1 naive GPU port: CPU data, .to(cuda) per batch, float(loss)", cpu_style("cuda"), B_TAB),
        Variant("v2 data resident on GPU, no per-step sync", gpu_style(), B_TAB),
        Variant("v3 v2 + AMP fp16 (GradScaler)", gpu_style(amp=True), B_TAB),
        Variant("v4 v2 + fused Adam", gpu_style(fused=True), B_TAB),
        Variant("v5 v4 + torch.compile", gpu_style(fused=True, compile_mode="default"), B_TAB),
        Variant("v6 v4 + torch.compile reduce-overhead (CUDA graphs)", gpu_style(fused=True, compile_mode="reduce-overhead"), B_TAB),
        Variant("v7 v6 with batch 65536", gpu_style(fused=True, compile_mode="reduce-overhead", batch=65536), 65536),
    ] + blas_fixes


# ------------------------------------------------------------------------------------------------
# 3. MiniGPT
# ------------------------------------------------------------------------------------------------
B_GPT = 64
_SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _text() -> str:
    cache = results_dir().parent / "tinyshakespeare.txt"
    if not cache.exists():
        try:
            cache.write_text(urllib.request.urlopen(_SHAKESPEARE, timeout=30).read().decode())
        except OSError:
            return "".join(chr(97 + (i * 7919) % 26) + (" " if i % 5 == 0 else "") for i in range(1_100_000))
    return cache.read_text()


def gpt_variants() -> tuple[list[Variant], dict]:
    data, vocab = make_char_data(_text())
    data = data.cuda()
    cfg = GPTConfig(vocab=vocab)
    info: dict = {}

    def build(sdpa: bool, amp: bool, fused: bool, compiled: bool):
        def b():
            if compiled:
                _reset_compile()
            model = MiniGPT(cfg, use_sdpa=sdpa).cuda()
            info["flops_per_token"] = model.flops_per_token()
            info["params_m"] = model.n_params() / 1e6
            fwd = torch.compile(model) if compiled else model
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=fused)
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            g = torch.Generator(device="cuda").manual_seed(0)

            def step():
                ix = torch.randint(0, len(data) - cfg.seq - 1, (B_GPT,), device="cuda", generator=g)
                offs = ix[:, None] + torch.arange(cfg.seq + 1, device="cuda")[None, :]
                chunk = data[offs]
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = fwd(chunk[:, :-1], chunk[:, 1:])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                return loss.detach()
            return step
        return b

    tokens = B_GPT * cfg.seq
    return [
        Variant("v0 fp32, textbook attention, AdamW", build(False, False, False, False), tokens),
        Variant("v1 + scaled_dot_product_attention", build(True, False, False, False), tokens),
        Variant("v2 + AMP fp16", build(True, True, False, False), tokens),
        Variant("v3 + fused AdamW", build(True, True, True, False), tokens),
        Variant("v4 + torch.compile", build(True, True, True, True), tokens),
    ], info


def _select(variants: list[Variant], only: list[str], skip: list[str]) -> list[Variant]:
    tag = lambda v: v.name.split()[0]           # "v10 v4 + ..." -> "v10"
    return [v for v in variants if (not only or tag(v) in only) and tag(v) not in skip]


def main() -> None:
    """python -m experiments.e06_training <embedding|dcnv2|minigpt|all> [--only v10,v11] [--skip v10]

    Each workload is saved as soon as it finishes (e06_training_<workload>[_<only>].json), so a crash in
    a later variant (seen: torch.compile max-autotune segfaulting on ROCm) cannot lose earlier results.
    run_all.sh runs risky variants in their own process with --only.
    """
    args = sys.argv[1:]
    which = args[0] if args and not args[0].startswith("--") else "all"
    only = args[args.index("--only") + 1].split(",") if "--only" in args else []
    skip = args[args.index("--skip") + 1].split(",") if "--skip" in args else []
    tag = args[args.index("--tag") + 1] if "--tag" in args else ""
    suffix = f"_{tag}" if tag else (f"_{'_'.join(only)}" if only else "")
    print(device_info())
    cols = ["variant", "step_ms", "items_per_s", "gpu_busy_pct", "kernels_per_step", "peak_mem_mb", "loss_end"]

    def finish(name: str, rows: list[dict]) -> None:
        print(table(rows, cols))
        save(f"e06_training_{name}{suffix}", {name: rows})

    if which in ("embedding", "all"):
        print("\n== embedding classifier ==")
        variants, acc = embedding_variants()
        finish("embedding", [run_variant("embedding", v, acc) for v in _select(variants, only, skip)])
    if which in ("dcnv2", "all"):
        print("\n== DCNv2 ranker ==")
        finish("dcnv2", [run_variant("dcnv2", v) for v in _select(dcn_variants(), only, skip)])
    if which in ("minigpt", "all"):
        print("\n== MiniGPT ==")
        variants, info = gpt_variants()
        rows = [run_variant("minigpt", v) for v in _select(variants, only, skip)]
        for r in rows:
            if "step_ms" in r:
                achieved = r["items_per_s"] * info["flops_per_token"] / 1e12
                r.update(tflops=achieved, mfu_pct_fp16_peak=100 * achieved / peaks()["fp16_tflops"], params_m=info["params_m"])
        finish("minigpt", rows)


if __name__ == "__main__":
    main()
