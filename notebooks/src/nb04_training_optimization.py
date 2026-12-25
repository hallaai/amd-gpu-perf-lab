NAME = "04_training_optimization"

CELLS = [
("md", r"""
# 04 · Optimizing real training loops on the V710

Three models with three different bottlenecks, each trained from the same seed for the same number of steps:

| Model | Origin | Size | Bottleneck we found |
|---|---|---|---|
| **Embedding classifier** | `examples/torch_embeddings.ipynb` (scaled to a realistic size) | 200k x 128 table, 64 tokens, batch 2048 | input pipeline, then **optimizer memory traffic** |
| **DCNv2 ranker** | a tabular ranking model (35 features) | 3 cross layers + MLP 128-64, batch 8192 | tiny kernels: **launch/sync**, then **badly-chosen BLAS kernels** |
| **MiniGPT** | nanoGPT "shakespeare-char" size | 6 layers x 384, context 256, batch 64 | **compute**: GEMMs and attention |

Method for every rung: **evidence** (profiler: GPU-busy %, kernels/step, top kernels) → **fix** →
**what changed** (Python/data code, library, framework flag, or kernel) → **result**, with the final loss
reported so that a "speed-up" that breaks training is visible.

**GPU busy %** = kernel time / step time (from a short torch.profiler capture). Below 100% means the GPU
waits for the CPU (Python, data loading, launches, `.item()` syncs).
"""),
("code", r"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path.cwd().parent))
import pandas as pd, matplotlib.pyplot as plt
import nbplot as nb
pd.set_option("display.max_colwidth", 70)
TAG = "hip_v710" if "hip_v710" in nb.tags() else nb.tags()[0]

def rows(name: str, key: str) -> pd.DataFrame:
    d = nb.load(name, TAG) or {}
    return pd.DataFrame(d.get(key, []))

def ladder_with_table(df: pd.DataFrame, title: str, unit: str = "ms / step"):
    df = df.copy(); df["short"] = df.variant.str.slice(0, 58)
    nb.ladder(df, "short", "step_ms", title, f"{unit} (lower is better)", best="min", fmt="{:.2f}")
    plt.show()
    cols = [c for c in ["variant", "step_ms", "items_per_s", "gpu_busy_pct", "kernels_per_step", "peak_mem_mb", "loss_end", "eval_acc",
                        "mfu_pct_fp16_peak"] if c in df]
    display(df[cols].round(3))

emb = rows("e06_training_embedding", "embedding")
dcn = pd.concat([rows("e06_training_dcnv2", "dcnv2"), rows("e06_training_dcnv2_v10", "dcnv2")], ignore_index=True)
gpt = rows("e06_training_minigpt", "minigpt")
gpt_ao = rows("e06_training_minigpt_aotriton", "minigpt")
print(TAG, "| rows:", len(emb), len(dcn), len(gpt), len(gpt_ao))
"""),
("md", r"""
### Two words behind most of the wins: synchronisation and Adam

**Synchronisation.** The CPU stops and waits until the GPU has finished everything queued so far. It is
needed to get a value into Python (`loss.item()`, `.cpu()`, printing), to time honestly, and to cap how far
the CPU runs ahead (the MiniGPT crash in section 4). Explicit: `torch.cuda.synchronize()`; implicit: inside
`.item()`, `.cpu()` and any copy to the host. The cost: the queue drains and the GPU idles until the CPU
launches the next kernel. Do not sync every step without a reason.

**Adam.** An optimizer is the rule that updates weights from gradients. SGD: `w -= lr * grad`. Adam keeps two
extra numbers per parameter: a running mean of the gradient (momentum) and of its square (a per-parameter step
size); AdamW adds decoupled weight decay. For performance: every step reads and writes four model-sized arrays
(weights, gradients, two moments) with almost no math, so it is **memory-bound**. Plain Adam does this in several
kernels; `fused=True` does it in one pass.

**Using a compiler on a training loop:** `model = torch.compile(model)` (or compile the step function); keep the
optimizer separate with `fused=True`; never time the first step (it compiles); check in the profiler which
kernels actually ran.
"""),
("code", r"""
# DIAGRAM (drawn locally, no GPU needed): why .item() every step left the GPU idle (schematic)
import matplotlib.pyplot as plt, nbdiag_sw
nbdiag_sw.cpu_gpu_timeline(); plt.show()
"""),
("md", r"""
## 1. Embedding classifier (your notebook's model)

The model: `nn.Embedding(200k, 128)` → masked mean over the 64 tokens → `nn.Linear(128, 2)`. Tiny
compute, but a 102 MB embedding table that Adam has to update every step.
"""),
("code", r"""
if len(emb):
    ladder_with_table(emb, "Embedding classifier: ms per training step (batch 2048)")
"""),
("md", r"""
| Rung | Problem (evidence) | Fix | What changed |
|---|---|---|---|
| v0 → v1 | **GPU busy 69%**: the GPU waits for the CPU. The notebook's loop builds every batch in Python (`DataLoader` + `collate_fn` with `pad_sequence` over lists), copies it with `.cuda()`, and calls `loss.item()` (a sync) every step | keep the whole dataset as one tensor **on the GPU**, sample indices there, return `loss.detach()` and read it rarely | **Python/data code**: 22.5 → 9.7 ms (2.3x), busy → 100% |
| v1 → v2 | `Embedding` materializes a (2048, 64, 128) tensor, then mask, multiply, sum, divide = several kernels and DRAM round trips | `nn.EmbeddingBag(mode="mean", padding_idx=0)`: one gather-and-reduce kernel | **library op** (same math): 9.7 → 8.0 ms |
| v2 → v2f | the top kernel is now `Optimizer.step#Adam.step`: Adam reads/writes param, grad, exp_avg, exp_avg_sq for **25.6 M parameters** (read 4 + write 3 fp32 tensors of 102 MB ≈ 0.7 GB per step ≈ 2 ms at DRAM speed) in several multi-tensor passes | `torch.optim.Adam(..., fused=True)`: one fused kernel per parameter group | **framework flag**: 8.0 → 4.6 ms (1.7x). The biggest single win was in the optimizer, not the model |
| v3 (tried) | 2048 x 64 ids touch only ~1% of the rows, so why update all? | `sparse=True` + `SparseAdam` | **slower** (7.3 ms): the sparse gradient needs sort/coalesce kernels (`coalesceValuesKernel` in the top kernels), and the loss changed (0.096 vs 0.079) because SparseAdam updates moments only for touched rows. Rejected |
| v4 | gather + mean + backward scatter still separate | **our Triton kernel** (`pyperf/kernels/triton_embbag.py`): forward = one program per bag, backward = `tl.atomic_add` of grad/len into the rows | **new kernel**: 3.5 ms, 21 kernels/step |
| v5 | — | `torch.compile` on the *original* masked-mean model + fused Adam | **compiler**: 3.25 ms, Inductor generated the same fusion automatically |

**Total: 22.5 → 3.25 ms per step (6.9x), same final loss, same accuracy (0.964).**

The code change that mattered most (v0 → v1) is not a GPU kernel at all:
```python
# before (notebook)                                   # after
for ids, y in DataLoader(ds, collate_fn=pad_collate):  idx = torch.randint(0, N, (B,), device="cuda")
    ids, y = ids.cuda(), y.cuda()                      ids, y = ids_gpu[idx], y_gpu[idx]     # data lives on the GPU
    loss = F.cross_entropy(model(ids), y)              loss = F.cross_entropy(model(ids), y)
    ...; total += loss.item()   # sync every step      ...; losses.append(loss.detach())     # sync only when logging
```

## 2. DCNv2 ranker

The model: 35 numeric features → 3 cross layers `x0 * (W x + b) + x` (35x35 weights) ‖ MLP 35→128→64 →
one logit. ~12 k parameters: every kernel is microseconds long.
"""),
("code", r"""
if len(dcn):
    ladder_with_table(dcn, "DCNv2: ms per training step (batch 8192; v7 uses batch 65536, see items/s)")
    d = dcn.copy(); d["short"] = d.variant.str.slice(0, 40)
    nb.ladder(d, "short", "items_per_s", "DCNv2 throughput (samples per second)", "samples/s (higher is better)", fmt="{:,.0f}")
    plt.show()
"""),
("md", r"""
| Rung | Problem (evidence) | Fix | What changed |
|---|---|---|---|
| v0 | the original trains on the CPU (24 threads): 10.1 ms/step | move to the GPU | device |
| v1 | **GPU busy 85%** after a naive port: each step indexes a CPU tensor, copies it (`.to("cuda")`), and `float(loss)` syncs | data resident on the GPU, no per-step sync | **Python/data code**: 3.9 → 3.7 ms, busy 100% |
| v2 → v4 | 156 kernels per step for 12 k parameters; Adam alone launches dozens | fused Adam | **framework flag**: 74 kernels/step, 3.4 ms |
| v5, v6 | try to remove launch overhead: `torch.compile`, and `mode="reduce-overhead"` (= CUDA/HIP graphs: the whole step replayed as one graph launch) | | **compiler**: only 3.1-3.2 ms. Busy was already ~94%, so launches were *not* the main cost. The kernels themselves were slow |
| v7 | bigger batch to amortize launches | batch 65536 | same samples/s: no gain, which again says the time is inside the kernels |
| **evidence** | top kernels in v4 are `Cijk_..._SB_MT64x128x8`: the **weight-gradient GEMMs** of the 35x35 layers are `(35 x 8192) @ (8192 x 35)`: a 35x35 output with K = 8192. rocBLAS's heuristic gave them a 64x128 macro tile = **one workgroup on a 54-CU GPU**, with no split-K (notebook 02, section 3) | | the diagnosis came from reading kernel names |
| v3 | fp16 GEMMs pick different (smaller, matrix-core) kernels | AMP fp16 + GradScaler | **precision flag**: 1.96 ms |
| v8 | | `preferred_blas_library("cublaslt")` → hipBLASLt | **library choice**: 2.33 ms |
| v9 | | **TunableOp**: benchmark every rocBLAS/hipBLASLt solution per GEMM shape | **library algorithm**: 1.86 ms, fp32 kept |
| v10 | | `torch.compile(mode="max-autotune-no-cudagraphs")`: Triton GEMM templates with fused pointwise ops (`triton_tem_fused_mm_mul_...`) | **generated kernels**: **1.17 ms** |

**Total: 3.9 ms (naive GPU) → 1.17 ms (3.3x); 8.7x faster than the CPU original; loss unchanged (0.852).**
The key point: *the profile said "GPU busy 94%", so the usual launch-overhead fixes (graphs, bigger
batches) could not help. The kernel names showed a GEMM shape the library handled badly. Fixing the
kernel choice was the real fix.*

`max-autotune` itself segfaulted once on ROCm. It now runs in its own process (`--only v10`), and the
harness saves each workload's results as soon as it finishes.

## 3. MiniGPT (compute-bound)
"""),
("code", r"""
if len(gpt):
    ladder_with_table(gpt, "MiniGPT: ms per training step (64 x 256 tokens), default ROCm settings")
if len(gpt) and len(gpt_ao):
    m = gpt[["variant", "step_ms"]].merge(gpt_ao[["variant", "step_ms"]], on="variant", suffixes=("_default", "_aotriton"))
    m["short"] = m.variant.str.slice(0, 34)
    nb.grouped(m, "short", ["step_ms_default", "step_ms_aotriton"], ["default", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1"],
               "MiniGPT: the same variants with AMD's fused attention kernels enabled", "ms / step (lower is better)",
               colors=[nb.BLUE, nb.AQUA], fmt="{:.0f}")
    plt.show(); display(m.drop(columns="short").round(1))
    display(gpt_ao[["variant", "step_ms", "mfu_pct_fp16_peak", "top_kernels"]].round(1))
"""),
("md", r"""
| Rung | Problem (evidence) | Fix | What changed |
|---|---|---|---|
| v0 | fp32 + textbook attention (`softmax(QK^T/√d) V` as separate ops). Top kernels: fp32 Tensile GEMMs (`SB`, no matrix cores) | | 238 ms/step, MFU 9% |
| v1 | `F.scaled_dot_product_attention` should pick a fused (flash / memory-efficient) kernel… | SDPA | **no change** (235 ms): on RDNA3 PyTorch warns *"Mem Efficient attention on Current AMD GPU is still experimental"* and falls back to the **math** path, the same ops as v0 |
| v2 | fp32 GEMMs | AMP fp16 | **precision**: 125 ms (1.9x) |
| v3 | Adam multi-tensor passes | fused AdamW | 123 ms (small: the optimizer is a small share in a compute-bound model) |
| v4 | many small pointwise kernels (LayerNorm, GELU, residual adds, softmax pieces) | `torch.compile` | **compiler**: 80 ms |
| **AOTriton** | attention still unfused | start the process with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`: SDPA then uses AMD's **AOTriton** kernels (ahead-of-time compiled Triton flash attention). `attn_fwd` / `bwd_kernel_fuse` appear in the top kernels | **library kernel**: v2 125 → 72 ms, v3 → **70 ms (30% MFU)** |
| v4 + AOTriton | compile did *not* help on top of AOTriton (81 vs 70 ms) | | the top kernels show fp32 `SB` GEMMs again: under `torch.compile` the attention went through the decomposed math path instead of AOTriton. **Always check that the compiler kept the fused kernel** |

**Total: 238 → 70 ms per step (3.4x), identical loss curve (3.3212 for every variant).**

The flag is read once, when the process starts, so it must be in the environment before `import torch`
(`run_all.sh` runs that variant in a separate process). On MI300X (CDNA3) the flash-attention kernels are
enabled by default; the flag exists because RDNA3 support is still marked experimental.

**MFU** (model FLOPs utilization) = `6·N_params + 12·L·d·T` FLOPs per token (the nanoGPT/PaLM estimate)
× tokens/s ÷ the 55 TFLOP/s fp16 peak. 30% is a reasonable number for a 10 M-parameter model on one GPU. Large-model training runs commonly
report 35-50%, because their GEMMs are big enough to keep the matrix cores busy.

## 4. A real bug found while running this: the CPU ran too far ahead

The MiniGPT fp32 variants **segfaulted** (in `libhsa-runtime64.so`, from PyTorch's autograd thread) after
~25 steps. How it was isolated:

| Experiment | Result |
|---|---|
| one forward + backward | OK |
| 12 steps with `torch.cuda.synchronize()` after each | OK |
| 20 steps, no sync | OK |
| 30-45 steps, no sync | **segfault** |
| 45 steps, sync every 8 | OK, 240 vs 235 ms/step (within noise) |
| AMP variant (2x faster GPU), 45 steps, no sync | OK |

So the crash depends on **how far the CPU's queue gets ahead of a slow GPU** (tens of thousands of queued
kernels), not on the model. That points at the ROCm runtime, not at our code. The fix in
`experiments/e06_training.py` is a **bounded run-ahead**: `torch.cuda.synchronize()` every 8 steps
(`SYNC_EVERY`). Real training loops get the same bound from `loss.item()` logging. It costs nothing when
the GPU is the bottleneck. A next step would be a minimal reproducer for a ROCm issue report.

## 5. What generalizes

1. **Measure where the time goes before optimizing.** GPU-busy % separates "the GPU waits" (fix the
   Python/data side, syncs, launches) from "the kernels are slow" (fix precision, library choice, fusion).
2. **Read kernel names.** `SB` = fp32 without matrix cores, `MT64x128` on a 35x35 output = one workgroup,
   `attn_fwd` present or not = fused attention on or off.
3. **The biggest win was often not a new kernel**: data placement (6.9x path for the embedding model began
   with 2.3x from moving data), a fused optimizer, a BLAS algorithm choice, an environment flag.
4. **Writing a kernel** (Triton bag, 3.5 ms) and **asking the compiler** (`torch.compile`, 3.25 ms) gave
   about the same result for fusion. Write your own when the compiler cannot express it (custom atomics,
   quantization schemes, new attention variants), and check that the compiler did what you think.
5. **Keep the loss in the table.** SparseAdam changed it, every other rung kept it identical.
"""),
("md", r"""
**How to switch AOTriton on.** The environment variable is read once, when `torch` is imported, so set it
before the import (in the shell, or at the very top of the script):

```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python train.py
```
```python
import os
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
import torch
```

Call attention through `torch.nn.functional.scaled_dot_product_attention`, and confirm it worked:
`attn_fwd` / `bwd_kernel_fuse` must appear in the profiler's top kernels. On MI300X fused attention is on by
default; the flag is only needed on RDNA3.
"""),
]
