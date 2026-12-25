"""Architecture diagrams: the ROCm stack, how threads map onto the GPU, CU anatomy, memory hierarchy,
MI300X chiplets, coalescing, wave32/wave64 masks and GEMM tiling.

Each function draws one figure and returns it; numbers on the figures are the spec / rocminfo values
quoted in notebook 01 (V710 = RDNA3 gfx1101, MI300X = CDNA3 gfx942).
"""
from __future__ import annotations

from nbdiag import (AQUA, BLUE, BLUE_DARK, GREY, ORANGE, RED, TEXT, TEXT_2, YELLOW, arrow, box, canvas,
                    cell, label, tint, title)


def rocm_stack():
    """Software stack bottom to top, with the three ways code reaches the GPU."""
    fig, ax = canvas(11, 66)
    title(ax, "ROCm stack: how your code reaches the GPU",
          "three entry points; Triton bypasses hipcc and the libraries, PyTorch calls the libraries for GEMMs")
    rows = [  # (y, layer name)
        (56, "your code"), (44, "libraries"), (31, "compiler"), (19, "runtime"), (10, "kernel driver"), (1, "hardware")]
    for y, name in rows:
        label(ax, 0.5, y + 4, name, fs=9, weight="bold", color=TEXT_2)
    # entry points
    box(ax, 14, 56, 24, 8, "PyTorch (ROCm build)\ntorch.cuda = 'the GPU'", BLUE)
    box(ax, 42, 56, 24, 8, "Triton (AMD backend)\nalso: torch.compile output", AQUA)
    box(ax, 70, 56, 29, 8, "HIP C++ kernels\n(labs/*.cu via gpu_compat.h)", ORANGE)
    # libraries
    box(ax, 14, 44, 24, 8, "rocBLAS (Tensile) · hipBLASLt\nMIOpen · RCCL · CK · AOTriton", BLUE)
    box(ax, 70, 44, 29, 8, "hipCUB / rocPRIM\n(header-only, compiled with you)", ORANGE)
    # compiler
    box(ax, 14, 31, 85, 9, "", GREY, fill=tint(GREY, 0.9))
    box(ax, 16, 32.5, 22, 6, "hipcc / amdclang++", GREY)
    box(ax, 45, 32.5, 22, 6, "LLVM AMDGPU backend", GREY)
    box(ax, 74, 32.5, 23, 6, "AMDGCN ISA (.hsaco)\n--offload-arch=gfx1101", GREY, fs=8)
    arrow(ax, 38, 35.5, 45, 35.5)
    arrow(ax, 67, 35.5, 74, 35.5)
    # runtime, driver, hw
    box(ax, 14, 19, 26, 7, "HIP runtime", YELLOW)
    box(ax, 44, 19, 26, 7, "ROCr (HSA runtime)", YELLOW)
    box(ax, 74, 19, 25, 7, "KFD  /dev/kfd", YELLOW)
    arrow(ax, 40, 22.5, 44, 22.5)
    arrow(ax, 70, 22.5, 74, 22.5)
    box(ax, 14, 10, 85, 6, "amdgpu kernel module  (needs firmware from linux-firmware: gc_11_0_3 on the V710)", GREY)
    box(ax, 14, 1, 85, 6, "GPU: Radeon PRO V710 (RDNA3, 54 CU, wave32)   ·   Instinct MI300X (CDNA3, 304 CU, wave64)",
        BLUE_DARK, fill=tint(BLUE_DARK, 0.85), weight="bold")
    # paths
    arrow(ax, 26, 56, 26, 52, color=BLUE, text="GEMM, conv,\nattention", fs=7, text_offset=(7, 0))
    arrow(ax, 26, 44, 26, 40, color=BLUE, text="prebuilt kernels", fs=7, text_offset=(8, 0))
    arrow(ax, 54, 56, 54, 40, color=AQUA, lw=1.8, text="JIT: Python → LLVM\n(no hipcc, no BLAS)", fs=7.5)
    arrow(ax, 84, 56, 84, 52, color=ORANGE)
    arrow(ax, 77, 44, 27, 40, color=ORANGE, rad=0.0, text="hipcc", fs=7.5)
    arrow(ax, 56, 31, 56, 26, color=TEXT_2, text="load code object, launch", fs=7.5, text_offset=(12, 0))
    arrow(ax, 56, 19, 56, 16, color=TEXT_2)
    arrow(ax, 56, 10, 56, 7, color=TEXT_2)
    return fig


def execution_hierarchy(n_cu: int = 54, wave: int = 32):
    """thread -> wavefront -> workgroup -> grid -> dispatched onto compute units."""
    fig, ax = canvas(12, 52)
    title(ax, f"Execution hierarchy on the V710: thread → wave ({wave}) → workgroup → grid → {n_cu} CUs",
          "you choose the grid and block size; the hardware schedules waves; MI300X: wave64 and 304 CUs")
    # thread
    box(ax, 1, 34, 9, 9, "thread\n(lane)\nVGPRs", ORANGE, fs=8)
    # wave: 32 lanes
    x0, y0 = 14, 36
    for i in range(32):
        cell(ax, x0 + i * 0.55, y0, 0.55, 4, ORANGE if i == 0 else tint(ORANGE, 0.55))
    label(ax, x0, y0 + 6, f"wavefront = {wave} lanes, one instruction at a time", fs=8)
    label(ax, x0, y0 - 2, "shares SGPRs + EXEC mask", fs=7.5)
    arrow(ax, 10, 38.5, 13.5, 38.5)
    # workgroup: 8 waves + LDS
    gx, gy = 37, 27
    box(ax, gx, gy, 24, 20, "", BLUE, fill=tint(BLUE, 0.9))
    label(ax, gx + 1, gy + 18, "workgroup = 256 threads = 8 waves", fs=8, color=TEXT)
    for w in range(8):
        for i in range(32):
            cell(ax, gx + 1.5 + i * 0.6, gy + 14.5 - w * 1.45, 0.6, 1.2,
                 tint(ORANGE, 0.55) if w else (ORANGE if i == 0 else tint(ORANGE, 0.55)), lw=0.2)
    box(ax, gx + 1.5, gy + 1, 21, 3, "LDS (≤ 64 KB) + barrier", BLUE, fs=8)
    arrow(ax, 32, 38.5, 37, 38.5)
    # grid
    hx, hy = 66, 27
    box(ax, hx, hy, 33, 20, "", GREY, fill=tint(GREY, 0.92))
    label(ax, hx + 1, hy + 18, "grid: e.g. k3 GEMM = 128×128 = 16 384 workgroups", fs=8, color=TEXT)
    for r in range(6):
        for c in range(14):
            cell(ax, hx + 1.5 + c * 2.2, hy + 1.5 + r * 2.5, 2.0, 2.2, BLUE if (r, c) == (0, 7) else tint(BLUE, 0.6), lw=0.3)
    arrow(ax, 61, 38.5, 66, 38.5)
    # CUs
    label(ax, 1, 22, f"dispatcher hands workgroups to the {n_cu} compute units; several resident per CU, "
          "the rest wait in a queue", fs=8.5, color=TEXT)
    cols = 27
    for i in range(n_cu):
        r, c = divmod(i, cols)
        x, y = 1 + c * 3.6, 12 - r * 6
        box(ax, x, y, 3.2, 5, f"{i}", BLUE, fs=6, round_=False, lw=0.6, fill=BLUE if i == 7 else tint(BLUE, 0.7))
    label(ax, 1, 3.5, "2 CUs = 1 WGP on RDNA → HIP multiProcessorCount reports 27 (WGPs), rocminfo reports 54 CUs",
          fs=8, color=TEXT_2)
    arrow(ax, hx + 1.5 + 7 * 2.2 + 1, hy + 1.5, 1 + 7 * 3.6 + 1.6, 17.2, color=BLUE, text="one workgroup → one CU", fs=7.5)
    return fig


def cu_anatomy():
    """Simplified compute unit: RDNA3 (V710) vs CDNA3 (MI300X)."""
    fig, ax = canvas(12, 50)
    title(ax, "Inside one compute unit (simplified): RDNA3 (V710) vs CDNA3 (MI300X)",
          "same programming model; different SIMD width, register file, matrix units and memory")

    def cu(x0, name, simds, simd_label, vgpr, matrix, lds, wave, color):
        box(ax, x0, 2, 47, 41, "", color, fill=tint(color, 0.93), lw=1.5)
        label(ax, x0 + 1.5, 40.5, name, fs=10, weight="bold", color=TEXT)
        w = (44 - (simds - 1) * 1.5) / simds
        for s in range(simds):
            sx = x0 + 1.5 + s * (w + 1.5)
            box(ax, sx, 18, w, 19, "", color, fill=tint(color, 0.8))
            label(ax, sx + w / 2, 34.5, f"{simd_label} {s}", fs=8, ha="center", color=TEXT)
            box(ax, sx + 0.8, 25, w - 1.6, 7, f"VGPR file\n{vgpr}", color, fs=7, fill="white")
            box(ax, sx + 0.8, 19, w - 1.6, 5, matrix, ORANGE, fs=7)
        box(ax, x0 + 1.5, 12, 21, 5, "scalar unit + SGPRs", GREY, fs=8)
        box(ax, x0 + 24, 12, 21.5, 5, "instruction cache /\nscheduler", GREY, fs=7.5)
        box(ax, x0 + 1.5, 4, 21, 6.5, lds, AQUA, fs=8)
        box(ax, x0 + 24, 4, 21.5, 6.5, "L1 / vector cache\n→ L2 → Infinity Cache", YELLOW, fs=8)
        label(ax, x0 + 1.5, 0.5, wave, fs=8, color=TEXT_2, va="bottom")

    cu(1, "RDNA3 CU (Radeon PRO V710, gfx1101)", 2, "SIMD32", "1536 VGPR slots / lane\n≤16 waves per SIMD",
       "WMMA (fp16/bf16)\nvia the SIMD", "LDS: 64 KB per\nworkgroup (shared in WGP)",
       "wave32 native (wave64 opt.) · dual-issue FP32 (v_dual_fmac)", BLUE)
    cu(52, "CDNA3 CU (Instinct MI300X, gfx942)", 4, "SIMD", "512 VGPR+AGPR\nper lane · ≤8 waves",
       "MFMA core\n(fp16/bf16/fp8)", "LDS: 64 KB per CU", "wave64 always · no graphics hardware · HBM3",
       BLUE_DARK)
    return fig


def memory_hierarchy():
    """Pyramid of memory levels with capacities for V710 and MI300X."""
    fig, ax = canvas(12, 58)
    title(ax, "Memory hierarchy: each level is bigger and roughly an order of magnitude slower",
          "optimization = keep data as high in this pyramid as possible (reuse in registers / LDS / cache)")
    levels = [  # (name, V710, MI300X, colour)
        ("registers (VGPR / SGPR / AGPR)", "per lane, ~1 cycle", "AGPRs feed MFMA", ORANGE),
        ("LDS (shared memory)", "64 KB per workgroup", "64 KB per CU", AQUA),
        ("L1 / vector cache", "per CU", "per CU", AQUA),
        ("L2", "4 MB", "4 MB per XCD (×8)", YELLOW),
        ("Infinity Cache (MALL)", "54 MB", "256 MB", YELLOW),
        ("DRAM", "28 GB GDDR6 · 448 GB/s", "192 GB HBM3 · 5.3 TB/s", BLUE),
    ]
    n = len(levels)
    for i, (name, v, m, c) in enumerate(levels):
        y = 46 - i * 8
        half = 10 + i * 4.4         # pyramid: wider = bigger
        box(ax, 33 - half, y, 2 * half, 6.5, name, c, fs=8.5, weight="bold")
        label(ax, 72, y + 3.25, v, fs=8.5, color=TEXT)
        label(ax, 87, y + 3.25, m, fs=8.5, color=TEXT)
    label(ax, 72, 55, "V710", fs=9, weight="bold", color=BLUE)
    label(ax, 87, 55, "MI300X", fs=9, weight="bold", color=BLUE_DARK)
    arrow(ax, 68, 50, 68, 4, color=TEXT_2, text="bigger,\nslower", fs=7.5)
    label(ax, 0, 1, "Measured consequence: a 64 MB cache flush was smaller than 54 MB Infinity Cache + write-back, "
          "so a GEMV 'beat' DRAM → flush with ≥ 512 MB, by reading.", fs=8, color=TEXT_2)
    return fig


def mi300x_chiplets():
    """MI300X: 8 XCDs with private L2, shared Infinity Cache, HBM stacks, round-robin dispatch."""
    fig, ax = canvas(12, 50)
    title(ax, "MI300X chiplets: 8 XCDs × 38 CUs, each with its own L2; Infinity Cache and HBM are shared",
          "workgroups are dealt round-robin to XCDs, so neighbouring tiles do NOT share an L2")
    for i in range(8):
        r, c = divmod(i, 4)
        x, y = 8 + c * 21.5, 27 - r * 14
        box(ax, x, y, 19, 12, "", BLUE_DARK, fill=tint(BLUE_DARK, 0.88))
        label(ax, x + 1, y + 10.5, f"XCD {i}", fs=8.5, weight="bold", color=TEXT)
        for k in range(38):
            rr, cc = divmod(k, 13)
            cell(ax, x + 1 + cc * 1.3, y + 4.5 + rr * 1.6, 1.2, 1.4, tint(BLUE, 0.35), lw=0.2)
        box(ax, x + 1, y + 0.8, 17, 3, "L2 4 MB", YELLOW, fs=7.5)
    box(ax, 8, 6, 84, 5, "Infinity Fabric + Infinity Cache 256 MB (shared by all XCDs)", YELLOW, fs=9)
    for k in range(8):
        box(ax, 8 + k * 10.6, 0.5, 9.5, 4, f"HBM3 {k}", BLUE, fs=7.5)
    # dispatch
    label(ax, 1, 46.5, "workgroup id:", fs=8, color=TEXT)
    for wg in range(8):
        x = 14 + wg * 5
        box(ax, x, 45, 4, 3, f"{wg}", ORANGE, fs=7.5, round_=False)
    label(ax, 56, 46.5, "→ WG i runs on XCD (i mod 8): remap tile order for L2 locality", fs=8, color=TEXT_2)
    return fig


def coalescing():
    """Coalesced vs uncoalesced loads: 16 lanes vs eight 32-byte sectors (8 floats each)."""
    fig, ax = canvas(12, 46)
    title(ax, "Coalescing: neighbouring lanes should touch neighbouring bytes",
          "lab 01 on the V710: coalesced copy 373 GB/s, column-wise (uncoalesced) 96 GB/s, ~11× more L2 requests")
    lanes, sec_w, el_w = 16, 12.0, 1.5

    def row(y, mapping, name, verdict, color):
        label(ax, 0.5, y + 19, name, fs=9, weight="bold", color=TEXT)
        label(ax, 99.5, y + 19, verdict, fs=8.5, color=color, ha="right")
        for l in range(lanes):
            box(ax, 2 + l * 6.0, y + 12, 5.4, 4, f"lane {l}", ORANGE, fs=6.5, round_=False, lw=0.6)
        for s in range(8):
            used = sorted(e for l in range(lanes) for (ss, e) in [mapping(l)] if ss == s)
            for e in range(8):
                cell(ax, 2 + s * sec_w + e * el_w, y + 1, el_w, 3.5, color if e in used else tint(GREY, 0.75), lw=0.4)
            label(ax, 2 + s * sec_w + 6, y - 1, f"32-byte sector {s}", fs=6.5, ha="center")
        for l in range(lanes):
            s, e = mapping(l)
            arrow(ax, 2 + l * 6.0 + 2.7, y + 12, 2 + s * sec_w + e * el_w + el_w / 2, y + 4.7,
                  color=color, lw=0.7, style="-")

    row(25, lambda l: (l // 8, l % 8), "coalesced: lane i reads float i",
        "16 floats in 2 full sectors → 2 memory requests", BLUE)
    row(3, lambda l: (l % 8, l // 8), "uncoalesced: lanes 32 KB apart (column walk)",
        "every sector fetched for 1-2 useful floats → 8+ requests", RED)
    return fig


def wave_masks():
    """Why porting breaks: 64-bit ballot stored in 32 bits; shfl_down(…, 32) on a 32-wide wave."""
    fig, ax = canvas(12, 40)
    title(ax, "Wave32 vs wave64 porting bugs (lab 06, both reproduced on the V710)",
          "rule: never hard-code 32 or 64; use warpSize in the kernel, unsigned long long + __popcll for masks")
    label(ax, 0.5, 35, "1) __ballot(pred) on wave64 returns 64 bits; CUDA code keeps it in a 32-bit unsigned",
          fs=9, color=TEXT, weight="bold")
    for i in range(64):
        lost = i >= 32
        cell(ax, 2 + i * 1.45, 28, 1.45, 4, tint(RED, 0.55) if lost else BLUE, lw=0.4)
    label(ax, 2, 26.3, "lanes 0-31: kept", fs=8, color=BLUE)
    label(ax, 49, 26.3, "lanes 32-63: truncated away → popcount wrong on MI300X / wave64 builds", fs=8, color=RED)
    label(ax, 0.5, 20, "2) AMD-first code starts a tree reduction at shfl_down(v, 32): on wave32 lane+32 is out of range",
          fs=9, color=TEXT, weight="bold")
    for i in range(32):
        cell(ax, 2 + i * 2.9, 10, 2.9, 4, tint(BLUE, 0.5), lw=0.4)
        label(ax, 2 + i * 2.9 + 1.45, 12, str(i), fs=6, ha="center", color=TEXT)
    for i in (0, 5, 17, 31):
        arrow(ax, 2 + i * 2.9 + 1.45, 14, 2 + i * 2.9 + 1.45 + 1.2, 16.8, color=RED, rad=-1.6, lw=1.0)
    label(ax, 2, 6.5, "out-of-range shuffle returns the lane's OWN value → every value added twice (wave32 build wrong). "
          "Start at warpSize/2 instead.", fs=8, color=RED)
    label(ax, 2, 2, "3) host-side hipDeviceProp_t::warpSize describes the card (32 on the V710) even for a wave64 binary; "
          "only the kernel knows its width.", fs=8, color=TEXT_2)
    return fig


def gemm_tiling():
    """C = A @ B: workgroup tile, K-loop over BK slabs staged in LDS, 8x8 register block per thread."""
    fig, ax = canvas(12, 52)
    title(ax, "GEMM tiling: what k3 (LDS tiles), k5 (8×8 register block) and Triton's BM/BN/BK mean",
          "each workgroup computes one BM×BN tile of C by walking K in BK-wide slabs")
    # B on top
    bx, by, bw, bh = 40, 32, 40, 16
    box(ax, bx, by, bw, bh, "", GREY, fill=tint(GREY, 0.88), round_=False)
    label(ax, bx + bw / 2, by + bh + 1.5, "B  (K × N)", fs=9, ha="center", color=TEXT)
    box(ax, bx + 16, by, 8, bh, "", BLUE, fill=tint(BLUE, 0.6), round_=False)
    for k in range(4):
        cell(ax, bx + 16, by + bh - (k + 1) * 4, 8, 4, tint(AQUA, 0.2 if k == 1 else 0.7), edge=AQUA)
    # A on left
    ax_, ay, aw, ah = 8, 6, 28, 22
    box(ax, ax_, ay, aw, ah, "", GREY, fill=tint(GREY, 0.88), round_=False)
    label(ax, ax_ + aw / 2, ay - 2, "A  (M × K)", fs=9, ha="center", color=TEXT)
    box(ax, ax_, ay + 8, aw, 7, "", BLUE, fill=tint(BLUE, 0.6), round_=False)
    for k in range(4):
        cell(ax, ax_ + k * 7, ay + 8, 7, 7, tint(AQUA, 0.2 if k == 1 else 0.7), edge=AQUA)
    # C
    cx, cy = 40, 6
    box(ax, cx, cy, bw, ah, "", GREY, fill=tint(GREY, 0.88), round_=False)
    label(ax, cx + bw / 2, cy - 2, "C  (M × N)", fs=9, ha="center", color=TEXT)
    box(ax, cx + 16, cy + 8, 8, 7, "", BLUE_DARK, fill=BLUE, round_=False)
    label(ax, cx + 20, cy + 11.5, "BM×BN\ntile", fs=7, ha="center", color="white")
    arrow(ax, ax_ + 10.5, ay + 15.5, ax_ + 24, ay + 15.5, color=AQUA, text="K loop, step BK", fs=7.5,
          text_offset=(0, 1.6))
    arrow(ax, bx + 25, by + 12, bx + 25, by + 2, color=AQUA)
    # register block inset
    ix, iy = 84, 6
    box(ax, ix, iy, 15, 22, "", BLUE_DARK, fill=tint(BLUE_DARK, 0.9))
    label(ax, ix + 7.5, iy + 20, "one thread (k5)", fs=7.5, ha="center", color=TEXT)
    for r in range(8):
        for c in range(8):
            cell(ax, ix + 2 + c * 1.4, iy + 5 + r * 1.6, 1.4, 1.6, BLUE if (r + c) % 2 else tint(BLUE, 0.3), lw=0.2)
    label(ax, ix + 7.5, iy + 2.5, "8×8 accumulators\nin VGPRs", fs=7, ha="center", color=TEXT_2)
    arrow(ax, cx + 24, cy + 11.5, ix, iy + 11, color=BLUE_DARK, rad=-0.2)
    label(ax, 1, 48, "data path per K step:\nglobal → LDS (one BK slab of A and B,\n"
          "shared by the workgroup) → registers\n→ FMA / WMMA / MFMA", fs=8.5, color=TEXT, va="top")
    label(ax, 1, 37, "reuse: k3 reads each loaded value\n32× from LDS · k5 turns 16 LDS reads\n"
          "into 64 FMAs · k6 loads 128 bits at a time", fs=8, color=TEXT_2, va="top")
    return fig
