"""The architecture / schema diagrams draw without a GPU, and build.py executes diagram cells locally."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NB))

import nbdiag_hw  # noqa: E402
import nbdiag_sw  # noqa: E402

HW = ["rocm_stack", "execution_hierarchy", "cu_anatomy", "memory_hierarchy", "mi300x_chiplets",
      "coalescing", "wave_masks", "gemm_tiling"]
SW = ["faster_kernel_ladder", "thread_vs_block_programming", "fusion_roundtrips", "split_k",
      "stages_pipeline", "cpu_gpu_timeline", "profiling_funnel", "occupancy_vs_vgpr", "prefill_vs_decode"]


@pytest.mark.parametrize("module,name", [(nbdiag_hw, n) for n in HW] + [(nbdiag_sw, n) for n in SW])
def test_diagram_draws(module, name):
    fig = getattr(module, name)()
    try:
        assert fig.axes, "figure has no axes"
        fig.canvas.draw()                       # full render: catches bad text / patch arguments
    finally:
        plt.close(fig)


def test_occupancy_curve_matches_notebook_formula():
    fig = nbdiag_sw.occupancy_vs_vgpr()
    try:
        x, y = fig.axes[0].lines[0].get_data()   # V710 step curve
        waves = dict(zip(x.tolist(), y.tolist()))
        assert waves[24] == 16 and waves[96] == 16 and waves[144] == 10   # k3, k6, k5 in notebook 03
    finally:
        plt.close(fig)


def test_build_runs_diagram_cells():
    sys.path.insert(0, str(NB))
    import build
    outs = build.run_diagram("# DIAGRAM test\nimport matplotlib.pyplot as plt, nbdiag_hw\n"
                             "nbdiag_hw.wave_masks(); plt.show()")
    assert len(outs) == 1 and outs[0]["data"]["image/png"]
