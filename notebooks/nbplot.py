"""Helpers for the notebooks: load measured results and draw consistent charts.

Every chart is followed by its data table (pandas), so no number is shown only as a bar length.
Colours: one fixed hue per GPU vendor everywhere (AMD = blue, NVIDIA = orange); single-series
charts use one hue, and the bar that answers the question is drawn in the darker step.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Validated categorical slots (dataviz reference palette, light mode) and text inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BLUE_DARK = "#1757ac"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
VENDOR_COLOR = {"hip": BLUE, "cuda": ORANGE}
VENDOR_LABEL = {"hip": "AMD Radeon PRO V710 (ROCm/HIP)", "cuda": "NVIDIA (CUDA)"}


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "figure.figsize": (9, 4), "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "legend.frameon": False,
    })


def tags() -> list[str]:
    """Result folders present, e.g. ['hip_v710', 'cuda_t4']."""
    return sorted(p.name for p in RESULTS.glob("*_*") if p.is_dir())


def load(name: str, tag: str) -> dict | list | None:
    path = RESULTS / tag / f"{name}.json"
    return json.loads(path.read_text())["results"] if path.exists() else None


def load_device(name: str, tag: str) -> dict | None:
    path = RESULTS / tag / f"{name}.json"
    return json.loads(path.read_text())["device"] if path.exists() else None


def labs(tag: str) -> pd.DataFrame:
    path = RESULTS / tag / "labs.jsonl"
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in path.read_text().splitlines() if l.strip()])


def ladder(df: pd.DataFrame, label: str, value: str, title: str, xlabel: str, best: str = "max",
           fmt: str = "{:,.1f}", color: str = BLUE, ax=None):
    """Horizontal bars in the given order (a ladder of optimizations), value printed at each bar end.
    The best bar (max or min) is drawn in the darker step of the same hue."""
    style()
    df = df.reset_index(drop=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 0.42 * len(df) + 1.0))
    vals = df[value].astype(float)
    best_i = vals.idxmax() if best == "max" else vals.idxmin()
    colors = [BLUE_DARK if i == best_i and color == BLUE else color for i in range(len(df))]
    ax.barh(range(len(df)), vals, color=colors, height=0.62, edgecolor="white", linewidth=2)
    ax.set_yticks(range(len(df)), df[label])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(vals):
        ax.text(v, i, " " + fmt.format(v), va="center", ha="left", color=TEXT, fontsize=9)
    ax.set_xlim(0, vals.max() * 1.18)
    plt.tight_layout()
    return ax


def grouped(df: pd.DataFrame, label: str, series: list[str], names: list[str], title: str, ylabel: str,
            colors: list[str] | None = None, fmt: str = "{:,.1f}"):
    """Vertical grouped bars: one group per row of df, one bar per series column."""
    style()
    colors = colors or [BLUE, ORANGE, AQUA, YELLOW][: len(series)]
    _, ax = plt.subplots(figsize=(max(7, 1.3 * len(df) + 2), 4))
    width = 0.8 / len(series)
    for k, (col, name) in enumerate(zip(series, names)):
        xs = [i + (k - (len(series) - 1) / 2) * width for i in range(len(df))]
        ax.bar(xs, df[col], width=width * 0.92, color=colors[k], label=name, edgecolor="white", linewidth=1)
        for x, v in zip(xs, df[col]):
            if pd.notna(v):
                ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(df)), df[label], rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=28)             # room for the legend row between title and plot
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series), fontsize=9)   # above the bars, never on them
    plt.tight_layout()
    return ax


def show(df: pd.DataFrame, cols: list[str] | None = None, digits: int = 3) -> pd.DataFrame:
    """The table view under a chart."""
    out = df[cols] if cols else df
    return out.round(digits)
