"""Shared drawing primitives for the architecture / schema diagrams (nbdiag_hw.py, nbdiag_sw.py).

Diagrams are drawn on a plain data canvas (x: 0..100, y: 0..height) with boxes, arrows and labels,
so they render anywhere matplotlib runs: no GPU, no network, no Graphviz.
Colours come from nbplot (one palette across all notebooks); fills are light tints of those hues.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from nbplot import AQUA, BLUE, BLUE_DARK, GRID, ORANGE, TEXT, TEXT_2, YELLOW

__all__ = ["AQUA", "BLUE", "BLUE_DARK", "GRID", "ORANGE", "TEXT", "TEXT_2", "YELLOW",
           "tint", "canvas", "box", "cell", "arrow", "label", "title", "GREY", "RED"]

GREY = "#9a9a9a"
RED = "#d64545"          # used only for "wrong / lost" marks


def tint(color: str, amount: float = 0.82) -> tuple[float, float, float]:
    """Mix a colour with white: amount=0 -> colour, 1 -> white."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def canvas(width_in: float = 11, height: float = 60, height_in: float | None = None):
    """A blank axis with data coordinates x in [0, 100], y in [0, height]."""
    height_in = height_in or width_in * height / 100
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=110)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.90)
    return fig, ax


def box(ax, x, y, w, h, text="", color=BLUE, fill=None, fs=9, weight="normal", ha="center",
        va="center", round_=True, lw=1.2, text_color=TEXT, alpha=1.0, z=2):
    """Rounded box with centred (or left-aligned) text. Returns the patch."""
    style = "round,pad=0,rounding_size=0.8" if round_ else "square,pad=0"
    patch = FancyBboxPatch((x, y), w, h, boxstyle=style, linewidth=lw, edgecolor=color,
                           facecolor=fill if fill is not None else tint(color), alpha=alpha, zorder=z)
    ax.add_patch(patch)
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ty = y + h / 2 if va == "center" else y + h - 1.2
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=fs, color=text_color, weight=weight, zorder=z + 1,
                linespacing=1.25)
    return patch


def cell(ax, x, y, w, h, fill, edge="white", lw=0.6, z=2):
    """Square-cornered cell for grids (lanes, bits, matrix elements)."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw, zorder=z))


def arrow(ax, x0, y0, x1, y1, color=TEXT_2, lw=1.3, style="-|>", text="", fs=8, rad=0.0, z=4,
          text_offset=(0.0, 0.0), ls="-"):
    """Arrow from (x0, y0) to (x1, y1), with an optional label at its midpoint."""
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11, color=color,
                                 linewidth=lw, connectionstyle=f"arc3,rad={rad}", zorder=z, linestyle=ls))
    if text:
        ax.text((x0 + x1) / 2 + text_offset[0], (y0 + y1) / 2 + text_offset[1], text, fontsize=fs,
                color=color, ha="center", va="center", zorder=z + 1,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))


def label(ax, x, y, text, fs=8.5, color=TEXT_2, ha="left", va="center", weight="normal", z=5, **kw):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va, weight=weight, zorder=z, **kw)


def title(ax, text, sub=""):
    ax.set_title(text, loc="left", fontsize=12, color=TEXT, pad=20 if sub else 6)
    if sub:
        ax.text(0, 1.01, sub, transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")
