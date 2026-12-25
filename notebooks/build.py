"""Assemble the .ipynb notebooks from notebooks/src/nbXX_*.py (each defines CELLS = [("md"|"code", text), ...]).

    python notebooks/build.py                 # write ALL notebooks/*.ipynb
    python notebooks/build.py nb02            # rebuild only the matching source(s)
    python notebooks/build.py --no-keep       # drop saved outputs (fresh, unexecuted notebooks)
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb   # run them on a GPU box

Saved outputs survive a rebuild: a code cell whose source is unchanged gets the outputs it had in the
existing .ipynb (the GPU runs on the V710 cannot be repeated once the VM is gone).
Cells starting with "# DIAGRAM" are architecture / schema drawings that need no GPU: they are executed
here, locally, and their figures are stored as PNG outputs.
"""
from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import os
import sys
import warnings
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
DIAGRAM_TAG = "# DIAGRAM"


def _load_cells(src: Path):
    spec = importlib.util.spec_from_file_location(src.stem, src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.NAME, mod.CELLS


def _old_outputs(path: Path) -> dict[str, list]:
    """source text -> outputs, for code cells of an existing notebook that have outputs."""
    if not path.exists():
        return {}
    old = nbformat.read(path, as_version=4)
    return {c.source: c.outputs for c in old.cells if c.cell_type == "code" and c.get("outputs")}


def run_diagram(code: str) -> list:
    """Execute one diagram cell with the Agg backend; return its figures as display_data outputs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    cwd = os.getcwd()
    os.chdir(HERE)                                  # notebooks run with cwd = notebooks/
    sys.path.insert(0, str(HERE))
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", UserWarning)   # "FigureCanvasAgg is non-interactive"
            exec(compile(code, "<diagram>", "exec"), {"__name__": "__diagram__"})
        outputs = []
        for num in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(num).savefig(buf, format="png", bbox_inches="tight")
            outputs.append(nbformat.v4.new_output(
                "display_data", data={"image/png": base64.b64encode(buf.getvalue()).decode("ascii"),
                                      "text/plain": "<Figure>"}))
        return outputs
    finally:
        plt.close("all")
        os.chdir(cwd)
        sys.path.remove(str(HERE))


def build(src: Path, keep: bool = True) -> tuple[Path, int, int]:
    name, cells = _load_cells(src)
    out = HERE / f"{name}.ipynb"
    saved = _old_outputs(out) if keep else {}
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    kept = drawn = 0
    for kind, text in cells:
        text = text.strip("\n")
        if kind == "md":
            nb.cells.append(nbformat.v4.new_markdown_cell(text))
            continue
        cell = nbformat.v4.new_code_cell(text)
        if text.startswith(DIAGRAM_TAG):
            cell.outputs = run_diagram(text)
            drawn += 1
        elif text in saved:
            cell.outputs = saved[text]
            kept += 1
        nb.cells.append(cell)
    nbformat.validate(nb)
    nbformat.write(nb, out)
    return out, kept, drawn


if __name__ == "__main__":
    args = sys.argv[1:]
    keep = "--no-keep" not in args
    only = [a for a in args if not a.startswith("--")]
    for src in sorted((HERE / "src").glob("nb*.py")):
        if only and not any(o in src.stem for o in only):
            continue
        path, kept, drawn = build(src, keep)
        print(f"wrote {path.name}: kept outputs of {kept} cell(s), drew {drawn} diagram(s)")
