"""Turn results/<backend>_<gpu>/*.json(l) into one Markdown file of tables.
Usage: python scripts/summarize.py results/cuda_t4 > results/cuda_t4/SUMMARY.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SKIP = {"kernel_names", "top_kernels", "kernels", "blas_kernels", "tuned_solutions", "autotune_table", "tail"}


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.3f}" if abs(v) < 100 else f"{v:,.0f}"
    if isinstance(v, list):
        return "<br>".join(str(x) for x in v[:4])
    return str(v).replace("|", "\\|")


def md_table(rows: list[dict]) -> str:
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        return ""
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols and k not in SKIP]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    extras = [(r.get("variant") or r.get("shape") or "", k, r[k]) for r in rows for k in SKIP if k in r and r[k]]
    if extras:
        lines.append("")
        lines += [f"- {name} — {k}: `{', '.join(map(str, v if isinstance(v, list) else [v]))[:400]}`" for name, k, v in extras]
    return "\n".join(lines)


def main(folder: Path) -> None:
    print(f"# Results: {folder.name}\n")
    labs = folder / "labs.jsonl"
    if labs.exists():
        rows = [json.loads(line) for line in labs.read_text().splitlines() if line.strip()]
        print("## C++ labs\n")
        for lab in dict.fromkeys(r["lab"] for r in rows):
            print(f"### {lab}\n")
            print(md_table([{k: v for k, v in r.items() if k not in ("lab", "backend", "device")} for r in rows
                            if r["lab"] == lab]) + "\n")
    for path in sorted(folder.glob("e*.json")):
        body = json.loads(path.read_text())
        print(f"## {path.stem}\n")
        print(f"Device: `{body['device']}`\n")
        res = body["results"]
        if isinstance(res, dict):
            for key, rows in res.items():
                print(f"### {key}\n\n{md_table(rows if isinstance(rows, list) else [rows])}\n")
        else:
            print(md_table(res) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
