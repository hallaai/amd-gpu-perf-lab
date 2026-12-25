"""Repository checks that run anywhere (no GPU): published files are English, contain no secrets or
machine identifiers, notebooks are valid and match their sources, results parse, and README links resolve."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "build", ".ipynb_checkpoints"}
TEXT_SUFFIXES = {".py", ".md", ".sh", ".ps1", ".cu", ".h", ".hpp", ".cpp", ".txt", ".csv", ".json", ".log",
                 ".ipynb", ".toml", ".cfg", ".ini", ".yml", ".yaml"}

CYRILLIC = re.compile("[\u0400-\u04FF]")
SECRETS = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "ssh public key": re.compile(r"ssh-(rsa|ed25519) AAAA"),
    "GitHub token": re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})"),
    "AWS key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Azure storage key": re.compile(r"AccountKey=[A-Za-z0-9+/=]{20,}"),
    "SAS signature": re.compile(r"[?&]sig=[A-Za-z0-9%+/=]{20,}"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
    "Windows user path": re.compile(r"C:[\\/]+Users[\\/]+(?!Public)[A-Za-z0-9_.-]+", re.I),
    "GPU serial": re.compile(r"ASIC_SERIAL:\s*0x[0-9A-Fa-f]{8,}"),
    "GUID (subscription/tenant id)": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
}
# Words that tie the repo to a job application or to other private projects.
PRIVATE_WORDS = re.compile(r"\b(interview\w*|candidate's|silo ai|restaurant-food-recommender|recsys/eval)\b", re.I)
# Strings that look like a pattern above but are not personal: e.g. library or Triton version hashes.
ALLOWED = {"noreply@anthropic.com"}


def _files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if p.is_file() and not (SKIP_DIRS & set(p.relative_to(ROOT).parts)) and p.suffix.lower() in TEXT_SUFFIXES:
            out.append(p)
    return sorted(out)


FILES = _files()


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def test_files_found() -> None:
    assert len(FILES) > 50


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_english_only(path: Path) -> None:
    assert not CYRILLIC.search(path.name), "non-English file name"
    hits = [ln for ln in _read(path).splitlines() if CYRILLIC.search(ln)]
    assert not hits, f"Cyrillic text: {hits[0][:120]}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_secrets_or_identifiers(path: Path) -> None:
    text = _read(path)
    if path.suffix == ".ipynb":                       # skip base64 images, scan text only
        text = re.sub(r'"image/png":\s*"[^"]*"', "", text)
    for name, rx in SECRETS.items():
        found = [m.group(0) for m in rx.finditer(text) if m.group(0) not in ALLOWED]
        assert not found, f"{name}: {found[0][:60]}"


@pytest.mark.parametrize("path", [f for f in FILES if f.name != Path(__file__).name],
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_no_private_context(path: Path) -> None:
    m = PRIVATE_WORDS.search(_read(path))
    assert not m, f"private context word: {m.group(0)!r}"


def _notebook_sources() -> list[Path]:
    return sorted((ROOT / "notebooks" / "src").glob("nb*.py"))


@pytest.mark.parametrize("src", _notebook_sources(), ids=lambda p: p.stem)
def test_notebook_matches_source(src: Path) -> None:
    """Each source defines NAME/CELLS, its .ipynb exists, and the markdown cells are identical."""
    spec = importlib.util.spec_from_file_location(src.stem, src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert src.stem == "nb" + mod.NAME, "source file name and NAME disagree"
    nb_path = ROOT / "notebooks" / f"{mod.NAME}.ipynb"
    assert nb_path.exists(), "notebook not built"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    want = [(k, t.strip("\n")) for k, t in mod.CELLS]
    got = [("md" if c["cell_type"] == "markdown" else "code", "".join(c["source"])) for c in nb["cells"]]
    assert [k for k, _ in want] == [k for k, _ in got], "cell kinds differ: rebuild with notebooks/build.py"
    for (kind, w), (_, g) in zip(want, got):
        assert w == g, f"{kind} cell out of date: {w[:60]!r}"


@pytest.mark.parametrize("nb_path", sorted((ROOT / "notebooks").glob("*.ipynb")), ids=lambda p: p.name)
def test_notebooks_executed_without_errors(nb_path: Path) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code, "no code cells"
    assert all(c.get("outputs") for c in code), "a code cell has no saved output"
    errors = [o for c in code for o in c["outputs"] if o.get("output_type") == "error"]
    assert not errors, f"saved error output: {errors[0].get('ename')}"


@pytest.mark.parametrize("path", sorted((ROOT / "results").rglob("*.json")), ids=lambda p: p.name)
def test_result_json_parses(path: Path) -> None:
    assert json.loads(path.read_text(encoding="utf-8")) is not None


def test_readme_links_resolve() -> None:
    readme = _read(ROOT / "README.md")
    links = re.findall(r"\]\(([^)#]+)\)", readme)
    missing = [ln for ln in links if not ln.startswith("http") and not (ROOT / ln).exists()]
    assert links and not missing, f"broken README links: {missing}"


def test_license_present() -> None:
    assert "MIT License" in _read(ROOT / "LICENSE")
