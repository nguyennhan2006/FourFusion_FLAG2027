r"""Build the readable REPRO-01 notebooks from their sources in kaggle/clean_nb/src/*.py.

A source file is plain Python in "percent" format:
    # %% [markdown]        a markdown cell; every following line starts with "# " (the prefix is removed)
    # %%                   a code cell; lines are copied as they are

    python kaggle/clean_nb/make_nb.py            -> kaggle/clean_nb/<name>.ipynb for every source
    python kaggle/clean_nb/make_nb.py 10_fop     -> only the sources whose name starts with 10_fop

Checks: every code cell compiles (lines starting with "!" are shell commands and are skipped) and its first line is a
print("[cell] ...") marker; the first code cell also prints "[boot]" (Kaggle heartbeat rule, CLAUDE.md §5).
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"


def parse(text):
    cells, kind, buf = [], None, []

    def close():
        if kind is None: return
        body = "\n".join(buf).strip("\n")
        if kind == "markdown":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append((kind, body))

    for line in text.splitlines():
        if line.startswith("# %% [markdown]"):
            close(); kind, buf = "markdown", []
        elif line.startswith("# %%"):
            close(); kind, buf = "code", []
        elif kind is not None:
            buf.append(line)
    close()
    return cells


def check(name, cells):
    code = [c for k, c in cells if k == "code"]
    assert code, f"{name}: no code cell"
    for i, c in enumerate(code):
        first = c.splitlines()[0]
        assert first.startswith('print("[cell]'), f"{name}: code cell {i + 1} does not start with a [cell] print: {first!r}"
        lines = [(l[:len(l) - len(l.lstrip())] + "pass") if l.strip().startswith("!") else l for l in c.splitlines()]
        compile("\n".join(lines), f"{name} cell {i + 1}", "exec")
    assert '"[boot]' in code[0], f"{name}: the first code cell must print [boot]"


def build(src):
    cells = parse(src.read_text(encoding="utf-8"))
    check(src.stem, cells)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": []}
    for kind, body in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": body.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out = HERE / f"{src.stem}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    n_code = sum(k == "code" for k, _ in cells)
    print(f"{out.name}: {n_code} code cells, {len(cells) - n_code} markdown cells")


if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    for src in sorted(p for p in SRC.glob(f"{prefix}*.py") if not p.name.startswith("_")):  # _*.py: mảnh do build_*.py chèn
        build(src)
