"""Dựng các file .ipynb từ mã nguồn trong notebooks/src/*.py. Sửa thì sửa file .py rồi chạy lại lệnh này.

    python notebooks/make_nb.py          dựng mọi notebook
    python notebooks/make_nb.py 21       chỉ các file có tên bắt đầu bằng 21

Mã nguồn là Python thường, chia ô bằng "# %% [markdown]" (ô văn bản, mỗi dòng bắt đầu bằng "# ") và "# %%" (ô code). Mỗi ô code phải
biên dịch được và mở đầu bằng print("[cell] …") để nhìn log biết đang chạy tới đâu.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(src):
    cells = []
    for head, body in re.findall(r"^(# %%[^\n]*)\n(.*?)(?=^# %%|\Z)", src.read_text(encoding="utf-8"), flags=re.M | re.S):
        body = body.strip("\n")
        if "[markdown]" in head:
            body = re.sub(r"^# ?", "", body, flags=re.M)
            cells.append({"cell_type": "markdown", "metadata": {}, "source": body.splitlines(keepends=True)})
        else:
            assert body.startswith('print("[cell]'), f"{src.name}: ô code thiếu dòng [cell]: {body[:60]!r}"
            compile(body, src.name, "exec")
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": body.splitlines(keepends=True)})
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                             "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (HERE / f"{src.stem}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{src.stem}.ipynb: {len(cells)} ô")


if __name__ == "__main__":
    for src in sorted((HERE / "src").glob(f"{sys.argv[1] if len(sys.argv) > 1 else ''}*.py")):
        build(src)
