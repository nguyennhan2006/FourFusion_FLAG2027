"""Dựng arms.tsv của NESTARM-01 (luật: README.md, ghi 08/12 trước khi chạy).

    python Experiment/NESTARM-01/make_arms.py

Mỗi nhánh lồng là bản sao đúng cấu hình nhánh gốc (ABL-01 / ISPA-FACTOR-01), chỉ thêm khoá NEST_OUTER = k. Tag: <gốc>n<k>.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
BASES = ["IF0", "IF2", "IF1", "IF4a", "IF4b", "I20", "I33", "L0x", "IF3", "L30", "L32"]


def rows(path):
    t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return {r.tag: (r.notebook, r.needs, json.loads(r.abl)) for r in t.itertuples(index=False)}


src = rows(EXP / "ABL-01/arms.tsv") | rows(EXP / "ISPA-FACTOR-01/arms.tsv")
out = []
for base in BASES:
    nb, needs, abl = src[base]
    assert "NEST_OUTER" not in abl
    for k in range(1, 6):
        out.append({"tag": f"{base}n{k}", "notebook": nb, "needs": needs,
                    "abl": json.dumps(dict(abl) | {"NEST_OUTER": k}, ensure_ascii=False, separators=(",", ":"))})
pd.DataFrame(out).to_csv(HERE / "arms.tsv", sep="\t", index=False)
print(len(out), "nhánh lồng:", ", ".join(BASES))
