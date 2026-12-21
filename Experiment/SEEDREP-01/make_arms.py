"""Dựng arms.tsv của SEEDREP-01 (lặp seed học cho 4 tương phản chính của bài P2) và NESTSTACK-01 (lồng hoàn toàn).

    python Experiment/SEEDREP-01/make_arms.py

Mỗi nhánh là bản sao đúng cấu hình của nhánh gốc (ABL-01 / CLOOB-01 / ISPA-FACTOR-01), chỉ thêm khoá seed
(LPCA: SEEDS; ISPA: SEED_OFFSET) hoặc khoá NEST_OUTER. Không đổi gì khác.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Experiment"


def rows(path):
    t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return {r.tag: (r.notebook, r.needs, json.loads(r.abl)) for r in t.itertuples(index=False)}


src = rows(EXP / "ABL-01/arms.tsv") | rows(EXP / "CLOOB-01/arms.tsv") | rows(EXP / "ISPA-FACTOR-01/arms.tsv")


def arm(tag, base, **extra):
    nb, needs, abl = src[base]
    abl = dict(abl) | extra
    return {"tag": tag, "notebook": nb, "needs": needs, "abl": json.dumps(abl, ensure_ascii=False)}


# SEEDREP-01: seed A = lượt gốc (đã có), B và C mới. LPCA: SEEDS [4,5,6] (B, gốc B = L01 đã có), [7,8,9] (C).
# ISPA: SEED_OFFSET 5 (B), 10 (C), như I01 dùng SEED_OFFSET 5.
SEED = {"B": {"SEEDS": [4, 5, 6]}, "C": {"SEEDS": [7, 8, 9]}}
OFFSET = {"B": {"SEED_OFFSET": 5}, "C": {"SEED_OFFSET": 10}}
sr = [arm("L02", "L00", **SEED["C"])]
for s in ("B", "C"):
    for base in ("L30", "L23", "C11"):
        sr.append(arm(f"{base}{s.lower()}", base, **SEED[s]))
    for base in ("IF0", "IF2"):
        sr.append(arm(f"{base}{s.lower()}", base, **OFFSET[s]))
pd.DataFrame(sr).to_csv(EXP / "SEEDREP-01/arms.tsv", sep="\t", index=False)

# NESTSTACK-01: ba họ đối chứng (L00, I00, X00) với NEST_OUTER = k, k = 1..5.
ns = [arm(f"N{fam}{k}", base, NEST_OUTER=k) for k in range(1, 6) for fam, base in (("L", "L00"), ("I", "I00"), ("X", "X00"))]
(EXP / "NESTSTACK-01").mkdir(exist_ok=True)
pd.DataFrame(ns).to_csv(EXP / "NESTSTACK-01/arms.tsv", sep="\t", index=False)
print(len(sr), "nhánh SEEDREP-01;", len(ns), "nhánh NESTSTACK-01")
