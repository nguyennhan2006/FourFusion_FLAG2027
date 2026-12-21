"""Hai nhóm khoảng của bài mà BOOT10K-01 / REVSTAT-01 chưa tính ở 10 000 lần rút (viết 11/12, luật R1).

Cùng bộ rút FC.Boot(·, 10000, seed 1) theo người mặt, bộ trộn học chéo:
  - J1 / J2 trên VAL4 (tập giữ ra): cột C:<bits> của scores_dev (SUBSET-01) trừ base;
  - phần bù của bộ trộn đông cứng Δ_frz − Δ_LOO = M(frozen:g) − M(drop:g) trên M_OOF4, M_MAV, cho bảy nhóm.

    python Experiment/REVSTAT-01/cross_extra.py [N]      # máy, vài phút
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PACK = Path("D:/FLAG2027_p2review_pack")
sys.path.insert(0, str(PACK))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402

N, SEED, BLOCK, METHOD, MARGIN = (int(sys.argv[1]) if len(sys.argv) > 1 else 10000), 1, 1000, "official", 0.3
T0 = time.time()
G7 = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]
CELLS = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"],
         "VAL4": ["ng/En", "g/En", "ng/Ur", "g/Ur"]}
T = {}
for part, kind in (("o", "oof"), ("d", "dev")):
    tab = pd.read_parquet(PACK / f"{kind}.parquet")
    S = pd.read_parquet(PACK / f"scores_{kind}.parquet")
    assert (S["key"].to_numpy() == tab["key"].to_numpy()).all()
    T[part] = dict(S=S, y=tab["label"].to_numpy(float), B=FC.Boot(tab, kind, N, SEED))
    T[part]["G"] = dict(T[part]["B"].groups)


def cells(part, colname, ms):
    t = T[part]
    s = t["S"][colname].to_numpy(float)
    out = {}
    for c in sorted({c for m in ms for c in CELLS[m]}):
        idx = np.flatnonzero(t["G"][c])
        pid = t["B"].pidx[idx]
        pt = float(estim.eer_w(s[idx], t["y"][idx], None, METHOD))
        dr = np.concatenate([np.atleast_1d(estim.eer_w(s[idx], t["y"][idx], t["B"].counts[i:i + BLOCK][:, pid], METHOD))
                             for i in range(0, N, BLOCK)])
        out[c] = (pt, dr)
    return out


def contrast(part, a, r, ms):
    A, R = cells(part, a, ms), cells(part, r, ms)
    res = {}
    for m in ms:
        d = float(np.mean([A[c][0] for c in CELLS[m]]) - np.mean([R[c][0] for c in CELLS[m]]))
        db = np.mean([A[c][1] for c in CELLS[m]], axis=0) - np.mean([R[c][1] for c in CELLS[m]], axis=0)
        ci95, ci90 = np.nanpercentile(db, [2.5, 97.5]).round(3).tolist(), np.nanpercentile(db, [5, 95]).round(3).tolist()
        res[m] = {"delta": d, "ci95": ci95, "ci90": ci90, "verdict": estim.verdict(d, ci95, ci90, MARGIN)}
    return res


bits = lambda keep: "C:" + "".join("1" if g in keep else "0" for g in G7)
out = {"N": N, "SEED": SEED, "J": {}, "comp": {}}
out["J"]["J1"] = contrast("d", bits(["LPCA", "ISPA", "T3"]), "base", ["VAL4"])
out["J"]["J2"] = contrast("d", bits(["LPCA", "ISPA", "LPCA norms"]), "base", ["VAL4"])
print(f"J1 / J2 xong ({time.time() - T0:.0f} s): {out['J']}", flush=True)
for g in G7:
    out["comp"][g] = contrast("o", f"frozen:{g}", f"drop:{g}", ["OOF4", "M_MAV"])
    print(f"  bù {g}: {out['comp'][g]} ({time.time() - T0:.0f} s)", flush=True)
# điểm (không rút): VAL4 của mọi tập con trên tập giữ ra (để đọc tập tốt nhất mỗi cỡ của bản lồng) và hai ô khác / cùng
# giới của bộ trộn chỉ điều kiện bản lồng (câu "gender carries no information" ở §5.3)
d = T["d"]
dev_cols = [c for c in d["S"].columns if c.startswith("C:")]
out["dev_subset_val4"] = {c[2:]: float(np.mean([estim.eer_w(d["S"][c].to_numpy(float)[d["G"][x]], d["y"][d["G"][x]], None, METHOD)
                                                for x in CELLS["VAL4"]])) - float(np.mean(
    [estim.eer_w(d["S"]["base"].to_numpy(float)[d["G"][x]], d["y"][d["G"][x]], None, METHOD) for x in CELLS["VAL4"]]))
                          for c in dev_cols}
NS = pd.read_parquet(ROOT / "Experiment/NESTSUB-01/out/nested_subsets_oof.parquet")
o = T["o"]
assert (NS["key"].to_numpy() == o["S"]["key"].to_numpy()).all()
e = NS["S0000000"].to_numpy(float)
out["nested_empty_cells"] = {x: float(estim.eer_w(e[o["G"][x]], o["y"][o["G"][x]], None, METHOD)) for x in CELLS["OOF4"]}
out["seconds"] = time.time() - T0
p = ROOT / "Experiment/REVSTAT-01/out/cross_extra.json"
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"xong {p} ({out['seconds']:.0f} s)", flush=True)
