"""Phần bộ trộn lồng mà revstat.json không có nhưng bài cần khi áp luật R4 (viết 11/12, sau khi có kết quả REVSTAT-01).

Cùng bộ rút với REVSTAT-01: FC.Boot(oof, "oof", 10000, seed 1) theo người mặt; estim.TableDraws(oof, 10000, 1) cho
dyadic / theo người (như BOOT10K-01). Chỉ tính lại, không đổi luật: mức EER tuyệt đối của năm hệ ở Hình 3, tách khác giới /
cùng giới của hai phép bỏ cosine, khoảng dyadic / theo người của ba phép bỏ, và EER điểm của 128 tập con (Hình 2).

    python Experiment/REVSTAT-01/nested_extra.py [N]      # N mặc định 10000; máy, vài phút
Kiểm nối dây: Δ_LOO lồng của LPCA / ISPA (điểm và CI95 trên M_OOF4, M_MAV) phải trùng revstat.json.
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

N, SEED, BLOCK, METHOD = (int(sys.argv[1]) if len(sys.argv) > 1 else 10000), 1, 1000, "official"
T0 = time.time()
spec = json.load(open(PACK / "spec.json", encoding="utf-8"))
G7 = spec["G7_EN"]
assert G7 == ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"], G7
oof = pd.read_parquet(PACK / "oof.parquet")
NS = pd.read_parquet(ROOT / "Experiment/NESTSUB-01/out/nested_subsets_oof.parquet")
assert (NS["key"].to_numpy() == oof["key"].to_numpy()).all()
y = oof["label"].to_numpy(float)
B = FC.Boot(oof, "oof", N, SEED)
TD = estim.TableDraws(oof, N, SEED)
GRP = dict(B.groups)
CELLS = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"],
         "OOF_ng": ["ng/v4_en", "ng/en_ext"], "OOF_g": ["g/v4_en", "g/en_ext"]}
CELL_ALL = sorted({c for v in CELLS.values() for c in v})
assert set(CELL_ALL) <= set(GRP), (CELL_ALL, list(GRP))


def col(groups):
    return "S" + "".join("1" if g in groups else "0" for g in G7)


def point(c):
    s = NS[c].to_numpy(float)
    return {g: float(estim.eer_w(s[GRP[g]], y[GRP[g]], None, METHOD)) for g in CELL_ALL}


def draws(c, scheme):
    s = NS[c].to_numpy(float)
    out = {}
    for g in CELL_ALL:
        idx = np.flatnonzero(GRP[g])
        parts = []
        for i in range(0, N, BLOCK):
            if scheme == "face":
                W = B.counts[i:i + BLOCK][:, B.pidx[idx]]
            else:
                W = TD.weights(idx, scheme)[i:i + BLOCK]
            parts.append(np.atleast_1d(estim.eer_w(s[idx], y[idx], W, METHOD)))
        out[g] = np.concatenate(parts)
    return out


def meas(cells_val, m):
    return np.mean([cells_val[c] for c in CELLS[m]], axis=0)


def pct(x, q):
    return np.nanpercentile(x, q).round(3).tolist()


res = {"N": N, "SEED": SEED}
P = {}
for name, gs in (("empty", []), ("LPCA", ["LPCA"]), ("ISPA", ["ISPA"]), ("pair", ["LPCA", "ISPA"]), ("full", G7),
                 ("drop LPCA", [g for g in G7 if g != "LPCA"]), ("drop ISPA", [g for g in G7 if g != "ISPA"]),
                 ("drop T3", [g for g in G7 if g != "T3"])):
    P[name] = col(gs)
F = {k: draws(c, "face") for k, c in P.items() if k != "drop T3"}
print(f"rút theo người mặt xong ({time.time() - T0:.0f} s)", flush=True)
pt = {k: point(c) for k, c in P.items()}

# mức tuyệt đối (Hình 3)
res["levels"] = {k: {m: {"eer": float(meas(pt[k], m)), "ci95": pct(meas(F[k], m), [2.5, 97.5])} for m in ("OOF4", "M_MAV")}
                 for k in ("empty", "LPCA", "ISPA", "pair", "full")}
# tách theo protocol + kiểm nối dây
rv = json.load(open(ROOT / "Experiment/REVSTAT-01/out/revstat.json", encoding="utf-8"))["face"]
res["split"], res["wiring"] = {}, {}
for g in ("LPCA", "ISPA"):
    k = f"drop {g}"
    r = {}
    for m in ("OOF4", "M_MAV", "OOF_ng", "OOF_g"):
        d = float(meas(pt[k], m) - meas(pt["full"], m))
        db = meas(F[k], m) - meas(F["full"], m)
        r[m] = {"delta": d, "ci95": pct(db, [2.5, 97.5]), "ci90": pct(db, [5, 95])}
    res["split"][g] = r
    for m in ("OOF4", "M_MAV"):
        src = rv[f"nest drop {g}"][m]
        res["wiring"][f"{g} {m}"] = [abs(r[m]["delta"] - src["delta"]), max(abs(a - b) for a, b in zip(r[m]["ci95"], src["ci95"]))]
print("nối dây (|Δ|, |CI|):", res["wiring"], flush=True)
if N == 10000:
    assert all(a < 1e-6 and b <= 2e-3 for a, b in res["wiring"].values()), res["wiring"]

# dyadic / theo người cho ba phép bỏ (Bảng 2, câu §5.2)
res["robust"] = {}
DY = {sch: {k: draws(P[k], sch) for k in ("full", "drop LPCA", "drop ISPA", "drop T3")} for sch in ("dyad", "actor")}
print(f"rút dyadic / theo người xong ({time.time() - T0:.0f} s)", flush=True)
for g in ("LPCA", "ISPA", "T3"):
    k = f"drop {g}"
    res["robust"][g] = {m: {sch: pct(meas(DY[sch][k], m) - meas(DY[sch]["full"], m), [2.5, 97.5]) for sch in ("dyad", "actor")}
                        for m in ("OOF4", "M_MAV")}

# lưới 128 tập con: EER điểm (Hình 2)
lat = []
for c in [c for c in NS.columns if c.startswith("S") and len(c) == 8]:
    gs = [g for g, b in zip(G7, c[1:]) if b == "1"]
    v = point(c)
    lat.append({"bits": c[1:], "groups": gs, "k": len(gs), "OOF4": float(meas(v, "OOF4")), "M_MAV": float(meas(v, "M_MAV"))})
res["lattice"] = lat
full = res["levels"]["full"]["OOF4"]["eer"]
assert abs(full - 21.04) < 0.005, full
res["seconds"] = time.time() - T0
out = ROOT / "Experiment/REVSTAT-01/out/nested_extra.json"
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"xong {out} ({res['seconds']:.0f} s)", flush=True)
