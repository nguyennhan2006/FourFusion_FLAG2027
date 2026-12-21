"""ACTORBOOT-01: ba cách rút người (theo người mặt, dyadic, theo người) cho các hiệu chính của bài P2 (luật: README.md).

    python Experiment/ACTORBOOT-01/run.py     # máy, vài phút; cần Experiment/SUBSET-01/out/subsets_oof.parquet

Ra out/actorboot.json, out/report.txt. paper/p2_analysis/dyad.py đọc file này để ghi macro khoảng dyadic.
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402
_spec = importlib.util.spec_from_file_location("subset01", ROOT / "Experiment/SUBSET-01/run.py")
subset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(subset)

METHOD = "official"
MEAS = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"]}
# (nhánh, tham chiếu, thước đo ghi trước, tên)
PREREG = [("drop:LPCA", "base", "OOF4", "drop LPCA"), ("drop:ISPA", "base", "M_MAV", "drop ISPA"),
          ("L30", "L00", "OOF4", "LPCA without auxiliary identities"), ("IF2", "IF0", "M_MAV", "Q1 labelled share"),
          ("C11", "L00", "OOF4", "CLOOB"), ("C10", "L00", "OOF4", "InfoLOOB"), ("L23", "L00", "OOF4", "drop Whisper"),
          ("I33", "I00", "M_MAV", "drop ResNet293+ECAPA1024 from ISPA")]
# mô tả thêm (danh sách cũ của dyad.py)
EXTRA = [("L32", "L00"), ("L33", "L00"), ("L34", "L00"), ("I20", "I00"), ("L27", "L00"), ("L43", "L00"), ("drop:T3", "base")]
SCHEMES = ("face", "dyad", "actor")


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    ns = subset.load_ns()
    oof, boot = ns["oof"], ns["boot_oof"]
    O = pd.read_parquet(ROOT / "docs/he_thong/r01_dev/oof_scores.parquet")
    SO = pd.read_parquet(ROOT / "Experiment/SUBSET-01/out/subsets_oof.parquet")
    assert (O["key"].to_numpy() == oof["key"].to_numpy()).all() and (SO["key"].to_numpy() == oof["key"].to_numpy()).all()
    cols = {"base": SO[subset.col((1,) * 7)].to_numpy(float)}
    for i, g in enumerate(subset.G7_EN):
        cols[f"drop:{g}"] = SO[subset.col(tuple(0 if j == i else 1 for j in range(7)))].to_numpy(float)
    for a, r, *_ in PREREG + EXTRA:
        for t in (a, r):
            if t not in cols:
                cols[t] = O[f"{t}|H7s"].to_numpy(float)
    TD = estim.TableDraws(oof, n=boot.counts.shape[0], seed=0)
    say(f"bảng OOF: {len(oof)} cặp, {TD.n_persons} người (hợp mặt và giọng), {boot.counts.shape[1]} người mặt")
    groups = dict(boot.groups)
    labels = oof["label"].to_numpy(float)
    memo = {}

    def cell(name, g, scheme):
        k = (name, g, scheme)
        if k not in memo:
            idx = np.flatnonzero(groups[g])
            if scheme == "point":
                W = None
            elif scheme == "face":
                W = boot.counts[:, boot.pidx[idx]]
            else:
                W = TD.weights(idx, scheme)
            memo[k] = np.atleast_1d(estim.eer_w(cols[name][idx], labels[idx], W, METHOD))
        return memo[k]

    def contrast(a, r):
        out = {}
        for m, cells in MEAS.items():
            d = {s: np.mean([cell(a, g, s) for g in cells], 0) - np.mean([cell(r, g, s) for g in cells], 0)
                 for s in ("point",) + SCHEMES}
            out[m] = {"delta": float(d["point"][0])}
            for s in SCHEMES:
                out[m][f"ci95_{s}"] = np.nanpercentile(d[s], [2.5, 97.5]).round(3).tolist()
                out[m][f"sd_{s}"] = float(np.nanstd(d[s]))
        return out

    res = {"method": METHOD, "n_persons_union": TD.n_persons, "prereg": [], "extra": {}}
    for a, r, m, name in PREREG:
        x = contrast(a, r)
        robust = all(x[m][f"ci95_{s}"][0] > 0 or x[m][f"ci95_{s}"][1] < 0 for s in SCHEMES)
        res["prereg"].append({"arm": a, "ref": r, "measure": m, "name": name, "robust": robust, **x})
        say(f"{name:38s} {m}: Δ {x[m]['delta']:+.2f}  mặt {x[m]['ci95_face']}  dyadic {x[m]['ci95_dyad']}  "
            f"theo người {x[m]['ci95_actor']}  → {'bền' if robust else 'phụ thuộc cách rút'}")
    for a, r in EXTRA:
        res["extra"][f"{a}-{r}"] = contrast(a, r)
    ratio = {s: float(np.median([p[p['measure']][f"sd_{s}"] / p[p['measure']]["sd_face"] for p in res["prereg"]]))
             for s in ("dyad", "actor")}
    res["median_sd_ratio_vs_face"] = ratio
    say(f"trung vị tỉ số độ lệch chuẩn so với rút theo người mặt: {ratio}")
    say(f"xong ({time.time() - t0:.0f} s)")
    json.dump(res, open(OUT / "actorboot.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
