"""CALIB-01: Cllr, Cllr sau affine học chéo, minCllr (PAV) của H7s và các biến thể; luật ở README.md.

Chạy ở máy (khoảng vài phút): python Experiment/CALIB-01/run.py
Đọc gói D:/FLAG2027_p2review_pack (BOOT10K-01) và D:/FLAG2027_revstat_pack (REVSTAT-01).
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

PACK, REV = Path("D:/FLAG2027_p2review_pack"), Path("D:/FLAG2027_revstat_pack")
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(PACK))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
MARGINS = (0.01, 0.02)
LOG2 = np.log(2)

oof, dev = pd.read_parquet(PACK / "oof.parquet"), pd.read_parquet(PACK / "dev.parquet")
SO = pd.read_parquet(PACK / "scores_oof.parquet").set_index("key").reindex(oof["key"])
SD = pd.read_parquet(PACK / "scores_dev.parquet").set_index("key").reindex(dev["key"])
NS = pd.read_parquet(REV / "nested_subsets_oof.parquet").set_index("key").reindex(oof["key"])
FO = pd.read_parquet(REV / "fuser_scores_oof.parquet").set_index("key").reindex(oof["key"])
FD = pd.read_parquet(REV / "fuser_scores_dev.parquet").set_index("key").reindex(dev["key"])
assert not SO.isna().any().any() and not NS.isna().any().any()

G7 = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]
DROP_BITS = {g: "".join("0" if j == i else "1" for j in range(7)) for i, g in enumerate(G7)}
MEAS_OOF = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"]}
MEAS_DEV = {"VAL4": ["ng/En", "g/En", "ng/Ur", "g/Ur"]}
FUSER = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "w0.3", "w0.4", "w0.6", "w0.7", "C0.1", "C10.0", "oracle"]

# (tên, cột OOF, cột OOF dùng để học affine cho held-out, cột held-out, tham chiếu)
VARIANTS = [("H7s (cross-fitted)", SO["base"], SO["base"], SD["base"], None),
            ("H7s (nested)", SO["nest:1111111"], SO["base"], SD["base"], None)]
for f in FUSER:
    src = SO if f"fuser:{f}" in SO else FO
    dsrc = SD if f"fuser:{f}" in SD else FD
    VARIANTS.append((f"fuser {f}", src[f"fuser:{f}"], src[f"fuser:{f}"], dsrc[f"fuser:{f}"], "H7s (cross-fitted)"))
for g in G7:
    VARIANTS.append((f"remove {g}", SO[f"nest:{DROP_BITS[g]}"], SO[f"drop:{g}"], SD[f"drop:{g}"], "H7s (nested)"))
VARIANTS.append(("keep two cosines", NS["S1100000"], SO["C:1100000"], SD["C:1100000"], "H7s (nested)"))
VARIANTS.append(("conditions only", NS["S0000000"], SO["C:0000000"], SD["C:0000000"], "H7s (nested)"))

y_oof, y_dev = oof["label"].to_numpy(float), dev["label"].to_numpy(float)
english = oof["cell"].isin(FC.EN_CELLS).to_numpy()
folds = oof["fold"].to_numpy()


def affine(train_s, train_y):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(train_s[:, None], train_y)
    return lambda s: m.decision_function(np.asarray(s)[:, None])


def calibrate_oof(s):
    out = np.zeros_like(s)
    for k in np.unique(folds):
        held = folds == k
        out[held] = affine(s[~held & english], y_oof[~held & english])(s[held])
    return out


def per_person(boot, s, y):
    # tổng tổn thất log₂ và số cặp theo người mặt, cho từng ô: (ô → 4 vectơ độ dài số người)
    npers = boot.counts.shape[1]
    res = {}
    for name, m in boot.groups:
        idx = np.flatnonzero(m)
        p, sc, yy = boot.pidx[idx], s[idx], y[idx]
        lt = np.logaddexp(0, -sc) / LOG2
        ln = np.logaddexp(0, sc) / LOG2
        res[name] = (np.bincount(p, lt * yy, npers), np.bincount(p, yy, npers),
                     np.bincount(p, ln * (1 - yy), npers), np.bincount(p, 1 - yy, npers))
    return res


def cllr_draws(boot, s, y, meas):
    agg = per_person(boot, s, y)
    C = boot.counts.astype(np.float64)
    out = {}
    for mname, cells in meas.items():
        vals = []
        for c in cells:
            lt, nt, ln, nn = agg[c]
            vals.append(0.5 * (C @ lt / (C @ nt) + C @ ln / (C @ nn)))
        point = np.mean([0.5 * (agg[c][0].sum() / agg[c][1].sum() + agg[c][2].sum() / agg[c][3].sum()) for c in cells])
        out[mname] = (point, np.mean(vals, axis=0))
    return out


def min_cllr(boot, s, y, meas):
    res = {}
    for name, m in boot.groups:
        idx = np.flatnonzero(m)
        sc, yy = s[idx], y[idx]
        p = IsotonicRegression(out_of_bounds="clip").fit(sc, yy).predict(sc)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        prior = yy.mean()
        llr = np.log(p / (1 - p)) - np.log(prior / (1 - prior))
        res[name] = 0.5 * ((np.logaddexp(0, -llr[yy == 1]) / LOG2).mean() + (np.logaddexp(0, llr[yy == 0]) / LOG2).mean())
    return {mn: float(np.mean([res[c] for c in cells])) for mn, cells in meas.items()}


def eer_point(boot, s, y, meas):
    e = {name: estim.eer_w(s[m], y[m], None, "official") for name, m in boot.groups}
    return {mn: float(np.mean([e[c] for c in cells])) for mn, cells in meas.items()}


def label(d, lo95, hi95, lo90, hi90, margin):
    if d >= margin and lo95 > 0:
        return "loss"
    if d <= -margin and hi95 < 0:
        return "gain"
    if lo90 > -margin and hi90 < margin:
        return "eq."
    return "inc."


print(f"[calib] {len(VARIANTS)} biến thể, {NB} lần rút người mặt seed 1", flush=True)
BO, BD = FC.Boot(oof, "oof", NB, 1), FC.Boot(dev, "dev", NB, 1)
R = {}
for name, so, so_aff, sd, ref in VARIANTS:
    so, so_aff, sd = so.to_numpy(float), so_aff.to_numpy(float), sd.to_numpy(float)
    so_cal = calibrate_oof(so)
    sd_cal = affine(so_aff[english], y_oof[english])(sd)
    r = {"ref": ref}
    for kind, boot, raw, cal, y, meas in (("oof", BO, so, so_cal, y_oof, MEAS_OOF), ("dev", BD, sd, sd_cal, y_dev, MEAS_DEV)):
        r[kind] = {"raw": cllr_draws(boot, raw, y, meas), "cal": cllr_draws(boot, cal, y, meas),
                   "min": min_cllr(boot, raw, y, meas), "eer": eer_point(boot, raw, y, meas)}
    R[name] = r
    o = r["oof"]
    print(f"  {name:22s} OOF4 EER {o['eer']['OOF4']:6.2f}  Cllr {o['raw']['OOF4'][0]:.3f}  cal {o['cal']['OOF4'][0]:.3f}"
          f"  min {o['min']['OOF4']:.3f} | VAL4 Cllr {r['dev']['raw']['VAL4'][0]:.3f}", flush=True)

rows, summary = [], {}
for name, r in R.items():
    for kind in ("oof", "dev"):
        for mname in r[kind]["raw"]:
            e = {"variant": name, "measure": mname, "eer": r[kind]["eer"][mname], "cllr": r[kind]["raw"][mname][0],
                 "cllr_cal": r[kind]["cal"][mname][0], "min_cllr": r[kind]["min"][mname]}
            e["cal_loss"] = e["cllr"] - e["min_cllr"]
            if r["ref"] is not None:
                q = R[r["ref"]][kind]
                e["d_eer"] = e["eer"] - q["eer"][mname]
                e["d_min"] = e["min_cllr"] - q["min"][mname]
                for part in ("raw", "cal"):
                    d = r[kind][part][mname][0] - q[part][mname][0]
                    dd = r[kind][part][mname][1] - q[part][mname][1]
                    lo95, hi95, lo90, hi90 = np.percentile(dd, [2.5, 97.5, 5, 95])
                    e[f"d_{part}"] = d
                    e[f"d_{part}_ci95"] = [lo95, hi95]
                    e[f"d_{part}_ci90"] = [lo90, hi90]
                    for mg in MARGINS:
                        e[f"lab_{part}_{mg}"] = label(d, lo95, hi95, lo90, hi90, mg)
            rows.append(e)
T = pd.DataFrame(rows)
T.to_csv(OUT / "calib.csv", index=False)
json.dump({"n_boot": NB, "rows": rows}, open(OUT / "calib.json", "w", encoding="utf-8"), indent=1, default=float)

# K2: PAV là cận dưới
bad = T[(T["min_cllr"] > T["cllr_cal"] + 1e-6) | (T["min_cllr"] > T["cllr"] + 1e-6)]
with open(OUT / "report.txt", "w", encoding="utf-8") as fh:
    def w(*a):
        print(*a, flush=True); print(*a, file=fh)
    w(f"CALIB-01: {NB} lần rút người mặt (seed 1); biên δ_C = 0.01 bit (độ nhạy 0.02)")
    w(f"K2 minCllr ≤ Cllr và ≤ Cllr_cal: {'đạt' if bad.empty else 'TRƯỢT ' + str(len(bad))}")
    pd.set_option("display.width", 250)
    cols = ["variant", "measure", "eer", "cllr", "cllr_cal", "min_cllr", "cal_loss", "d_eer", "d_raw", "lab_raw_0.01",
            "d_cal", "lab_cal_0.01", "d_min"]
    w(T[cols].round(4).to_string(index=False))
    for mname in ("OOF4", "M_MAV", "VAL4"):
        h = T[(T["variant"] == "H7s (cross-fitted)") & (T["measure"] == mname)].iloc[0]
        w(f"R1 {mname}: Cllr − Cllr_cal của H7s = {h['cllr'] - h['cllr_cal']:+.4f} bit")
    comp = T[T["variant"].str.startswith(("remove", "keep", "conditions")) & (T["measure"] == "OOF4")]
    w("R3 Spearman(ΔEER, ΔminCllr) thành phần OOF4:", round(comp[["d_eer", "d_min"]].corr("spearman").iloc[0, 1], 3))
