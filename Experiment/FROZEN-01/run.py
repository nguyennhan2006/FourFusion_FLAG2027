"""FROZEN-01: bỏ nhóm giữ nguyên bộ trộn (che đầu vào chuẩn hoá về 0) so với học lại bộ trộn (luật: README.md, ghi 01/12).

    python Experiment/FROZEN-01/run.py     # máy, vài phút; cần Experiment/SUBSET-01/out/subsets_{oof,dev}.parquet

Ra out/frozen.json, out/report.txt.
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402
_spec = importlib.util.spec_from_file_location("subset01", ROOT / "Experiment/SUBSET-01/run.py")
subset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(subset)

METHOD = "official"
MARGIN = 0.3


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    ns = subset.load_ns()
    oof, dev, boot_oof, boot_dev, GROUPS = ns["oof"], ns["dev"], ns["boot_oof"], ns["boot_dev"], ns["GROUPS"]
    Z_F1, RFX_G, RFX_NG, EN = ns["Z_F1"], ns["RFX_G"], ns["RFX_NG"], ns["EN_CELLS"]
    f1_design, rfx_design, NC_F1 = ns["f1_design"], ns["rfx_design"], len(ns["F1_CONDITIONS"])
    NC_RFX = len(ns["RFX_CONDITIONS"])
    H7S = [s for s in ns["ALL_STREAMS"] if s not in GROUPS["ImageBind"]]
    f1_cols = [s for s in Z_F1 if s in H7S]
    g_cols, ng_cols = [s for s in RFX_G if s in H7S], [s for s in RFX_NG if s in H7S]

    def fit(X, y):
        sc = StandardScaler().fit(X)
        return sc, LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X), y)

    def masked(sc, model, X, cols_zero):
        Zs = sc.transform(X)
        if cols_zero:
            Zs[:, cols_zero] = 0.0
        return model.decision_function(Zs)

    def f1_mask(drop):
        nz = len(f1_cols)
        out = []
        for i, s in enumerate(f1_cols):
            if s in drop:
                out += [i] + [nz + NC_F1 + i * NC_F1 + k for k in range(NC_F1)]
        return out

    def rfx_mask(cols, drop, products):
        n = len(cols)
        out = []
        for i, s in enumerate(cols):
            if s in drop:
                out += [i] + ([n + NC_RFX + i * NC_RFX + k for k in range(NC_RFX)] if products else [])
        return out

    def fuser(train):
        f1 = fit(f1_design(train, f1_cols, "caif"), train["label"])
        parts = {}
        for p, cols, prod in (("g", g_cols, False), ("ng", ng_cols, True)):
            d = train[train["protocol"] == p]
            parts[p] = (cols, prod, fit(rfx_design(d, cols, prod), d["label"]))
        return f1, parts

    def score(fz, s, drop):
        f1, parts = fz
        F = masked(*f1, f1_design(s, f1_cols, "caif"), f1_mask(drop))
        H = np.zeros(len(s))
        for p, (cols, prod, (sc, model)) in parts.items():
            m = (s["protocol"] == p).to_numpy()
            if m.any():
                H[m] = masked(sc, model, rfx_design(s[m], cols, prod), rfx_mask(cols, drop, prod))
        return 2 * (0.5 * F + 0.5 * H)

    english = oof["cell"].isin(EN).to_numpy()
    folds = sorted(oof["fold"].unique())
    fz_fold = {k: fuser(oof[~(oof["fold"] == k).to_numpy() & english]) for k in folds}
    fz_full = fuser(oof[english])
    say(f"học bộ trộn đủ luồng: {len(folds)} fold + toàn bộ ({time.time() - t0:.0f} s)")

    def frozen(drop):
        so = np.zeros(len(oof))
        for k in folds:
            held = (oof["fold"] == k).to_numpy()
            so[held] = score(fz_fold[k], oof[held], drop)
        return so, score(fz_full, dev, drop)

    SO = pd.read_parquet(ROOT / "Experiment/SUBSET-01/out/subsets_oof.parquet")
    SD = pd.read_parquet(ROOT / "Experiment/SUBSET-01/out/subsets_dev.parquet")
    full = subset.col((1,) * 7)
    b_o, b_d = frozen(set())
    chk = max(float(np.abs(b_o - SO[full]).max()), float(np.abs(b_d - SD[full]).max()))
    say(f"kiểm không che so với system(): sai khác lớn nhất {chk:.2e}")
    assert chk <= 1e-8, chk
    memo = {}

    def st(name, so, sd):
        if name not in memo:
            memo[name] = dict(po=estim.boot_eers(boot_oof, so, METHOD, unit=True).iloc[0], bo=estim.boot_eers(boot_oof, so, METHOD),
                              pd=estim.boot_eers(boot_dev, sd, METHOD, unit=True).iloc[0], bd=estim.boot_eers(boot_dev, sd, METHOD))
        return memo[name]

    def diff(A, R, m):
        part = "d" if m == "VAL4" else "o"
        return A[f"p{part}"][m] - R[f"p{part}"][m], (A[f"b{part}"][m] - R[f"b{part}"][m]).to_numpy()

    base = st("base", SO[full].to_numpy(float), SD[full].to_numpy(float))
    res = {"method": METHOD, "check_max_abs": chk, "groups": {}}
    for i, g in enumerate(subset.G7):
        drop = set(GROUPS[g])
        fo, fd = frozen(drop)
        c = subset.col(tuple(0 if j == i else 1 for j in range(7)))
        F = st(f"frozen:{g}", fo, fd)
        R = st(f"refit:{g}", SO[c].to_numpy(float), SD[c].to_numpy(float))
        x = {}
        for m in ("OOF4", "M_MAV", "VAL4"):
            dfp, dfb = diff(F, base, m)
            drp, drb = diff(R, base, m)
            fr, rf = estim.summarize(dfp, dfb), estim.summarize(drp, drb)
            cp = estim.summarize(dfp - drp, dfb - drb)
            if cp["delta"] >= MARGIN and cp["ci95"][0] > 0:
                reading = "fuser recovers"
            elif -MARGIN <= fr["ci90"][0] and fr["ci90"][1] <= MARGIN:
                reading = "little use"
            else:
                reading = "inconclusive"
            x[m] = {"frozen": fr, "refit": rf, "compensation": cp, "reading": reading}
        name = subset.G7_EN[i]
        res["groups"][name] = x
        say(f"{name:10s} " + " | ".join(
            f"{m}: giữ {x[m]['frozen']['delta']:+.2f} học lại {x[m]['refit']['delta']:+.2f} bù {x[m]['compensation']['delta']:+.2f} "
            f"{x[m]['compensation']['ci95']} → {x[m]['reading']}" for m in ("OOF4", "M_MAV")) + f" ({time.time() - t0:.0f} s)")
    json.dump(res, open(OUT / "frozen.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
