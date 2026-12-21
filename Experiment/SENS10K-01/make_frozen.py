"""SENS10K-01, bước chuẩn bị S5: dựng lại điểm che đông cứng lồng của NESTSUB-01 (NESTSUB không lưu cột này).

    python Experiment/SENS10K-01/make_frozen.py     # máy, vài phút; cần ổ E: (NL/NI/NX 1–5 của NESTSTACK-01)

Chép nguyên phần "che đông cứng lồng" của Experiment/NESTSUB-01/run.py (dòng 62–86 bảng trong, 145–199 bộ trộn + che),
không đổi phép tính. Kiểm: che rỗng = hệ lồng đủ (S1111111 của NESTSUB-01) ≤ 1e-8.
→ out/nested_frozen_oof.parquet (key + frz:<nhóm G7_EN>).
"""
import importlib.util, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[0]
OUT = HERE / "out"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    S01 = load_mod("subset01", EXP / "SUBSET-01/run.py")
    G7, G7_EN = S01.G7, S01.G7_EN
    S = load_mod("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    S.ensure_root()
    ns = S.load_nb32()
    oof = ns["oof"]
    GROUPS, EN = ns["GROUPS"], ns["EN_CELLS"]
    f1_design, rfx_design = ns["f1_design"], ns["rfx_design"]
    NC_F1, NC_RFX = len(ns["F1_CONDITIONS"]), len(ns["RFX_CONDITIONS"])
    H7S = [s for s in ns["ALL_STREAMS"] if s not in GROUPS["ImageBind"]]
    folds = sorted(oof["fold"].unique())
    inner = {}
    for k in folds:
        fo = {"rfx": S.arm_folder(f"NL{k}", "rfx"), "ca": S.arm_folder(f"NI{k}", "ca"), "f1": S.arm_folder(f"NX{k}", "f1")}
        assert all(p is not None for p in fo.values()), (k, fo)
        t = ns["merged"](fo, "oof")
        assert set(t["fold"].unique()) == set(folds) - {k}, (k, sorted(t["fold"].unique()))
        inner[k] = t[t["cell"].isin(EN)].reset_index(drop=True)
        print(f"fold {k}: bảng trong {len(t)} hàng, tiếng Anh {len(inner[k])} ({time.time() - t0:.0f} s)", flush=True)
    held = {k: (oof["fold"] == k).to_numpy() for k in folds}

    f1_cols = [s for s in ns["Z_F1"] if s in H7S]
    g_cols, ng_cols = [s for s in ns["RFX_G"] if s in H7S], [s for s in ns["RFX_NG"] if s in H7S]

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
        return [j for i, s in enumerate(f1_cols) if s in drop for j in [i] + [nz + NC_F1 + i * NC_F1 + q for q in range(NC_F1)]]

    def rfx_mask(cols, drop, products):
        n = len(cols)
        return [j for i, s in enumerate(cols) if s in drop
                for j in [i] + ([n + NC_RFX + i * NC_RFX + q for q in range(NC_RFX)] if products else [])]

    def fuser(train):
        f1 = fit(f1_design(train, f1_cols, "caif"), train["label"])
        parts = {}
        for p, cols, prod in (("g", g_cols, False), ("ng", ng_cols, True)):
            d = train[train["protocol"] == p]
            parts[p] = (cols, prod, fit(rfx_design(d, cols, prod), d["label"]))
        return f1, parts

    def fz_score(fz, s, drop):
        f1, parts = fz
        F = masked(*f1, f1_design(s, f1_cols, "caif"), f1_mask(drop))
        H = np.zeros(len(s))
        for p, (cols, prod, (sc, model)) in parts.items():
            m = (s["protocol"] == p).to_numpy()
            if m.any():
                H[m] = masked(sc, model, rfx_design(s[m], cols, prod), rfx_mask(cols, drop, prod))
        return F + H

    fz = {k: fuser(inner[k]) for k in folds}

    def frozen(drop):
        so = np.zeros(len(oof))
        for k in folds:
            so[held[k]] = fz_score(fz[k], oof[held[k]], drop)
        return so

    NN = pd.read_parquet(EXP / "NESTSUB-01/out/nested_subsets_oof.parquet", columns=["key", S01.col((1,) * 7)])
    assert (NN["key"].to_numpy() == oof["key"].to_numpy()).all()
    chk = float(np.abs(frozen(set()) - NN[S01.col((1,) * 7)].to_numpy(float)).max())
    print(f"kiểm che rỗng = hệ lồng đủ của NESTSUB-01: {chk:.2e}", flush=True)
    assert chk <= 1e-8, chk
    out = {"key": oof["key"].to_numpy()} | {f"frz:{ge}": frozen(set(GROUPS[g])) for g, ge in zip(G7, G7_EN)}
    pd.DataFrame(out).to_parquet(OUT / "nested_frozen_oof.parquet", index=False)
    print(f"→ {OUT / 'nested_frozen_oof.parquet'} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
