"""NESTFUSER-01: ablation bộ trộn F1–F7 dưới thủ tục lồng (luật: README.md, ghi 12/12 trước khi tính).

    python Experiment/NESTFUSER-01/run.py      # máy, dưới 10 phút; cần output NL/NI/NX 1–5 của NESTSTACK-01

Bộ trộn của fold k học trên ô tiếng Anh của bảng OOF trong (NL{k} / NI{k} / NX{k}), chấm hàng fold k của bảng OOF gốc;
mỗi biến thể dùng đúng tham số f1_fit / rfx_fit của FUSERABL-01.
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "Experiment"
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FA = load_mod("fuserabl01", EXP / "FUSERABL-01/run.py")
METHOD, NG, G = FA.METHOD, FA.NG, FA.G
MO = ("OOF4", "M_MAV", "OOF4_ng", "OOF4_g")
F1_KEYS, RFX_KEYS = ("f1_mode", "C", "drop", "oracle"), ("products", "pooled", "oracle")


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    S = load_mod("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    S.ensure_root()
    ns = S.load_nb32()
    oof, boot = ns["oof"], ns["boot_oof"]
    GROUPS, EN = ns["GROUPS"], ns["EN_CELLS"]
    f1_fit, rfx_fit = ns["f1_fit"], ns["rfx_fit"]
    H7S = [s for s in ns["ALL_STREAMS"] if s not in GROUPS["ImageBind"]]
    folds = sorted(oof["fold"].unique())

    inner = {}
    for k in folds:
        fo = {"rfx": S.arm_folder(f"NL{k}", "rfx"), "ca": S.arm_folder(f"NI{k}", "ca"), "f1": S.arm_folder(f"NX{k}", "f1")}
        assert all(p is not None for p in fo.values()), (k, fo)
        t = ns["merged"](fo, "oof")
        assert set(t["fold"].unique()) == set(folds) - {k}, (k, sorted(t["fold"].unique()))
        inner[k] = t[t["cell"].isin(EN)].reset_index(drop=True)
        for c, p in (("true_pf", "face_person"), ("true_pv", "voice_person")):   # như cell 2 của notebook 32
            inner[k][c] = (inner[k][p].map(ns["gender_of"]) == "M").astype(float)
    held = {k: (oof["fold"] == k).to_numpy() for k in folds}
    print(f"bảng trong xong ({time.time() - t0:.0f} s)", flush=True)

    def nested(kw):
        w = kw.get("w", 0.5)
        fk = {"mode" if a == "f1_mode" else a: kw[a] for a in F1_KEYS if a in kw}
        rk = {a: kw[a] for a in RFX_KEYS if a in kw}
        s = np.full(len(oof), np.nan)
        for k in folds:
            fi = f1_fit(inner[k], H7S, **fk)
            fr = rfx_fit(inner[k], H7S, **rk)
            x = oof[held[k]]
            s[held[k]] = 2 * ((1 - w) * fi(x) + w * fr(x))
        assert np.isfinite(s).all()
        return s

    variants = {"base": dict()} | {k: kw for k, (_, kw) in (FA.ARMS | FA.DESC).items()}
    NC = {}
    for k, kw in variants.items():
        NC[k] = nested(kw)
        print(f"  {k} xong ({time.time() - t0:.0f} s)", flush=True)

    NN = pd.read_parquet(EXP / "NESTSTACK-01/out/nested_oof.parquet")
    assert (NN["key"].to_numpy() == oof["key"].to_numpy()).all()
    chk = float(np.abs(NC["base"] - NN["S1111111"].to_numpy(float)).max())
    print(f"kiểm gốc lồng với NESTSTACK-01: {chk:.2e}", flush=True)
    assert chk <= 1e-9, chk

    XC = pd.read_parquet(EXP / "FUSERABL-01/out/fuser_scores_oof.parquet")
    assert (XC["key"].to_numpy() == oof["key"].to_numpy()).all()
    pd.DataFrame({"key": oof["key"].to_numpy(), **{f"nested:{k}": v for k, v in NC.items()}}).to_parquet(
        OUT / "nested_fuser_scores_oof.parquet", index=False)

    memo = {}

    def st(tag, s):
        if tag not in memo:
            po = estim.boot_eers(boot, s, METHOD, unit=True).iloc[0].copy()
            bo = estim.boot_eers(boot, s, METHOD)
            po["OOF4_ng"], po["OOF4_g"] = po[NG].mean(), po[G].mean()
            bo["OOF4_ng"], bo["OOF4_g"] = bo[NG].mean(axis=1), bo[G].mean(axis=1)
            memo[tag] = (po, bo)
        return memo[tag]

    def diff(A, R, m):
        return A[0][m] - R[0][m], (A[1][m] - R[1][m]).to_numpy()

    Nb, Xb = st("N:base", NC["base"]), st("X:base", XC["fuser:base"].to_numpy(float))
    res = {"method": METHOD, "n_boot": int(len(Nb[1])), "check_base": chk,
           "base": {"nested": {m: float(Nb[0][m]) for m in MO}, "cross": {m: float(Xb[0][m]) for m in MO}},
           "variants": {}}
    for k in variants:
        if k == "base":
            continue
        An, Ax = st(f"N:{k}", NC[k]), st(f"X:{k}", XC[f"fuser:{k}"].to_numpy(float))
        row = {"label": (FA.ARMS | FA.DESC)[k][0], "nested": {}, "cross": {}, "nested_minus_cross": {}}
        for m in MO:
            pn, bn = diff(An, Nb, m)
            px, bx = diff(Ax, Xb, m)
            row["nested"][m] = estim.summarize(pn, bn)
            row["cross"][m] = estim.summarize(px, bx)
            row["nested_minus_cross"][m] = estim.summarize(pn - px, bn - bx)
        res["variants"][k] = row

    changed = [(k, m, r["cross"][m]["verdict"], r["nested"][m]["verdict"])
               for k, r in res["variants"].items() if k in FA.ARMS for m in ("OOF4", "M_MAV")
               if r["cross"][m]["verdict"] != r["nested"][m]["verdict"]]
    f4 = [res["variants"]["F4"]["nested"][m]["verdict"] for m in ("OOF4", "M_MAV")]
    res["read"] = {"changed_labels": changed,
                   "rule": "L1" if not changed else "L2",
                   "L3_F4_harm_nested": "harm" in f4,
                   "max_abs_nested_minus_cross": max(abs(r["nested_minus_cross"][m]["delta"])
                                                     for r in res["variants"].values() for m in ("OOF4", "M_MAV"))}
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
    lines = [f"gốc lồng {res['base']['nested']} | học chéo {res['base']['cross']} | kiểm {chk:.1e}"]
    for k, r in res["variants"].items():
        lines.append(f"{k:7s} {r['label'][:40]:40s} lồng OOF4 {f(r['nested']['OOF4'])} MAV {f(r['nested']['M_MAV'])} | "
                     f"học chéo OOF4 {f(r['cross']['OOF4'])} MAV {f(r['cross']['M_MAV'])} | "
                     f"lồng−chéo {r['nested_minus_cross']['OOF4']['delta']:+.2f} / {r['nested_minus_cross']['M_MAV']['delta']:+.2f}")
    lines.append(f"đọc: {res['read']}")
    lines.append(f"xong ({res['seconds']:.0f} s)")
    (HERE / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
