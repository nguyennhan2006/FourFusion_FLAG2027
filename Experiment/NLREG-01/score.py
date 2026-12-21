"""NLREG-01: chấm các nhánh theo luật README §3–§4 (viết 29/11, trước khi có kết quả).

    python Experiment/NLREG-01/score.py        # máy; nhánh chưa có output thì bỏ qua

Dùng tiện ích của ISPA-FACTOR-01/score.py (dựng H7s bằng cell 1–2 notebook 32, tìm output nhánh ở E:/FLAG2027_r01_outputs).
Thước đo chính: luồng LPCA đứng riêng (`t3`, cột `lpca` sau khi ghép); phụ: H7s. Các hàm boot_table / measure / delta /
verdict được SHARE-01/score.py dùng lại.
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
_spec = importlib.util.spec_from_file_location("ispa_score", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
IS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IS)
IS.OUT = OUT                                   # notebook 32 ghi vào OUT/nb32
TAGS = ["L00", "L01", "N01", "N10", "N11", "N20", "N21"]
CONTRASTS = [("C1", ("N01",), ("L00",), "dừng sớm riêng (tuyến tính)"),
             ("C2", ("N10",), ("L00",), "phần dư, điều chuẩn chuẩn"),
             ("C3", ("N11",), ("N01",), "phần dư khi đã dừng sớm"),
             ("C4", ("N20",), ("L00",), "tháp, điều chuẩn chuẩn"),
             ("C5", ("N21",), ("N01",), "tháp khi đã dừng sớm"),
             ("C6", ("N11", "L00"), ("N01", "N10"), "tương tác phần dư × dừng sớm"),
             ("C7", ("N21", "L00"), ("N01", "N20"), "tương tác tháp × dừng sớm"),
             ("sàn", ("L01",), ("L00",), "sàn seed")]


def boot_table(S, hit):
    """Bộ mẫu bootstrap theo ô: người mặt (chính) và dyadic (mặt × giọng độc lập), như ISPA-FACTOR-01."""
    rng = np.random.default_rng(IS.SEED)
    B = {}
    for c, p in IS.CELLS:
        m = ((S["cell"] == c) & (S["protocol"] == p)).to_numpy()
        fp, vp = S.loc[m, "face_person"].to_numpy(), S.loc[m, "voice_person"].to_numpy()
        P = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(range(len(P)), index=P)
        fi, vi = ix[fp].to_numpy(), ix[vp].to_numpy()
        Fp = np.unique(fp)
        fx = pd.Series(range(len(Fp)), index=Fp)[fp].to_numpy()
        face = rng.multinomial(len(Fp), np.full(len(Fp), 1 / len(Fp)), size=IS.N_BOOT)[:, fx].astype(float)
        d1 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=IS.N_BOOT)
        d2 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=IS.N_BOOT)
        clean = ~(np.isin(fp, list(hit)) | np.isin(vp, list(hit)))
        B[(c, p)] = dict(m=m, y=S.loc[m, "label"].to_numpy(float), face=face, dyad=(d1[:, fi] * d2[:, vi]).astype(float), clean=clean)
    return B


def make_measure(S, B):
    memo = {}

    def cell(col, c, p):
        k = (col, c, p)
        if k not in memo:
            b = B[(c, p)]
            s = S[col].to_numpy(float)[b["m"]]
            memo[k] = dict(point=IS.eer_w(s, b["y"], np.ones(len(s))),
                           clean=IS.eer_w(s[b["clean"]], b["y"][b["clean"]], np.ones(int(b["clean"].sum()))),
                           face=np.array([IS.eer_w(s, b["y"], w) for w in b["face"]]),
                           dyad=np.array([IS.eer_w(s, b["y"], w) for w in b["dyad"]]))
        return memo[k]

    def measure(col, mname):
        parts = [cell(col, c, p) for c, p in IS.MEASURES[mname]]
        return {k: np.mean([x[k] for x in parts], axis=0) for k in ("point", "clean", "face", "dyad")}
    return measure


def delta(measure, plus, minus, mname, system):
    """Σ cột cộng − Σ cột trừ (một cột mỗi bên = tương phản thường; hai cột = tương tác)."""
    A = [measure(f"{t}|{system}", mname) for t in plus]
    R = [measure(f"{t}|{system}", mname) for t in minus]
    d = {k: sum(a[k] for a in A) - sum(r[k] for r in R) for k in A[0]}
    return {"delta": float(d["point"]), "clean": float(d["clean"]),
            "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
            "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
            "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist(),
            "mde": float(2.8 * np.nanstd(d["face"]))}


def verdict(x, fl):
    lo, hi = x["ci95"]
    dlo, dhi = x["ci95_dyad"]
    big = abs(x["delta"]) >= max(IS.MARGIN, 2 * fl) and (lo > 0 or hi < 0)
    if big and (dlo > 0 or dhi < 0) and np.sign(x["clean"]) == np.sign(x["delta"]):
        return "có tác động"
    if big:
        return "chưa kết luận (nhạy với cách rút / người trùng)"
    if -IS.MARGIN <= x["ci90"][0] and x["ci90"][1] <= IS.MARGIN:
        return "không tác động (tương đương ±0.3)"
    return "chưa kết luận"


def setup():
    OUT.mkdir(exist_ok=True)
    IS.ensure_root()
    ns = IS.load_nb32()
    assert ns["use_arm_controls"], "relay abl phải có I00 / L00 / X00"
    H7S = [s for s in ns["ALL_STREAMS"] if s not in ns["GROUPS"]["ImageBind"]]
    hit = set(json.load(open(ROOT / "Experiment/ISPA-FACTOR-01/out/aux_exclude.json", encoding="utf-8"))["labelled_hit"])
    return ns, H7S, hit


def main():
    t0 = time.time()
    ns, H7S, hit = setup()
    base = ns["oof"]
    cache = OUT / "score_systems.parquet"
    S = pd.read_parquet(cache) if cache.exists() else base[["key", "cell", "protocol", "label", "face_person", "voice_person"]].copy()
    found = {}
    for tag in TAGS:
        folder = ns["base_folders"]["rfx"] if tag == "L00" else IS.arm_folder(tag, "rfx")
        if folder is None:
            print(f"  {tag}: chưa có output", flush=True)
            continue
        found[tag] = str(folder)
        if f"{tag}|H7s" in S.columns:
            continue
        fo = dict(ns["base_folders"])
        fo["rfx"] = folder
        o, d = ns["merged"](fo, "oof"), ns["merged"](fo, "dev")
        assert (o["key"].to_numpy() == base["key"].to_numpy()).all(), f"{tag}: thứ tự cặp thử khác gốc"
        assert np.isfinite(o["lpca"]).all(), f"{tag}: luồng LPCA có NaN"
        S[f"{tag}|t3"] = o["lpca"].to_numpy()
        S[f"{tag}|H7s"] = ns["system"](o, d, H7S)["H7"][0]
        S.to_parquet(cache, index=False)
        print(f"  {tag}: xong ({time.time() - t0:.0f} s)", flush=True)
    measure = make_measure(S, boot_table(S, hit))
    res, lines = {"found": found, "contrasts": {}}, []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    say(f"Nhánh có output: {', '.join(found)}")
    for tag in found:
        m = measure(f"{tag}|t3", "M_OOF4")
        say(f"  {tag} t3 đứng riêng OOF4 {m['point']:.2f} [{np.percentile(m['face'], 2.5):.2f}, {np.percentile(m['face'], 97.5):.2f}]")
    for system in ("t3", "H7s"):
        for code, plus, minus, q in CONTRASTS:
            if not set(plus + minus) <= set(found):
                continue
            for mname in ("M_OOF4", "M_MAV"):
                fl = abs(delta(measure, ("L01",), ("L00",), mname, system)["delta"]) if {"L00", "L01"} <= set(found) else 0.142
                x = delta(measure, plus, minus, mname, system)
                x["floor"], x["verdict"] = fl, verdict(x, fl)
                res["contrasts"][f"{code}|{system}|{mname}"] = x
                say(f"{code} [{q}] {system} {mname}: Δ {x['delta']:+.2f} CI95 [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] "
                    f"dyad [{x['ci95_dyad'][0]:+.2f}, {x['ci95_dyad'][1]:+.2f}] CI90 [{x['ci90'][0]:+.2f}, {x['ci90'][1]:+.2f}] "
                    f"sạch {x['clean']:+.2f} sàn {fl:.3f} → {x['verdict']}")
    C = res["contrasts"]
    h3 = [c for c in ("C3", "C5") if C.get(f"{c}|t3|M_OOF4", {}).get("verdict") == "có tác động" and C[f"{c}|t3|M_OOF4"]["delta"] < 0]
    res["H3"] = {"ung_ho": bool(h3), "nhanh": h3,
                 "co_ich_cho_he": [c for c in h3 if C.get(f"{c}|H7s|M_OOF4", {}).get("verdict") == "có tác động"
                                   and C[f"{c}|H7s|M_OOF4"]["delta"] < 0]}
    say(f"H3: {res['H3']} ({time.time() - t0:.0f} s)")
    (OUT / "score_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
