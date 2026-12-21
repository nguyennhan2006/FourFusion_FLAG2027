"""SENS10K-01: dựng gói bảng điểm cho Kaggle CPU (riêng tư; chỉ điểm và mã người dạng chuỗi, không ảnh / giọng).

    python Experiment/SENS10K-01/make_frozen.py   # trước: điểm che đông cứng lồng (S5)
    python Experiment/SENS10K-01/pack.py          # → D:/FLAG2027_sens10k_pack/

Gói đi kèm gói <owner>/flag2027-p2review-p (oof / dev / scores_* / ispa_systems / estim / fuser_core). Ở đây chỉ thêm các
cột mà sáu thí nghiệm nguồn tính ở máy rồi không đưa vào gói p2review, cùng số của nguồn để kiểm nối dây. Mọi cột được kiểm
khớp thứ tự cặp với gói p2review.
"""
import itertools, json, shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "Experiment"
P2R = Path("D:/FLAG2027_p2review_pack")
DST = Path("D:/FLAG2027_sens10k_pack")
G7_EN = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]
P_IDX, I_IDX = [0, 2, 6], [1, 3, 4, 5, 6]
bstr = lambda b: "".join(str(x) for x in b)
J = lambda p: json.load(open(p, encoding="utf-8"))


def main():
    DST.mkdir(exist_ok=True)
    oof = pd.read_parquet(P2R / "oof.parquet", columns=["key", "face_person", "voice_person"])
    dev = pd.read_parquet(P2R / "dev.parquet", columns=["key", "face_person", "voice_person"])
    SO = pd.read_parquet(P2R / "scores_oof.parquet")
    SD = pd.read_parquet(P2R / "scores_dev.parquet")
    key = oof["key"].to_numpy()
    same = lambda df: (df["key"].to_numpy() == key).all()

    # ---- cột OOF thêm ----
    out = {"key": key}
    changed = [b for b in itertools.product([0, 1], repeat=7)
               if not any(b[i] for i in P_IDX) or not any(b[i] for i in I_IDX)]
    assert len(changed) == 19
    sub = pd.read_parquet(EXP / "SUBSET-01/out/subsets_oof.parquet",
                          columns=["key"] + ["S" + bstr(b) for b in changed if sum(b)] + ["S1100000", "S0111111", "S1111111"])
    assert same(sub)
    for b in changed:
        if sum(b):
            out[f"old:{bstr(b)}"] = sub["S" + bstr(b)].to_numpy(float)
            assert np.abs(out[f"old:{bstr(b)}"] - SO[f"C:{bstr(b)}"].to_numpy(float)).max() > 1e-6, b
    # tập con không đổi: cột cũ = cột C (kiểm vài cột)
    unchanged = {c: float(np.abs(sub["S" + c].to_numpy(float) - SO["C:" + c].to_numpy(float)).max())
                 for c in ("1100000", "0111111", "1111111")}
    assert max(unchanged.values()) <= 1e-12, unchanged
    nf = pd.read_parquet(EXP / "NESTFUSER-01/out/nested_fuser_scores_oof.parquet")
    assert same(nf)
    for k in ["base"] + [f"F{i}" for i in range(1, 8)]:
        out[f"nf:{k}"] = nf[f"nested:{k}"].to_numpy(float)
    na = pd.read_parquet(EXP / "NESTARM-01/out/nestarm_oof.parquet")
    assert same(na)
    for c in na.columns[1:]:
        out[f"na:{c}"] = na[c].to_numpy(float)
    fz = pd.read_parquet(HERE / "out/nested_frozen_oof.parquet")
    assert same(fz)
    for c in fz.columns[1:]:
        out[c] = fz[c].to_numpy(float)
    ns = pd.read_parquet(EXP / "NESTSUB-01/out/nested_subsets_oof.parquet")
    assert same(ns)
    full_drops = ["1111111"] + [bstr(tuple(0 if j == i else 1 for j in range(7))) for i in range(7)]
    chk_nest = max(float(np.abs(ns["S" + c].to_numpy(float) - SO["nest:" + c].to_numpy(float)).max()) for c in full_drops)
    assert chk_nest <= 1e-12, chk_nest
    # cột ISPA: gói p2review có bảng ispa_systems (cùng thứ tự cặp)
    IS = pd.read_parquet(P2R / "ispa_systems.parquet", columns=["key"])
    assert same(IS)
    chk_cross = max(float(np.abs(na[f"cross:{t}|H7s"].to_numpy(float) - SO["base"].to_numpy(float)).max()) for t in ("L00",))
    pd.DataFrame(out).to_parquet(DST / "sens_oof.parquet", index=False)
    print(f"sens_oof: {len(out) - 1} cột; kiểm nest {chk_nest:.1e}; cross L00 − base {chk_cross:.1e}", flush=True)

    # ---- S1: người bị cờ, cặp lượt công thức ----
    ov = pd.read_csv(EXP / "ISPA-FACTOR-01/out/aux_overlap.csv")
    flagged = set(ov.loc[ov["flagged"], "labelled"])
    held = sorted(flagged & (set(dev["face_person"]) | set(dev["voice_person"])))
    lab = sorted(flagged & (set(oof["face_person"]) | set(oof["voice_person"])))
    DEVD = ROOT / "docs/he_thong/r01_dev"
    O = pd.read_parquet(DEVD / "oof_scores.parquet")
    D = pd.read_parquet(DEVD / "dev_scores.parquet")
    assert same(O) and (D["key"].to_numpy() == dev["key"].to_numpy()).all()
    runs = []
    for a in J(DEVD / "dev_all.json")["arms"]:
        if a.get("ref") and f"{a['ref']}|H7s" in O.columns:
            runs.append((a["tag"], a["ref"]))
    chk_runs = max(max(float(np.abs(O[f"{t}|H7s"].to_numpy(float) - SO[f"run:{t}"].to_numpy(float)).max()),
                       float(np.abs(D[f"{t}|H7s"].to_numpy(float) - SD[f"run:{t}"].to_numpy(float)).max()))
                   for r in runs for t in r)
    assert chk_runs <= 1e-12, chk_runs
    print(f"S1: cờ {len(flagged)}, giữ ra {held}, OOF {len(lab)}; {len(runs)} lượt, kiểm cột run {chk_runs:.1e}", flush=True)

    # ---- S6: SpeakingFaces ----
    SXo = pd.read_parquet(EXP / "EXTSF-01/out/score_systems.parquet")
    SX = pd.read_parquet(EXP / "EERPIN-01/out/extsf_official/score_systems.parquet")
    meta = ["key", "cell", "protocol", "label", "face_person", "voice_person"]
    assert SX[meta].equals(SXo[meta])
    syscols = [c for c in SX.columns if "|" in c]
    chk_sx = max(float(np.nanmax(np.abs(SX[c].to_numpy(float) - SXo[c].to_numpy(float)))) for c in syscols)
    assert chk_sx <= 1e-12, chk_sx
    SX[meta + syscols].to_parquet(DST / "sf_sys.parquet", index=False)
    shutil.copy2(EXP / "SFSUB-01/out/sf_subsets.parquet", DST / "sf_subsets.parquet")
    solo = pd.read_parquet(EXP / "SOLO-01/out/score_systems.parquet")
    solo[meta + ["IF3|H6s", "L0x|H6s"]].to_parquet(DST / "solo.parquet", index=False)
    print(f"S6: sf_sys {SX.shape}, kiểm EXTSF gốc = EERPIN {chk_sx:.1e}; solo {solo.shape}", flush=True)

    # ---- số của nguồn (kiểm nối dây) ----
    ext = J(EXP / "EERPIN-01/out/extsf_official/score.json")
    ref = {
        "flag": {"held": held, "lab": lab, "runs": runs},
        "hit": J(EXP / "ISPA-FACTOR-01/out/aux_exclude.json")["labelled_hit"],
        "valdup": J(EXP / "VALDUP-01/out/report.json"),
        "nestarm": J(EXP / "NESTARM-01/out/score.json"),
        "nestfuser": J(EXP / "NESTFUSER-01/out/report.json"),
        "condbase": J(EXP / "CONDBASE-01/out/report.json"),
        "keeponly_K4": J(EXP / "KEEPONLY-01/out/report.json")["K4"],
        "nestsub": J(EXP / "NESTSUB-01/out/report.json"),
        "extsf": {"E": ext["E"], "floors": ext["floors"], "H_src": ext["H_src"]},
        "sfsub": J(EXP / "SFSUB-01/out/report.json"),
        "boot10k": {k: J(EXP / "BOOT10K-01/out/boot10k.json")[k] for k in ("N_BIG", "SEED_BIG", "face", "ispa", "ispa_R")},
    }
    json.dump(ref, open(DST / "sens_ref.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)
    shutil.copy2(HERE / "run.py", DST / "sens10k_run.py")
    for f in sorted(DST.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
