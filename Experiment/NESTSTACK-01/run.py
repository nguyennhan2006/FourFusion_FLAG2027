"""NESTSTACK-01: bộ trộn lồng hoàn toàn cho H7s (luật: README.md, ghi 01/12 trước khi chạy).

    python Experiment/NESTSTACK-01/run.py check   # máy, vài phút: dựng lại H7s học chéo + 7 phép bỏ nhóm, phải trùng SUBSET-01
    python Experiment/NESTSTACK-01/run.py score   # sau khi tải output NL/NI/NX 1–5: H7s lồng, Δ_nest, nhãn, bỏ nhóm lồng

Học chéo (hiện hành): bộ trộn của fold k học trên ô tiếng Anh của bảng OOF gốc ở bốn fold kia (điểm luồng của bốn fold
đó đến từ mô hình đã học trên người của fold k).
Lồng: bộ trộn của fold k học trên ô tiếng Anh của bảng OOF trong của lượt NL{k} / NI{k} / NX{k} (mô hình nền không thấy
người fold k), rồi chấm hàng fold k của bảng gốc (điểm luồng giữ nguyên).
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
EXP = ROOT / "Experiment"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

MARGIN = 0.3
METHOD = "official"
G7 = ["LPCA", "ISPA", "LPCA-độ dài", "XALL sâu", "T3 sâu", "CCA", "Tuổi"]     # thứ tự bit của SUBSET-01
G7_EN = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]
CONFIGS = [None] + G7          # None = H7s đủ; tên nhóm = bỏ nhóm đó
MEAS = ["OOF4", "M_MAV", "OOF_ng", "OOF_g"]


def load():
    spec = importlib.util.spec_from_file_location("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    S.ensure_root()
    return S, S.load_nb32()


def bits(drop):
    return "S" + "".join("0" if g == drop else "1" for g in G7)


def streams(ns, drop):
    H7S = [s for s in ns["ALL_STREAMS"] if s not in ns["GROUPS"]["ImageBind"]]
    gone = set(ns["GROUPS"][drop]) if drop else set()
    return [s for s in H7S if s not in gone]


def fuse(ns, train, test, st):
    # Như system() của notebook 32 cho một fold: hai bộ trộn học trên ô tiếng Anh của `train`, chấm `test`.
    en = train[train["cell"].isin(ns["EN_CELLS"])]
    f = ns["f1_fit"](en, st)
    r = ns["rfx_fit"](en, st)
    F1 = f(test) if f is not None else np.zeros(len(test))
    H6 = r(test) if r is not None else np.zeros(len(test))
    has_rfx = any(s in st for s in ns["RFX_NG"])
    has_f1 = any(s in st for s in ns["Z_F1"])
    w = 0.5
    wr = (w if has_f1 else 1.0) if has_rfx else 0.0
    wf = (1 - w if has_rfx else 1.0) if has_f1 else 0.0
    return 2 * (wf * F1 + wr * H6)


def build(ns, inner_of):
    """inner_of(k) trả bảng học của bộ trộn fold k. Trả DataFrame điểm OOF, một cột cho mỗi cấu hình."""
    oof = ns["oof"]
    out = {bits(d): np.full(len(oof), np.nan) for d in CONFIGS}
    for k in sorted(oof["fold"].unique()):
        held = (oof["fold"] == k).to_numpy()
        train = inner_of(k)
        for d in CONFIGS:
            out[bits(d)][held] = fuse(ns, train, oof[held], streams(ns, d))
    return pd.DataFrame({"key": oof["key"].to_numpy()} | out)


def check():
    t0 = time.time()
    S, ns = load()
    oof = ns["oof"]
    X = build(ns, lambda k: oof[oof["fold"] != k])
    SO = pd.read_parquet(EXP / "SUBSET-01/out/subsets_oof.parquet")
    assert (SO["key"].to_numpy() == X["key"].to_numpy()).all()
    worst = max(float(np.abs(SO[c].to_numpy() - X[c].to_numpy()).max()) for c in X.columns if c != "key")
    print(f"học chéo dựng lại so với SUBSET-01 (8 cấu hình): sai khác lớn nhất {worst:.2e} ({time.time() - t0:.0f} s)")
    assert worst <= 1e-9, worst
    OUT.mkdir(exist_ok=True)
    json.dump({"check_max_abs": worst}, open(OUT / "check.json", "w"), indent=1)


def stats(ns, s):
    boot = ns["boot_oof"]

    def add(df):
        df = df.copy()
        df["OOF_ng"] = df[["ng/v4_en", "ng/en_ext"]].mean(axis=1)
        df["OOF_g"] = df[["g/v4_en", "g/en_ext"]].mean(axis=1)
        return df
    return add(estim.boot_eers(boot, s, METHOD, unit=True)).iloc[0], add(estim.boot_eers(boot, s, METHOD))


def contrast(a, r):
    return {m: estim.summarize(a[0][m] - r[0][m], (a[1][m] - r[1][m]).to_numpy(), MARGIN) for m in MEAS}


def score():
    t0 = time.time()
    S, ns = load()
    oof = ns["oof"]
    folds = sorted(oof["fold"].unique())

    def inner_of(k):
        fo = {"rfx": S.arm_folder(f"NL{k}", "rfx"), "ca": S.arm_folder(f"NI{k}", "ca"), "f1": S.arm_folder(f"NX{k}", "f1")}
        miss = [h for h, p in fo.items() if p is None]
        assert not miss, f"fold {k}: thiếu output {miss}"
        t = ns["merged"](fo, "oof")
        got = set(t["fold"].unique())
        assert got == set(folds) - {k}, (k, got)
        print(f"  fold {k}: bảng trong {len(t)} hàng, fold {sorted(got)} ({', '.join(p.parent.name for p in fo.values())})",
              flush=True)
        return t

    N = build(ns, inner_of)
    SO = pd.read_parquet(EXP / "SUBSET-01/out/subsets_oof.parquet")
    assert (SO["key"].to_numpy() == N["key"].to_numpy()).all()
    OUT.mkdir(exist_ok=True)
    N.to_parquet(OUT / "nested_oof.parquet", index=False)
    print(f"điểm lồng xong ({time.time() - t0:.0f} s); bootstrap ...", flush=True)

    st_n = {d: stats(ns, N[bits(d)].to_numpy(float)) for d in CONFIGS}
    st_c = {d: stats(ns, SO[bits(d)].to_numpy(float)) for d in CONFIGS}
    res = {"base_cross": {m: float(st_c[None][0][m]) for m in MEAS},
           "base_nested": {m: float(st_n[None][0][m]) for m in MEAS},
           "nest_minus_cross": contrast(st_n[None], st_c[None]),
           "drop_one": {}}
    for g, ge in zip(G7, G7_EN):
        res["drop_one"][ge] = {"cross": contrast(st_c[g], st_c[None]), "nested": contrast(st_n[g], st_n[None])}
    # luật chính (README §4)
    d = res["nest_minus_cross"]
    if all(-MARGIN <= d[m]["ci90"][0] and d[m]["ci90"][1] <= MARGIN for m in ("OOF4", "M_MAV")):
        rule = "E"
    elif any(d[m]["delta"] >= MARGIN and d[m]["ci95"][0] > 0 for m in ("OOF4", "M_MAV")):
        rule = "O"
    else:
        rule = "I"
    flips = [ge for ge, x in res["drop_one"].items() if x["cross"]["OOF4"]["verdict"] != x["nested"]["OOF4"]["verdict"]]
    res["rule"], res["drop_one_flips_OOF4"] = rule, flips
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    L = [f"NESTSTACK-01 ({time.strftime('%d/%m %H:%M')}), ước lượng {METHOD}, bootstrap người mặt",
         "H7s học chéo: " + ", ".join(f"{m} {res['base_cross'][m]:.2f}" for m in MEAS),
         "H7s lồng:     " + ", ".join(f"{m} {res['base_nested'][m]:.2f}" for m in MEAS), "Δ_nest = lồng − học chéo:"]
    for m in MEAS:
        x = d[m]
        L.append(f"  {m:7s} {x['delta']:+.3f}  CI95 {x['ci95']}  CI90 {x['ci90']}  {x['verdict']}")
    L.append(f"Luật chính: {rule}")
    L.append("Bỏ một nhóm, OOF4 (học chéo → lồng):")
    for ge, x in res["drop_one"].items():
        c, n = x["cross"]["OOF4"], x["nested"]["OOF4"]
        L.append(f"  {ge:11s} {c['delta']:+.2f} {c['ci95']} {c['verdict']:8s} → {n['delta']:+.2f} {n['ci95']} {n['verdict']}")
    L.append(f"Đổi nhãn: {len(flips)}/7 {flips}")
    (OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"check": check, "score": score}[sys.argv[1]]()
