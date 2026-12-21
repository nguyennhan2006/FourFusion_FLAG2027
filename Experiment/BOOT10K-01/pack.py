"""Dựng gói Kaggle CPU chung cho BOOT10K-01 và SUBC-01 (luật: README.md của hai thí nghiệm, ghi 08/12 trước khi chạy).

    python Experiment/BOOT10K-01/pack.py      # máy, vài phút → D:/FLAG2027_p2review_pack/

Gói chỉ có bảng điểm và mã, không ảnh / giọng:
  fuser_core.py      hàm bộ trộn + lớp Boot trích nguyên văn từ notebook 32 (cell 1–2); rfx_fit thêm tham số C (mặc định 1)
  estim.py           ước lượng EER chính thức + bộ rút dùng chung (bản chép paper/p2_analysis/estim.py)
  oof.parquet, dev.parquet           bảng luồng của notebook 32 (cho SUBC-01)
  scores_oof.parquet, scores_dev.parquet   mọi cột điểm mà bài chấm (cho BOOT10K-01)
  ispa_systems.parquet               bảng hệ của ISPA-FACTOR-01 (Q1–Q4′, bộ rút riêng theo ô)
  spec.json          danh sách phép so, nhãn nguồn (để kiểm nối dây 1 000 lần rút, seed 0) và hằng số
  boot10k_run.py, subc_run.py        mã chạy trên Kaggle
Kiểm nối dây ở máy (dừng nếu trượt): fuser_core.system() = SUBSET-01 tới 1e-9; Boot(…, 1000, 0) của fuser_core = Boot của notebook 32;
mỗi cột dựng lại trùng nguồn của nó.
"""
import ast, importlib.util, itertools, json, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "Experiment"
PACK = Path("D:/FLAG2027_p2review_pack")
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
from compute import CATEGORY  # noqa: E402

ROOTS = ["logistic", "rfx_fit", "f1_fit", "f1_design", "rfx_design", "condition_matrix", "rfx_conditions", "cross_fit",
         "full_fit", "system", "Boot", "cell_mask"]


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_core(ns):
    src = (ROOT / "kaggle/clean_nb/src/32_aninfo.py").read_text(encoding="utf-8")
    code = src[:src.index("# ## Cell 3.")]
    tree = ast.parse(code)
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigned = {x.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name)}
    need, const, stack = set(), set(), list(ROOTS)
    while stack:
        n = stack.pop()
        if n in need:
            continue
        need.add(n)
        for x in ast.walk(defs[n]):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load):
                if x.id in defs and x.id not in need:
                    stack.append(x.id)
                elif x.id in assigned:
                    const.add(x.id)
    const |= {"GROUPS", "ALL_STREAMS"}
    L = ['"""Sinh bởi Experiment/BOOT10K-01/pack.py từ kaggle/clean_nb/src/32_aninfo.py (cell 1–2); không sửa tay."""',
         "import numpy as np", "import pandas as pd", "from sklearn.linear_model import LogisticRegression",
         "from sklearn.preprocessing import StandardScaler", ""]
    for c in sorted(const):
        v = ns[c]
        assert eval(repr(v)) == v, c
        L.append(f"{c} = {v!r}")
    L.append("")
    for n in tree.body:       # giữ thứ tự gốc
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in need:
            seg = ast.get_source_segment(code, n)
            if n.name == "rfx_fit":       # SUBC-01: C cho ℓ_P (mặc định 1 → đường cũ không đổi)
                assert seg.startswith("def rfx_fit(train, streams, products=True, pooled=False, oracle=False):")
                seg = seg.replace("oracle=False):", "oracle=False, C=1.0):", 1)
                k = seg.count('["label"])')
                assert k == 2, k
                seg = seg.replace('["label"])', '["label"], C)')
            L += [seg, "", ""]
    return "\n".join(L)


def main():
    t0 = time.time()
    PACK.mkdir(exist_ok=True)
    S01 = load_mod("subset01", EXP / "SUBSET-01/run.py")
    FA = load_mod("fuserabl", EXP / "FUSERABL-01/run.py")
    ns = S01.load_ns()
    oof, dev, GROUPS = ns["oof"], ns["dev"], ns["GROUPS"]
    H7S = [s for s in ns["ALL_STREAMS"] if s not in GROUPS["ImageBind"]]
    G7, G7_EN, col = S01.G7, S01.G7_EN, S01.col

    # ---- fuser_core + kiểm ----
    (PACK / "fuser_core.py").write_text(make_core(ns), encoding="utf-8")
    shutil.copy(ROOT / "paper/p2_analysis/estim.py", PACK / "estim.py")
    sys.path.insert(0, str(PACK))
    import fuser_core as FC
    SO = pd.read_parquet(EXP / "SUBSET-01/out/subsets_oof.parquet")
    SD = pd.read_parquet(EXP / "SUBSET-01/out/subsets_dev.parquet")
    full = col((1,) * 7)
    h = FC.system(oof, dev, H7S)["H7"]
    chk_sys = max(float(np.abs(h[0] - SO[full]).max()), float(np.abs(h[1] - SD[full]).max()))
    b = FC.Boot(oof, "oof", 1000, 0)
    chk_boot = bool((b.counts == ns["boot_oof"].counts).all() and (b.pidx == ns["boot_oof"].pidx).all()
                    and [g for g, _ in b.groups] == [g for g, _ in ns["boot_oof"].groups])
    print(f"fuser_core: system() − SUBSET {chk_sys:.1e}; Boot trùng {chk_boot} ({time.time() - t0:.0f} s)", flush=True)
    assert chk_sys <= 1e-9 and chk_boot

    oof.to_parquet(PACK / "oof.parquet", index=False)
    dev.to_parquet(PACK / "dev.parquet", index=False)

    # ---- cột điểm ----
    O, D = {"key": oof["key"].to_numpy()}, {"key": dev["key"].to_numpy()}
    O["base"], D["base"] = SO[full].to_numpy(float), SD[full].to_numpy(float)
    for i, g in enumerate(G7_EN):
        c = col(tuple(0 if j == i else 1 for j in range(7)))
        O[f"drop:{g}"], D[f"drop:{g}"] = SO[c].to_numpy(float), SD[c].to_numpy(float)
    # trò chơi C (như CONDBASE-01)
    P_IDX = [G7_EN.index(g) for g in ("LPCA", "LPCA norms", "age")]
    I_IDX = [G7_EN.index(g) for g in ("ISPA", "XALL", "T3", "CCA", "age")]

    def make_I0(t):
        f = FC.logistic(FC.condition_matrix(t), t["label"])
        return lambda s: f(FC.condition_matrix(s))

    def make_P0(t):
        d = t[t["protocol"] == "ng"]
        f = FC.logistic(FC.rfx_conditions(d), d["label"])

        def predict(s):
            out = np.zeros(len(s))
            m = (s["protocol"] == "ng").to_numpy()
            if m.any():
                out[m] = f(FC.rfx_conditions(s[m]))
            return out
        return predict
    I0 = (FC.cross_fit(oof, make_I0), FC.full_fit(oof, dev, make_I0))
    P0 = (FC.cross_fit(oof, make_P0), FC.full_fit(oof, dev, make_P0))
    for bits in itertools.product([0, 1], repeat=7):
        c = col(bits)
        eP, eI = not any(bits[i] for i in P_IDX), not any(bits[i] for i in I_IDX)
        o, d = SO[c].to_numpy(float), SD[c].to_numpy(float)
        o, d = ((I0[0] + P0[0], I0[1] + P0[1]) if eP and eI else (o / 2 + P0[0], d / 2 + P0[1]) if eP
                else (o / 2 + I0[0], d / 2 + I0[1]) if eI else (o, d))
        O["C:" + c[1:]], D["C:" + c[1:]] = o, d
    # bộ trộn F1–F7
    for k, (_, kw) in FA.ARMS.items():
        O[f"fuser:{k}"], D[f"fuser:{k}"] = FC.system(oof, dev, H7S, **kw)["H7"]
    # 62 lượt công thức (bộ đệm r01_dev)
    RO = pd.read_parquet(ROOT / "docs/he_thong/r01_dev/oof_scores.parquet")
    RD = pd.read_parquet(ROOT / "docs/he_thong/r01_dev/dev_scores.parquet")
    assert (RO["key"].to_numpy() == oof["key"].to_numpy()).all() and (RD["key"].to_numpy() == dev["key"].to_numpy()).all()
    for c in RO.columns:
        if c.endswith("|H7s"):
            O[f"run:{c[:-4]}"], D[f"run:{c[:-4]}"] = RO[c].to_numpy(float), RD[c].to_numpy(float)
    # lồng (NESTSTACK-01, chỉ OOF)
    NN = pd.read_parquet(EXP / "NESTSTACK-01/out/nested_oof.parquet")
    assert (NN["key"].to_numpy() == oof["key"].to_numpy()).all()
    for c in NN.columns:
        if c != "key":
            O[f"nest:{c[1:]}"] = NN[c].to_numpy(float)
    # che đông cứng (như FROZEN-01)
    f1_cols = [s for s in FC.Z_F1 if s in H7S]
    g_cols, ng_cols = [s for s in FC.RFX_G if s in H7S], [s for s in FC.RFX_NG if s in H7S]
    NC_F1, NC_RFX = len(FC.F1_CONDITIONS), len(FC.RFX_CONDITIONS)

    def fit(X, y):
        sc = StandardScaler().fit(X)
        return sc, LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X), y)

    def masked(sc, model, X, zero):
        Z = sc.transform(X)
        if zero:
            Z[:, zero] = 0.0
        return model.decision_function(Z)

    def fuser(train):
        f1 = fit(FC.f1_design(train, f1_cols, "caif"), train["label"])
        parts = {}
        for p, cols, prod in (("g", g_cols, False), ("ng", ng_cols, True)):
            d = train[train["protocol"] == p]
            parts[p] = (cols, prod, fit(FC.rfx_design(d, cols, prod), d["label"]))
        return f1, parts

    def fz_score(fz, s, drop):
        f1, parts = fz
        nz = len(f1_cols)
        m1 = [j for i, x in enumerate(f1_cols) if x in drop for j in [i] + [nz + NC_F1 + i * NC_F1 + q for q in range(NC_F1)]]
        F = masked(*f1, FC.f1_design(s, f1_cols, "caif"), m1)
        H = np.zeros(len(s))
        for p, (cols, prod, (sc, model)) in parts.items():
            m = (s["protocol"] == p).to_numpy()
            if m.any():
                n = len(cols)
                mr = [j for i, x in enumerate(cols) if x in drop
                      for j in [i] + ([n + NC_RFX + i * NC_RFX + q for q in range(NC_RFX)] if prod else [])]
                H[m] = masked(sc, model, FC.rfx_design(s[m], cols, prod), mr)
        return F + H
    en = oof["cell"].isin(FC.EN_CELLS).to_numpy()
    folds = sorted(oof["fold"].unique())
    fzk = {k: fuser(oof[~(oof["fold"] == k).to_numpy() & en]) for k in folds}
    fzf = fuser(oof[en])

    def frozen(drop):
        so = np.zeros(len(oof))
        for k in folds:
            m = (oof["fold"] == k).to_numpy()
            so[m] = fz_score(fzk[k], oof[m], drop)
        return so, fz_score(fzf, dev, drop)
    z = frozen(set())
    chk_fz = max(float(np.abs(z[0] - O["base"]).max()), float(np.abs(z[1] - D["base"]).max()))
    assert chk_fz <= 1e-8, chk_fz
    for g, ge in zip(G7, G7_EN):
        O[f"frozen:{ge}"], D[f"frozen:{ge}"] = frozen(set(GROUPS[g]))
    pd.DataFrame(O).to_parquet(PACK / "scores_oof.parquet", index=False)
    pd.DataFrame(D).to_parquet(PACK / "scores_dev.parquet", index=False)
    print(f"cột điểm: OOF {len(O) - 1}, dev {len(D) - 1}; che rỗng − hệ {chk_fz:.1e} ({time.time() - t0:.0f} s)", flush=True)
    # kiểm: cột C không đổi = SUBSET; cột C đổi khớp CONDBASE (qua nhãn ở Kaggle)
    nchg = sum(not np.array_equal(O["C:" + c[1:]], SO[c].to_numpy(float)) for c in SO.columns if c.startswith("S"))
    assert nchg == json.load(open(EXP / "CONDBASE-01/out/report.json", encoding="utf-8"))["n_changed"], nchg

    # ---- ISPA-FACTOR-01 ----
    SC = load_mod("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    shutil.copy(EXP / "ISPA-FACTOR-01/out/score_systems.parquet", PACK / "ispa_systems.parquet")
    hit = json.load(open(EXP / "ISPA-FACTOR-01/out/aux_exclude.json", encoding="utf-8"))["labelled_hit"]

    # ---- spec + nhãn nguồn ----
    ep = json.load(open(EXP / "EERPIN-01/out/eerpin.json", encoding="utf-8"))
    cb = json.load(open(EXP / "CONDBASE-01/out/report.json", encoding="utf-8"))
    fr = json.load(open(EXP / "FUSERABL-01/out/report.json", encoding="utf-8"))
    rs = json.load(open(ROOT / "paper/p2_analysis/out/results.json", encoding="utf-8"))
    nst = json.load(open(EXP / "NESTSTACK-01/out/score.json", encoding="utf-8"))
    fzj = json.load(open(EXP / "FROZEN-01/out/frozen.json", encoding="utf-8"))
    mj = json.load(open(EXP / "MULTI-01/out/multi.json", encoding="utf-8"))
    ab = json.load(open(EXP / "ACTORBOOT-01/out/actorboot.json", encoding="utf-8"))
    AB = load_mod("actorboot", EXP / "ACTORBOOT-01/run.py")
    M3, M2 = ["OOF4", "M_MAV", "VAL4"], ["OOF4", "M_MAV"]
    lab = lambda x, ms: {m: {k: x[m][k] for k in ("delta", "ci95", "ci90", "verdict")} for m in ms}
    Cb = lambda groups: "C:" + "".join("1" if g in groups else "0" for g in G7_EN)
    face = []
    for g in G7_EN:
        face.append({"name": f"T2 drop {g}", "a": f"drop:{g}", "r": "base", "meas": M3, "src": lab(ep["comparisons"][f"drop:{g}"]["official"], M3)})
    K = {f"K1 {g}": ([g], cb["K1"][g]) for g in G7_EN} | {
        "K2 P": (["LPCA", "LPCA norms"], cb["K2"]["P"]), "K2 I": (["ISPA", "XALL", "T3", "CCA"], cb["K2"]["I"]),
        "K2 P_age": (["LPCA", "LPCA norms", "age"], cb["K2"]["P_age"]), "K2 I_age": (["ISPA", "XALL", "T3", "CCA", "age"], cb["K2"]["I_age"]),
        "K3": (["LPCA", "ISPA"], cb["K3"])}
    for name, (groups, x) in K.items():
        face.append({"name": f"T3 {name}", "a": Cb(groups), "r": Cb(G7_EN), "meas": M3, "src": lab(x["vs_full"], M3)})
    for g in ("LPCA", "ISPA"):
        face.append({"name": f"T3 K4 pair−{g}", "a": Cb(["LPCA", "ISPA"]), "r": Cb([g]), "meas": M3,
                     "src": lab(cb["K4"][f"pair_minus_{g}"], M3)})
    for k in FA.ARMS:
        face.append({"name": f"T4 {k}", "a": f"fuser:{k}", "r": "base", "meas": M3, "src": lab(fr["arms"][k], M3)})
    for t, a in rs["arms"].items():
        face.append({"name": f"arm {t}", "a": f"run:{t}", "r": f"run:{a['ref']}", "meas": M3, "src": lab(a, M3),
                     "category": a["category"]})
    face.append({"name": "nest − cross", "a": "nest:1111111", "r": "base", "meas": M2, "src": lab(nst["nest_minus_cross"], M2)})
    for i, (g, ge) in enumerate(zip(G7, G7_EN)):
        b_ = "".join("0" if j == i else "1" for j in range(7))
        face.append({"name": f"nest drop {ge}", "a": f"nest:{b_}", "r": "nest:1111111", "meas": M2,
                     "src": lab(nst["drop_one"][ge]["nested"], M2)})
        face.append({"name": f"frozen {ge}", "a": f"frozen:{ge}", "r": "base", "meas": M3,
                     "src": {m: fzj["groups"][ge][m]["frozen"] | {"reading": fzj["groups"][ge][m]["reading"]} for m in M3},
                     "refit": f"drop:{ge}"})
    actor = [{"name": nm, "a": a, "r": r, "meas": m, "prereg": True,
              "src": next(p for p in ab["prereg"] if p["name"] == nm)} for a, r, m, nm in AB.PREREG]
    actor += [{"name": f"{a}-{r}", "a": a, "r": r, "meas": "OOF4", "prereg": False, "src": ab["extra"][f"{a}-{r}"]}
              for a, r in AB.EXTRA]
    for x in actor:
        for k in ("a", "r"):
            if x[k] not in O and not x[k].startswith(("drop:", "run:")) and x[k] != "base":
                x[k] = f"run:{x[k]}"
    sh = {g: {m: {"C": cb["B4_shapley"][g][m]["C"], "C_ci95": cb["B4_shapley"][g][m]["C_ci95"]} for m in M2} for g in G7_EN}
    spec = {"G7": G7, "G7_EN": G7_EN, "P_IDX": P_IDX, "I_IDX": I_IDX, "margin": 0.3, "face": face, "actor": actor,
            "multi": {"tags": [t for c in CATEGORY.values() for t in c], "category": {t: c for c, ts in CATEGORY.items() for t in ts},
                      "src": {m: mj["measures"][m]["counts"] for m in M2}, "src_arms": {m: {t: {k: r[k] for k in ("raw", "bh", "maxT")}
                                                                                            for t, r in mj["measures"][m]["arms"].items()} for m in M2}},
            "shapley_src": sh,
            "ispa": {"cells": [list(c) for c in SC.CELLS], "measures": {k: [list(c) for c in v] for k, v in SC.MEASURES.items()},
                     "contrasts": [list(c) for c in SC.CONTRASTS], "arms_nb": SC.ARMS, "margin": SC.MARGIN, "hit": hit,
                     "src": {f"{c['arm']}-{c['ref']}": {mm: {k: c["H7s"][mm][k] for k in ("delta", "ci95", "ci90", "ci95_dyad", "verdict")}
                                                         for mm in c["H7s"]} for c in ep["ispa_factor"]["official"]["contrasts"]},
                     "src_R": {k: v for k, v in ep["ispa_factor"]["official"]["checks"].items() if k.startswith("R_")}},
            "checks": {"system_vs_subset": chk_sys, "boot_equal": chk_boot, "frozen_empty": chk_fz}}
    missing = sorted({x[k] for x in face + actor for k in ("a", "r")} - set(O))
    assert not missing, missing
    json.dump(spec, open(PACK / "spec.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    for name, src in (("boot10k_run.py", HERE / "run.py"), ("subc_run.py", EXP / "SUBC-01/run.py")):
        if src.exists():
            shutil.copy(src, PACK / name)
    sz = sum(p.stat().st_size for p in PACK.iterdir()) / 2 ** 20
    print(f"gói {PACK}: {len(face)} phép so theo người mặt, {len(actor)} phép so ba cách rút, {len(spec['ispa']['contrasts'])} "
          f"phép so ISPA; {sz:.0f} MB ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
