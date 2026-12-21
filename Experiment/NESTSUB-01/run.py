"""NESTSUB-01: trò chơi tập con (trò chơi C) và che đông cứng dưới bộ trộn lồng hoàn toàn (luật: README.md, ghi 08/12).

    python Experiment/NESTSUB-01/run.py      # máy, khoảng 10 phút; cần output NL/NI/NX 1–5 của NESTSTACK-01 (score.py LINKS)

Bộ trộn của fold k học trên ô tiếng Anh của bảng OOF trong (NL{k} / NI{k} / NX{k}, mô hình nền không thấy người fold k),
chấm hàng fold k của bảng OOF gốc. s_S = ℓ_I + ℓ_P; logit không còn luồng giữ biến điều kiện (trò chơi C, như CONDBASE-01).
"""
import copy, importlib.util, itertools, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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


S01 = load_mod("subset01", EXP / "SUBSET-01/run.py")
G7, G7_EN, col, METHOD = S01.G7, S01.G7_EN, S01.col, S01.METHOD
P_IDX = [G7_EN.index(g) for g in ("LPCA", "LPCA norms", "age")]
I_IDX = [G7_EN.index(g) for g in ("ISPA", "XALL", "T3", "CCA", "age")]
FAM_P, FAM_I, PAIR = ["LPCA", "LPCA norms"], ["ISPA", "XALL", "T3", "CCA"], ["LPCA", "ISPA"]
MO = ("OOF4", "M_MAV")
NB = 200
MARGIN = 0.3
ALL_BITS = list(itertools.product([0, 1], repeat=7))


def bits_of(groups):
    return tuple(1 if g in groups else 0 for g in G7_EN)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    S = load_mod("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    S.ensure_root()
    ns = S.load_nb32()
    oof, boot = ns["oof"], ns["boot_oof"]
    GROUPS, EN = ns["GROUPS"], ns["EN_CELLS"]
    logistic, condition_matrix, rfx_conditions = ns["logistic"], ns["condition_matrix"], ns["rfx_conditions"]
    f1_fit, rfx_fit, cross_fit = ns["f1_fit"], ns["rfx_fit"], ns["cross_fit"]
    f1_design, rfx_design = ns["f1_design"], ns["rfx_design"]
    NC_F1, NC_RFX = len(ns["F1_CONDITIONS"]), len(ns["RFX_CONDITIONS"])
    H7S = [s for s in ns["ALL_STREAMS"] if s not in GROUPS["ImageBind"]]
    folds = sorted(oof["fold"].unique())

    def make_I0(t):
        f = logistic(condition_matrix(t), t["label"])
        return lambda s: f(condition_matrix(s))

    def make_P0(t):
        d = t[t["protocol"] == "ng"]
        f = logistic(rfx_conditions(d), d["label"])

        def predict(s):
            out = np.zeros(len(s))
            m = (s["protocol"] == "ng").to_numpy()
            if m.any():
                out[m] = f(rfx_conditions(s[m]))
            return out
        return predict

    # ---- bảng trong ----
    inner = {}
    for k in folds:
        fo = {"rfx": S.arm_folder(f"NL{k}", "rfx"), "ca": S.arm_folder(f"NI{k}", "ca"), "f1": S.arm_folder(f"NX{k}", "f1")}
        assert all(p is not None for p in fo.values()), (k, fo)
        t = ns["merged"](fo, "oof")
        assert set(t["fold"].unique()) == set(folds) - {k}, (k, sorted(t["fold"].unique()))
        inner[k] = t[t["cell"].isin(EN)].reset_index(drop=True)
        print(f"fold {k}: bảng trong {len(t)} hàng, tiếng Anh {len(inner[k])}", flush=True)

    # ---- điểm 128 tập con, lồng ----
    held = {k: (oof["fold"] == k).to_numpy() for k in folds}
    cacheI, cacheP = {}, {}

    def lI(k, st, empty):
        key = (k, "I0" if empty else tuple(s for s in st if s in ns["Z_F1"]))
        if key not in cacheI:
            f = make_I0(inner[k]) if empty else f1_fit(inner[k], st)
            assert f is not None
            cacheI[key] = f(oof[held[k]])
        return cacheI[key]

    def lP(k, st, empty):
        key = (k, "P0" if empty else tuple(s for s in st if s in ns["RFX_G"] or s in ns["RFX_NG"]))
        if key not in cacheP:
            f = make_P0(inner[k]) if empty else rfx_fit(inner[k], st)
            assert f is not None
            cacheP[key] = f(oof[held[k]])
        return cacheP[key]

    NC = {}
    for bits in ALL_BITS:
        st = S01.streams_of(bits, GROUPS, H7S)
        eP, eI = not any(bits[i] for i in P_IDX), not any(bits[i] for i in I_IDX)
        s = np.full(len(oof), np.nan)
        for k in folds:
            s[held[k]] = lI(k, st, eI) + lP(k, st, eP)
        NC[col(bits)] = s
    print(f"128 tập con lồng: {len(cacheI)} bộ ℓ_I, {len(cacheP)} bộ ℓ_P ({time.time() - t0:.0f} s)", flush=True)
    # 11/12: lưu điểm để REVSTAT-01 rút 10 000 lần trên Kaggle (chỉ ghi file, không đổi phép tính)
    pd.DataFrame({"key": oof["key"].to_numpy(), **NC}).to_parquet(OUT / "nested_subsets_oof.parquet", index=False)

    # ---- điểm học chéo (như CONDBASE-01) ----
    SO = pd.read_parquet(EXP / "SUBSET-01/out/subsets_oof.parquet")
    assert (SO["key"].to_numpy() == oof["key"].to_numpy()).all()
    I0c, P0c = cross_fit(oof, make_I0), cross_fit(oof, make_P0)
    XC = {}
    for bits in ALL_BITS:
        c = col(bits)
        eP, eI = not any(bits[i] for i in P_IDX), not any(bits[i] for i in I_IDX)
        o = SO[c].to_numpy(float)
        XC[c] = I0c + P0c if (eP and eI) else o / 2 + P0c if eP else o / 2 + I0c if eI else o

    # ---- kiểm (a): đủ + bảy phép bỏ một nhóm = NESTSTACK-01 ----
    NN = pd.read_parquet(EXP / "NESTSTACK-01/out/nested_oof.parquet")
    assert (NN["key"].to_numpy() == oof["key"].to_numpy()).all()
    chk_a = max(float(np.abs(NC[c] - NN[c].to_numpy(float)).max()) for c in NN.columns if c != "key")
    print(f"kiểm (a) {len(NN.columns) - 1} cột so với NESTSTACK-01: {chk_a:.2e}", flush=True)
    assert chk_a <= 1e-9, chk_a
    # ---- kiểm (b): bộ trộn chỉ điều kiện, lồng so với học chéo ----
    I0n = np.full(len(oof), np.nan)
    P0n = np.full(len(oof), np.nan)
    for k in folds:
        I0n[held[k]] = lI(k, [], True)
        P0n[held[k]] = lP(k, [], True)
    chk_b = {"I0": float(np.abs(I0n - I0c).max()), "P0": float(np.abs(P0n - P0c).max())}
    print(f"kiểm (b) chỉ điều kiện, lồng − học chéo: {chk_b}", flush=True)

    # ---- che đông cứng lồng (như FROZEN-01) ----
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

    full = col((1,) * 7)
    chk_f = float(np.abs(frozen(set()) - NC[full]).max())
    print(f"kiểm che rỗng = hệ lồng: {chk_f:.2e}", flush=True)
    assert chk_f <= 1e-8, chk_f
    FZ = {g: frozen(set(GROUPS[g])) for g in G7}

    # ---- thống kê ----
    b200 = copy.copy(boot)
    b200.counts = boot.counts[:NB]
    memo = {}

    def st(key, s, b=boot):
        if key not in memo:
            memo[key] = (estim.boot_eers(b, s, METHOD, unit=True).iloc[0], estim.boot_eers(b, s, METHOD))
        return memo[key]

    N = lambda c: st(("N", c), NC[c])
    X = lambda c: st(("X", c), XC[c])
    N2 = lambda c: st(("N2", c), NC[c], b200)
    X2 = lambda c: st(("X2", c), XC[c], b200)

    def diff(A, R, m):
        return A[0][m] - R[0][m], (A[1][m] - R[1][m]).to_numpy()

    def contrast(A, R):
        return {m: estim.summarize(*diff(A, R, m)) for m in MO}

    def nest_vs_cross(An, Rn, Ax, Rx):
        out = {}
        for m in MO:
            pn, bn = diff(An, Rn, m)
            px, bx = diff(Ax, Rx, m)
            out[m] = estim.summarize(pn - px, bn - bx)
        return out

    res = {"method": METHOD, "check_a": chk_a, "check_b": chk_b, "check_frozen_empty": chk_f,
           "full": {"nested": {m: float(N(full)[0][m]) for m in MO}, "cross": {m: float(X(full)[0][m]) for m in MO}}}

    def keep(groups):
        c = col(bits_of(groups))
        return {"nested": contrast(N(c), N(full)), "cross": contrast(X(c), X(full)),
                "nested_minus_cross": nest_vs_cross(N(c), N(full), X(c), X(full))}

    keeps = {f"K1:{g}": [g] for g in G7_EN} | {"K2:P": FAM_P, "K2:I": FAM_I, "K2:P_age": FAM_P + ["age"],
                                                "K2:I_age": FAM_I + ["age"], "K3": PAIR}
    res["keep"] = {k: keep(v) for k, v in keeps.items()}
    cpn, cpx = N(col(bits_of(PAIR))), X(col(bits_of(PAIR)))
    res["K4"] = {}
    for g in PAIR:
        c = col(bits_of([g]))
        res["K4"][f"pair_minus_{g}"] = {"nested": contrast(cpn, N(c)), "cross": contrast(cpx, X(c)),
                                         "nested_minus_cross": nest_vs_cross(cpn, N(c), cpx, X(c))}
    # che đông cứng
    fr_old = json.load(open(EXP / "FROZEN-01/out/frozen.json", encoding="utf-8"))["groups"]
    res["frozen"] = {}
    for g, ge in zip(G7, G7_EN):
        Fn = st(("F", g), FZ[g])
        Rn = N(col(tuple(0 if x == g else 1 for x in G7)))
        x = {}
        for m in MO:
            fr = estim.summarize(*diff(Fn, N(full), m))
            dfp, dfb = diff(Fn, N(full), m)
            drp, drb = diff(Rn, N(full), m)
            cp = estim.summarize(dfp - drp, dfb - drb)
            reading = ("fuser recovers" if cp["delta"] >= MARGIN and cp["ci95"][0] > 0
                       else "little use" if -MARGIN <= fr["ci90"][0] and fr["ci90"][1] <= MARGIN else "inconclusive")
            x[m] = {"frozen": fr, "compensation": cp, "reading": reading,
                    "old_frozen_verdict": fr_old[ge][m]["frozen"]["verdict"], "old_reading": fr_old[ge][m]["reading"],
                    "old_frozen_delta": fr_old[ge][m]["frozen"]["delta"]}
        res["frozen"][ge] = x

    # Shapley trò chơi C, ba cách nhìn (200 lần rút đầu)
    def shapley_views(S2, Spt):
        empty = col((0,) * 7)
        val = {}
        for bits in ALL_BITS:
            A, E = S2(col(bits)), S2(empty)
            val[bits] = {m: (float(E[0][m] - A[0][m]), (E[1][m] - A[1][m]).to_numpy()) for m in MO}
        sh = {}
        for i, g in enumerate(G7_EN):
            acc = {m: [0.0, np.zeros(NB)] for m in MO}
            for bits in ALL_BITS:
                if bits[i]:
                    continue
                w = math.factorial(sum(bits)) * math.factorial(6 - sum(bits)) / math.factorial(7)
                wi = tuple(1 if j == i else b for j, b in enumerate(bits))
                for m in MO:
                    acc[m][0] += w * (val[wi][m][0] - val[bits][m][0])
                    acc[m][1] = acc[m][1] + w * (val[wi][m][1] - val[bits][m][1])
            sh[g] = acc
        chk = max(abs(sum(sh[g][m][0] for g in G7_EN) - val[(1,) * 7][m][0]) for m in MO)
        views, sums = {}, {}
        for m in MO:
            fullpt = float(Spt(full)[0][m])
            views[m] = {g: {"alone": val[bits_of([g])][m][0], "shapley": sh[g][m][0],
                            "loo": float(Spt(col(tuple(0 if j == i else 1 for j in range(7))))[0][m]) - fullpt}
                        for i, g in enumerate(G7_EN)}
            sA, sS, sL = (sum(v[q] for v in views[m].values()) for q in ("alone", "shapley", "loo"))
            sums[m] = {"alone": sA, "shapley": sS, "loo": sL, "ratio_alone_loo": sA / sL,
                       "ratio_alone_shapley": sA / sS, "ratio_loo_shapley": sL / sS, "order_holds": sA > sS > sL,
                       "top2": sorted(G7_EN, key=lambda g: views[m][g]["shapley"], reverse=True)[:2]}
        return sh, views, sums, chk

    shN, vN, sN, chk_c = shapley_views(N2, N)
    shX, vX, sX, _ = shapley_views(X2, X)
    print(f"kiểm (c) tổng Shapley lồng: {chk_c:.2e}", flush=True)
    assert chk_c <= 1e-9, chk_c
    res["check_c"] = chk_c
    pc = lambda a: np.nanpercentile(a, [2.5, 97.5]).round(3).tolist()
    res["shapley"] = {g: {m: {"nested": shN[g][m][0], "nested_ci95": pc(shN[g][m][1]), "cross": shX[g][m][0],
                              "diff": shN[g][m][0] - shX[g][m][0], "diff_ci95": pc(shN[g][m][1] - shX[g][m][1])}
                          for m in MO} for g in G7_EN}
    res["views"] = {"nested": vN, "cross": vX}
    res["sums"] = {"nested": sN, "cross": sX}
    res["tau"] = {m: float(kendalltau([shN[g][m][0] for g in G7_EN], [shX[g][m][0] for g in G7_EN])[0]) for m in MO}
    res["max_abs_shapley_diff"] = {m: max(abs(shN[g][m][0] - shX[g][m][0]) for g in G7_EN) for m in MO}

    # ---- đọc ----
    flips = [(k, m, v["cross"][m]["verdict"], v["nested"][m]["verdict"]) for k, v in res["keep"].items() for m in MO
             if v["cross"][m]["verdict"] != v["nested"][m]["verdict"]]
    flips += [(k, m, v["cross"][m]["verdict"], v["nested"][m]["verdict"]) for k, v in res["K4"].items() for m in MO
              if v["cross"][m]["verdict"] != v["nested"][m]["verdict"]]
    fz_flips = [(g, x["OOF4"]["old_frozen_verdict"], x["OOF4"]["frozen"]["verdict"]) for g, x in res["frozen"].items()
                if x["OOF4"]["old_frozen_verdict"] != x["OOF4"]["frozen"]["verdict"]]
    top2 = {m: (sN[m]["top2"], sX[m]["top2"]) for m in MO}
    res["read"] = {"N1": not flips and not fz_flips, "N2_flips": flips, "N2_frozen_flips": fz_flips,
                   "N3_top2_changed": [m for m in MO if set(top2[m][0]) != set(top2[m][1])],
                   "N4_ratio_alone_loo": {m: (sN[m]["ratio_alone_loo"], sX[m]["ratio_alone_loo"]) for m in MO},
                   "N4_drop_order_of_magnitude": any(sN[m]["ratio_alone_loo"] <= 10 for m in MO)}
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
    L = [f"NESTSUB-01 ({time.strftime('%d/%m %H:%M')}), ước lượng {METHOD}, 1 000 lần rút theo người mặt (Shapley 200)",
         f"kiểm (a) {chk_a:.1e}; (b) {chk_b}; che rỗng {chk_f:.1e}; (c) {chk_c:.1e}",
         "hệ đủ: lồng " + ", ".join(f"{m} {res['full']['nested'][m]:.2f}" for m in MO)
         + " | học chéo " + ", ".join(f"{m} {res['full']['cross'][m]:.2f}" for m in MO)]
    for k, v in list(res["keep"].items()) + list(res["K4"].items()):
        for m in MO:
            L.append(f"{k:18s} {m:5s} chéo {f(v['cross'][m]):34s} lồng {f(v['nested'][m]):34s} lồng−chéo {v['nested_minus_cross'][m]['delta']:+.2f}")
    for g, x in res["frozen"].items():
        L.append(f"che {g:11s} OOF4 chéo {x['OOF4']['old_frozen_delta']:+.2f} {x['OOF4']['old_frozen_verdict']:8s} → lồng "
                 f"{f(x['OOF4']['frozen'])} | đọc {x['OOF4']['old_reading']} → {x['OOF4']['reading']}")
    for m in MO:
        L.append(f"Shapley {m}: " + ", ".join(f"{g} {shN[g][m][0]:.2f} ({shX[g][m][0]:.2f})" for g in G7_EN)
                 + f" | τ {res['tau'][m]:.3f}, lệch lớn nhất {res['max_abs_shapley_diff'][m]:.2f}")
        for part, s in (("lồng", sN[m]), ("chéo", sX[m])):
            L.append(f"  tổng [{part}] giữ riêng {s['alone']:.2f}, Shapley {s['shapley']:.2f}, LOO {s['loo']:.2f}; giữ riêng/LOO "
                     f"{s['ratio_alone_loo']:.1f}, giữ riêng/Shapley {s['ratio_alone_shapley']:.2f}, LOO/Shapley "
                     f"{s['ratio_loo_shapley']:.3f}; top2 {s['top2']}")
    L.append(f"đọc: N1 {res['read']['N1']}; đổi nhãn {flips}; che đổi {fz_flips}; N3 {res['read']['N3_top2_changed']}; "
             f"N4 bỏ 'order of magnitude' {res['read']['N4_drop_order_of_magnitude']}; {res['seconds']:.0f} s")
    txt = "\n".join(L)
    print(txt, flush=True)
    (HERE / "report.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
