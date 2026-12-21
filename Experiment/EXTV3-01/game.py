"""EXTV3-01, phần thăm dò README §7: trò chơi 128 tập con trên M_V3, luật đọc S1–S4 của SFSUB-01 áp nguyên.

    python Experiment/EXTV3-01/game.py          # v3, 10 000 lần rút seed 1 (cùng bộ rút với score.py); sau score.py
    python Experiment/EXTV3-01/game.py --sf     # kiểm nối dây: phải trùng Experiment/SFSUB-01/out/report.json

Như Experiment/SFSUB-01/run.py: bộ trộn của fold k học trên ô tiếng Anh OOF của bốn fold kia, chấm cặp của fold k; không học
gì trên v3. Khác: ô và bộ rút lấy từ score.py (đếm theo người, trọng số dựng từng khúc).
"""
import importlib.util, itertools, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "Experiment"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

MARGIN = 0.3


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V = load_mod("extv3_score", HERE / "score.py")
S01 = load_mod("subset01", EXP / "SUBSET-01/run.py")
G7, G7_EN, col = S01.G7, S01.G7_EN, S01.col
P_IDX = [G7_EN.index(g) for g in ("LPCA", "LPCA norms", "age")]
I_IDX = [G7_EN.index(g) for g in ("ISPA", "XALL", "T3", "CCA", "age")]
N = len(G7)
ALL_BITS = list(itertools.product([0, 1], repeat=N))
FULL, EMPTY = (1,) * N, (0,) * N


def bits_of(groups):
    return tuple(1 if g in groups else 0 for g in G7_EN)


def main(mode):
    t0 = time.time()
    cfg = V.CFG[mode]
    IS, NL = V.IS, V.NL
    IS.N_BOOT, IS.SEED = cfg["n"], cfg["seed"]
    CELLS = cfg["measures"][cfg["main"]]
    OUT = cfg["out"] / "game"
    OUT.mkdir(parents=True, exist_ok=True)
    NL.OUT = IS.OUT = V.X.OUT = OUT
    trials = pd.read_csv(cfg["trials"])
    test_names = sorted({c for c, _ in CELLS})
    ns, H7S, hit = NL.setup()
    ns["oof_trials"] = pd.concat([ns["oof_trials"], trials], ignore_index=True)   # merged() đọc biến toàn cục này
    F = {t: V.arm_folder(cfg, t, h) for t, h in (("L00", "rfx"), ("I00", "ca"), ("X00", "f1"))}
    assert all(v is not None for v in F.values()), F
    o = ns["merged"]({"rfx": F["L00"], "ca": F["I00"], "f1": F["X00"]}, "oof")
    GROUPS, Z_F1, RFX_NG = ns["GROUPS"], ns["Z_F1"], ns["RFX_NG"]
    cross_fit, f1_fit, rfx_fit = ns["cross_fit"], ns["f1_fit"], ns["rfx_fit"]
    logistic, condition_matrix, rfx_conditions = ns["logistic"], ns["condition_matrix"], ns["rfx_conditions"]
    tm = o["cell"].isin(test_names).to_numpy()
    print(f"bảng: {len(o)} hàng, chấm {int(tm.sum())} ({time.time() - t0:.0f} s)", flush=True)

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

    I0, P0 = cross_fit(o, make_I0)[tm], cross_fit(o, make_P0)[tm]
    cF, cR, SC = {}, {}, {}
    for bits in ALL_BITS:
        st = S01.streams_of(bits, GROUPS, H7S)
        fk, rk = tuple(s for s in Z_F1 if s in st), tuple(s for s in RFX_NG if s in st)
        if fk and fk not in cF:
            cF[fk] = cross_fit(o, lambda t, st=st: f1_fit(t, st))[tm]
        if rk and rk not in cR:
            cR[rk] = cross_fit(o, lambda t, st=st: rfx_fit(t, st))[tm]
        eP, eI = not any(bits[i] for i in P_IDX), not any(bits[i] for i in I_IDX)
        SC[bits] = (I0 if eI else cF[fk]) + (P0 if eP else cR[rk])   # H7 = ℓ_I + ℓ_P; logit rỗng giữ biến điều kiện
    print(f"128 tập con: {len(cF)} ℓ_I, {len(cR)} ℓ_P ({time.time() - t0:.0f} s)", flush=True)

    # Cùng bộ rút với score.py: boot_table trên chính bảng score_systems của nó, rồi xếp theo khoá.
    src = cfg["out"] / "score_systems.parquet"       # bảng của score.py cùng chế độ, cùng máy
    Sx = pd.read_parquet(src)
    ref = Sx[Sx["cell"].isin(test_names)].set_index("key")["base|H7s"]
    chk = float(np.abs(SC[FULL] - ref.loc[o.loc[tm, "key"]].to_numpy()).max())
    print(f"kiểm hệ đủ với score_systems ({src.parent.parent.name}): {chk:.2e}", flush=True)
    assert chk <= 1e-9, chk
    IS.CELLS = sorted(set(V.BASE_CELLS + sorted({c for v in cfg["measures"].values() for c in v})
                          + (sorted({c for v in V.ALL_V3.values() for c in v}) if (Sx["cell"].str.startswith("v3all")).any() else [])))
    Bx = V.boot_table(Sx, hit)
    T = o.loc[tm, ["key", "cell", "protocol", "label", "face_person", "voice_person"]].reset_index(drop=True)
    B = {}
    for c, p in CELLS:
        m = ((T["cell"] == c) & (T["protocol"] == p)).to_numpy()
        bx = Bx[(c, p)]
        kx = Sx.loc[bx["m"], "key"].to_numpy()
        pos = pd.Series(range(len(kx)), index=kx)[T.loc[m, "key"].to_numpy()].to_numpy()
        assert len(pos) == len(kx) == int(m.sum())
        cnt, fx = bx["face"]
        d1, fi, d2, vi = bx["dyad"]
        B[(c, p)] = dict(m=m, y=T.loc[m, "label"].to_numpy(float), face=(cnt, fx[pos]), dyad=(d1, fi[pos], d2, vi[pos]))
    memo = {}

    def Mv(bits, kind="face"):
        k = (bits, kind)
        if k not in memo:
            pts, bts = [], []
            for c in CELLS:
                b = B[c]
                s = SC[bits][b["m"]]
                pts.append(estim.eer_w(s, b["y"]))
                bts.append(V.eer_boot(s, b["y"], b[kind], kind))
            memo[k] = (float(np.mean(pts)), np.mean(bts, axis=0))
        return memo[k]

    for i, b in enumerate(ALL_BITS):
        Mv(b)
        if i % 32 == 31:
            print(f"  bootstrap {i + 1}/128 ({time.time() - t0:.0f} s)", flush=True)

    def summ(pt, bt):
        return estim.summarize(pt, bt, MARGIN)

    def contrast(a, r, dyad=False):
        x = summ(Mv(a)[0] - Mv(r)[0], Mv(a)[1] - Mv(r)[1])
        if dyad:
            x["ci95_dyad"] = np.nanpercentile(Mv(a, "dyad")[1] - Mv(r, "dyad")[1], [2.5, 97.5]).round(3).tolist()
        return x

    vpt = {b: Mv(EMPTY)[0] - Mv(b)[0] for b in ALL_BITS}
    vbt = {b: Mv(EMPTY)[1] - Mv(b)[1] for b in ALL_BITS}
    res = {"n_boot": IS.N_BOOT, "seed": IS.SEED, "check_full_vs_score": chk,
           cfg["main"]: {"full": Mv(FULL)[0], "empty": Mv(EMPTY)[0]}, "groups": {}, "keep": {}, "interactions": {}}
    phi_pt, phi_bt = {}, {}
    for g in range(N):
        pt, bt = 0.0, 0.0
        for b in ALL_BITS:
            if b[g]:
                continue
            k = sum(b)
            w = math.factorial(k) * math.factorial(N - k - 1) / math.factorial(N)
            bg = tuple(1 if i == g else b[i] for i in range(N))
            pt += w * (vpt[bg] - vpt[b])
            bt = bt + w * (vbt[bg] - vbt[b])
        phi_pt[g], phi_bt[g] = pt, bt
        alone, rest = tuple(int(i == g) for i in range(N)), tuple(int(i != g) for i in range(N))
        res["groups"][G7_EN[g]] = {"alone": summ(vpt[alone], vbt[alone]), "shapley": summ(pt, bt),
                                   "loo": contrast(rest, FULL, dyad=True), "keep": contrast(alone, FULL, dyad=True)}
    eff = abs(sum(phi_pt.values()) - vpt[FULL])
    assert eff <= 1e-9, eff
    sums = {"alone": (sum(vpt[tuple(int(i == g) for i in range(N))] for g in range(N)),
                      sum(vbt[tuple(int(i == g) for i in range(N))] for g in range(N))),
            "shapley": (vpt[FULL], vbt[FULL]),
            "loo": (sum(vpt[FULL] - vpt[tuple(int(i != g) for i in range(N))] for g in range(N)),
                    sum(vbt[FULL] - vbt[tuple(int(i != g) for i in range(N))] for g in range(N)))}
    res["sums"] = {k: {"point": float(p), "ci95": np.nanpercentile(b, [2.5, 97.5]).round(3).tolist()} for k, (p, b) in sums.items()}
    for k in ("alone", "loo"):
        ratio_b = sums[k][1] / sums["shapley"][1]
        res["sums"][f"ratio_{k}"] = {"point": float(sums[k][0] / sums["shapley"][0]),
                                     "ci95": np.nanpercentile(ratio_b, [2.5, 97.5]).round(3).tolist()}
    K = {"LPCA family": ["LPCA", "LPCA norms"], "identity family": ["ISPA", "XALL", "T3", "CCA"],
         "two cosines": ["LPCA", "ISPA"], "J2 (two cosines + LPCA norms)": ["LPCA", "ISPA", "LPCA norms"]}
    for name, gs in K.items():
        res["keep"][name] = contrast(bits_of(gs), FULL, dyad=True)
    res["keep"]["J1 removal (XALL, CCA, age, norms)"] = contrast(bits_of(["LPCA", "ISPA", "T3"]), FULL, dyad=True)
    res["keep"]["add ISPA to LPCA"] = contrast(bits_of(["LPCA", "ISPA"]), bits_of(["LPCA"]), dyad=True)
    res["keep"]["add LPCA to ISPA"] = contrast(bits_of(["LPCA", "ISPA"]), bits_of(["ISPA"]), dyad=True)
    res["keep"]["conditions-only fuser"] = contrast(EMPTY, FULL)
    lab = {"harm": "complementary", "help": "redundant", "equiv": "equivalent", "inconcl": "inconclusive"}
    for i, j in itertools.combinations(range(N), 2):
        pt, bt = 0.0, 0.0
        for b in ALL_BITS:
            if b[i] or b[j]:
                continue
            k = sum(b)
            w = math.factorial(k) * math.factorial(N - k - 2) / math.factorial(N - 1)
            bi = tuple(1 if q == i else b[q] for q in range(N))
            bj = tuple(1 if q == j else b[q] for q in range(N))
            bij = tuple(1 if q in (i, j) else b[q] for q in range(N))
            pt += w * (vpt[bij] - vpt[bi] - vpt[bj] + vpt[b])
            bt = bt + w * (vbt[bij] - vbt[bi] - vbt[bj] + vbt[b])
        x = summ(pt, bt)
        x["label"] = lab[x["verdict"]]
        res["interactions"][f"{G7_EN[i]} x {G7_EN[j]}"] = x
    nest = json.load(open(EXP / "NESTSUB-01/out/report.json", encoding="utf-8"))
    res["oof_shapley_reference"] = nest.get("shapley")
    try:
        oo = [nest["shapley"][g]["OOF4"]["nested"] for g in G7_EN]
        res["kendall_tau_shapley_vs_oof4_nested"] = float(kendalltau([phi_pt[g] for g in range(N)], oo)[0])
    except (KeyError, TypeError):
        res["kendall_tau_shapley_vs_oof4_nested"] = None
    red = sum(v["label"] == "redundant" for v in res["interactions"].values())
    comp = sum(v["label"] == "complementary" for v in res["interactions"].values())
    li = res["interactions"]["LPCA x ISPA"]
    res["read"] = {"S1_pattern_recurs": res["sums"]["ratio_alone"]["point"] > 1 > res["sums"]["ratio_loo"]["point"],
                   "S2_LPCA_ISPA": li["label"], "S3_two_cosines": res["keep"]["two cosines"]["verdict"],
                   "n_redundant": int(red), "n_complementary": int(comp)}
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}" + (f" dyad {x['ci95_dyad']}" if "ci95_dyad" in x else "")
    L = [f"{cfg['main']} H7s {res[cfg['main']]['full']:.2f}, chỉ điều kiện {res[cfg['main']]['empty']:.2f}; kiểm {chk:.1e}; "
         f"hiệu quả Shapley {eff:.1e}"]
    for g, x in res["groups"].items():
        L.append(f"{g:11s} riêng {x['alone']['delta']:+.2f} | Shapley {x['shapley']['delta']:+.2f} | bỏ {f(x['loo'])} | giữ riêng {f(x['keep'])}")
    L.append("tổng: " + ", ".join(f"{k} {v['point']:.2f} {v['ci95']}" for k, v in res["sums"].items()))
    for k, x in res["keep"].items():
        L.append(f"{k:36s} {f(x)}")
    L.append(f"tương tác: {red} redundant, {comp} complementary; LPCA x ISPA {li['delta']:+.2f} {li['ci95']} {li['label']}")
    L.append(f"Kendall τ Shapley so với M_OOF4 lồng: {res['kendall_tau_shapley_vs_oof4_nested']}")
    L.append(f"đọc: {res['read']}; xong ({res['seconds']:.0f} s)")
    (OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)
    if mode == "sf" and IS.N_BOOT == 1000:
        ref = json.load(open(EXP / "SFSUB-01/out/report.json", encoding="utf-8"))
        worst = [0.0, ""]

        def cmp(a, b, path):
            if isinstance(b, dict):
                for k in b:
                    if k not in ("seconds", "check_full_vs_extsf", "kendall_tau_shapley_sf_vs_oof4_nested", "M_SF"):
                        cmp(a[k], b[k], f"{path}.{k}")
            elif isinstance(b, list):
                for i, (u, v) in enumerate(zip(a, b)):
                    cmp(u, v, f"{path}[{i}]")
            elif isinstance(b, (int, float)) and not isinstance(b, bool):
                e = abs(float(a) - float(b))
                if e > worst[0]:
                    worst[:] = [e, path]
            else:
                assert a == b, (path, a, b)
        cmp(res, ref, "")
        cmp(res["M_SF"], ref["M_SF"], "M_SF")
        print(f"kiểm nối dây với SFSUB-01: sai lệch lớn nhất {worst[0]:.2e} ở {worst[1]}", flush=True)
        assert worst[0] <= V.WIRE_TOL, worst


if __name__ == "__main__":
    main("sf" if "--sf" in sys.argv else "v3")
