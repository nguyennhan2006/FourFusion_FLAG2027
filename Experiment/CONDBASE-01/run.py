"""CONDBASE-01: trò chơi giữ riêng / Shapley với liên minh gốc là bộ trộn chỉ có biến điều kiện.

Luật: README.md (ghi 07/12 trước khi chấm).

    python Experiment/CONDBASE-01/run.py      # máy, vài phút → out/report.json, report.txt

Điểm 128 tập con lấy từ SUBSET-01; chỉ học thêm hai bộ trộn chỉ điều kiện (ℓ_I^∅, ℓ_P^∅).
"""
import copy, importlib.util, itertools, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
SUB = ROOT / "Experiment/SUBSET-01"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

spec = importlib.util.spec_from_file_location("subset01", SUB / "run.py")
S01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S01)
G7, G7_EN, METHOD, col = S01.G7, S01.G7_EN, S01.METHOD, S01.col

P_IDX = [G7_EN.index(g) for g in ("LPCA", "LPCA norms", "age")]
I_IDX = [G7_EN.index(g) for g in ("ISPA", "XALL", "T3", "CCA", "age")]
FAM_P = ["LPCA", "LPCA norms"]
FAM_I = ["ISPA", "XALL", "T3", "CCA"]
PAIR = ["LPCA", "ISPA"]
MEAS_O, MEAS_D = ("OOF4", "M_MAV"), ("VAL4",)
NB = 200
CELLS_G, CELLS_NG = ["g/v4_en", "g/en_ext"], ["ng/v4_en", "ng/en_ext"]


def bits_of(groups):
    return tuple(1 if g in groups else 0 for g in G7_EN)


def main(mode="report"):
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ns = S01.load_ns()
    oof, dev, boot_oof, boot_dev = ns["oof"], ns["dev"], ns["boot_oof"], ns["boot_dev"]
    logistic, condition_matrix, rfx_conditions = ns["logistic"], ns["condition_matrix"], ns["rfx_conditions"]
    cross_fit, full_fit, f1_fit = ns["cross_fit"], ns["full_fit"], ns["f1_fit"]
    GROUPS, ALL = ns["GROUPS"], ns["ALL_STREAMS"]
    H7S = [s for s in ALL if s not in GROUPS["ImageBind"]]
    O = pd.read_parquet(SUB / "out/subsets_oof.parquet")
    D = pd.read_parquet(SUB / "out/subsets_dev.parquet")
    assert (O["key"].to_numpy() == oof["key"].to_numpy()).all() and (D["key"].to_numpy() == dev["key"].to_numpy()).all()
    print(f"nạp xong ({time.time() - t0:.0f} s)", flush=True)

    # hai bộ trộn chỉ điều kiện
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

    I0 = (cross_fit(oof, make_I0), full_fit(oof, dev, make_I0))
    P0 = (cross_fit(oof, make_P0), full_fit(oof, dev, make_P0))

    OC, DC, changed = {}, {}, []
    for bits in itertools.product([0, 1], repeat=7):
        c = col(bits)
        eP = not any(bits[i] for i in P_IDX)
        eI = not any(bits[i] for i in I_IDX)
        if eP and eI:
            o, d = I0[0] + P0[0], I0[1] + P0[1]
        elif eP:
            o, d = O[c].to_numpy(float) / 2 + P0[0], D[c].to_numpy(float) / 2 + P0[1]
        elif eI:
            o, d = O[c].to_numpy(float) / 2 + I0[0], D[c].to_numpy(float) / 2 + I0[1]
        else:
            o, d = O[c].to_numpy(float), D[c].to_numpy(float)
        if eP or eI:
            changed.append(bits)
        OC[c], DC[c] = o, d
    print(f"tập con đổi: {len(changed)} ({time.time() - t0:.0f} s)", flush=True)
    if mode == "extra":
        return extra(OC, DC, boot_oof, boot_dev, t0)

    # kiểm nối dây (b): cột {ISPA} / 2 = f1_fit học lại trên luồng ISPA
    bi = bits_of(["ISPA"])
    st_i = S01.streams_of(bi, GROUPS, H7S)
    re_o = cross_fit(oof, lambda t: f1_fit(t, st_i))
    chk_b = float(np.abs(re_o - O[col(bi)].to_numpy(float) / 2).max())
    print(f"kiểm (b) ISPA: {chk_b:.2e}", flush=True)
    assert chk_b <= 1e-9, chk_b

    memo = {}

    def st(key, o, d):
        if key not in memo:
            memo[key] = dict(po=estim.boot_eers(boot_oof, o, METHOD, unit=True).iloc[0],
                             bo=estim.boot_eers(boot_oof, o, METHOD),
                             pd=estim.boot_eers(boot_dev, d, METHOD, unit=True).iloc[0],
                             bd=estim.boot_eers(boot_dev, d, METHOD))
        return memo[key]

    stC = lambda c: st(("C", c), OC[c], DC[c])
    stO = lambda c: st(("O", c), O[c].to_numpy(float), D[c].to_numpy(float))
    # Shapley chỉ cần 200 lần rút đầu trên OOF: bộ rút cắt gọn (cùng 200 hàng đầu của bộ 1 000)
    b200 = copy.copy(boot_oof)
    b200.counts = boot_oof.counts[:NB]
    memo2 = {}

    def st2(key, o):
        if key not in memo2:
            memo2[key] = dict(po=estim.boot_eers(b200, o, METHOD, unit=True).iloc[0],
                              bo=estim.boot_eers(b200, o, METHOD))
        return memo2[key]

    s2C = lambda c: st2(("C", c), OC[c])
    s2O = lambda b: s2C(col(b)) if b not in changed else st2(("O", col(b)), O[col(b)].to_numpy(float))
    full = col((1,) * 7)

    # kiểm nối dây (a): cột không đổi trùng SUBSET-01
    chk_a = max(float(np.abs(OC[col(b)] - O[col(b)].to_numpy(float)).max())
                for b in itertools.product([0, 1], repeat=7) if b not in changed)
    print(f"kiểm (a) 109 cột: {chk_a:.2e}", flush=True)
    assert chk_a == 0.0

    def contrast(A, R):
        out = {}
        for part, meas in (("o", MEAS_O), ("d", MEAS_D)):
            for m in meas:
                out[m] = estim.summarize(A[f"p{part}"][m] - R[f"p{part}"][m],
                                         (A[f"b{part}"][m] - R[f"b{part}"][m]).to_numpy())
        return out

    def level(S):
        x = {}
        for part, meas in (("o", MEAS_O), ("d", MEAS_D)):
            for m in meas:
                x[m] = {"eer": float(S[f"p{part}"][m]),
                        "ci95": np.nanpercentile(S[f"b{part}"][m].to_numpy(), [2.5, 97.5]).round(3).tolist()}
        return x

    F = stC(full)
    res = {"method": METHOD, "full": level(F), "check_a": chk_a, "check_b": chk_b,
           "n_changed": len(changed)}
    E = stC(col((0,) * 7))
    res["B1_empty"] = level(E) | {
        "cells_point": {k: float(E["po"][k]) for k in CELLS_G + CELLS_NG},
        "g_mean": float(E["po"][CELLS_G].mean()), "ng_mean": float(E["po"][CELLS_NG].mean())}

    def keep(groups):
        c = col(bits_of(groups))
        return {"groups": list(groups), "level": level(stC(c)), "vs_full": contrast(stC(c), F),
                "old_vs_full": contrast(stO(c), stO(full))}

    res["K1"] = {g: keep([g]) for g in G7_EN}
    res["K2"] = {"P": keep(FAM_P), "I": keep(FAM_I), "P_age": keep(FAM_P + ["age"]), "I_age": keep(FAM_I + ["age"])}
    res["K3"] = keep(PAIR)
    cp = stC(col(bits_of(PAIR)))
    res["K4"] = {"pair_minus_LPCA": contrast(cp, stC(col(bits_of(["LPCA"])))),
                 "pair_minus_ISPA": contrast(cp, stC(col(bits_of(["ISPA"]))))}

    def verdicts(x):
        return [x["vs_full"][m]["verdict"] for m in MEAS_O]
    res["read_K1"] = {g: verdicts(res["K1"][g]) for g in G7_EN}
    res["read_K1_all_loss"] = all(v == ["harm", "harm"] for v in res["read_K1"].values())
    vp, vi = verdicts(res["K2"]["P"]), verdicts(res["K2"]["I"])
    if vp == ["harm", "harm"] and vi == ["harm", "harm"]:
        res["read_K2"] = "the two families are complementary"
    elif vp == ["equiv", "equiv"] or vi == ["equiv", "equiv"]:
        res["read_K2"] = "one family not needed given the other"
    else:
        res["read_K2"] = f"inconclusive (P {vp}, I {vi})"
    v3 = verdicts(res["K3"])
    res["read_K3"] = ("the two main cosines carry the system" if v3 == ["equiv", "equiv"]
                      else "the auxiliary groups are jointly needed" if "harm" in v3 else f"inconclusive {v3}")
    v4 = [res["K4"][k][m]["verdict"] for k in res["K4"] for m in MEAS_O]
    res["read_K4"] = "each family's cosine adds to the other's" if all(v == "help" for v in v4) else f"not all gain {v4}"

    # Shapley trong hai trò chơi (điểm + 200 lần rút); thêm tổng riêng ô g / ng của OOF4 (mô tả)
    meas_sh = ("OOF4", "M_MAV", "G2", "NG2")

    def val_of(S, base):
        out = {}
        for m in meas_sh:
            if m in ("G2", "NG2"):
                cells = CELLS_G if m == "G2" else CELLS_NG
                p, b = float(S["po"][cells].mean()), S["bo"][cells].mean(axis=1).to_numpy()[:NB]
            else:
                p, b = float(S["po"][m]), S["bo"][m].to_numpy()[:NB]
            bp, bb = base[m]
            out[m] = (bp - p, bb - b)
        return out

    def base_of(S):
        if S is None:
            return {m: (50.0, np.full(NB, 50.0)) for m in meas_sh}
        o = {}
        for m in meas_sh:
            if m in ("G2", "NG2"):
                cells = CELLS_G if m == "G2" else CELLS_NG
                o[m] = (float(S["po"][cells].mean()), S["bo"][cells].mean(axis=1).to_numpy()[:NB])
            else:
                o[m] = (float(S["po"][m]), S["bo"][m].to_numpy()[:NB])
        return o

    baseC, baseO = base_of(E), base_of(None)
    valC, valO = {}, {}
    for bits in itertools.product([0, 1], repeat=7):
        c = col(bits)
        valC[bits] = val_of(s2C(c), baseC)
        valO[bits] = ({m: (0.0, np.zeros(NB)) for m in meas_sh} if sum(bits) == 0 else val_of(s2O(bits), baseO))

    def shapley(val):
        out = {}
        for i, g in enumerate(G7_EN):
            acc = {m: [0.0, np.zeros(NB)] for m in meas_sh}
            for bits in itertools.product([0, 1], repeat=7):
                if bits[i]:
                    continue
                k = sum(bits)
                w = math.factorial(k) * math.factorial(6 - k) / math.factorial(7)
                wi = tuple(1 if j == i else b for j, b in enumerate(bits))
                for m in meas_sh:
                    acc[m][0] += w * (val[wi][m][0] - val[bits][m][0])
                    acc[m][1] = acc[m][1] + w * (val[wi][m][1] - val[bits][m][1])
            out[g] = acc
        return out

    shC, shO = shapley(valC), shapley(valO)
    full_pt = {m: float(F["po"][m]) for m in MEAS_O}
    chk_c = max(abs(sum(shC[g][m][0] for g in G7_EN) - (baseC[m][0] - full_pt[m])) for m in MEAS_O)
    print(f"kiểm (c) tổng Shapley: {chk_c:.2e}", flush=True)
    assert chk_c <= 1e-9, chk_c
    res["check_c"] = chk_c
    pc = lambda a: np.nanpercentile(a, [2.5, 97.5]).round(3).tolist()
    res["B4_shapley"] = {g: {m: {"C": shC[g][m][0], "C_ci95": pc(shC[g][m][1]),
                                 "old": shO[g][m][0], "old_ci95": pc(shO[g][m][1]),
                                 "diff": shC[g][m][0] - shO[g][m][0],
                                 "diff_ci95": pc(shC[g][m][1] - shO[g][m][1])} for m in meas_sh}
                         for g in G7_EN}
    res["R5_conditions_credit"] = [g for g in G7_EN
                                   if res["B4_shapley"][g]["OOF4"]["diff"] <= -0.3
                                   and res["B4_shapley"][g]["OOF4"]["diff_ci95"][1] < 0]

    # ba cách nhìn + tổng + tỉ số; LOO lấy từ cột không đổi
    views, sums = {}, {}
    for m in MEAS_O:
        alone, shv, loo = {}, {}, {}
        for i, g in enumerate(G7_EN):
            alone[g] = valC[bits_of([g])][m][0]
            shv[g] = shC[g][m][0]
            loo[g] = float(s2C(col(tuple(0 if j == i else 1 for j in range(7))))["po"][m]) - full_pt[m]
        views[m] = {g: {"alone": alone[g], "shapley": shv[g], "loo": loo[g],
                        "alone_old": valO[bits_of([g])][m][0], "shapley_old": shO[g][m][0]} for g in G7_EN}
        sA, sS, sL = sum(alone.values()), sum(shv.values()), sum(loo.values())
        sAo, sSo = sum(v["alone_old"] for v in views[m].values()), sum(v["shapley_old"] for v in views[m].values())
        rk = lambda d: sorted(d, key=d.get, reverse=True)
        sums[m] = {"alone": sA, "shapley": sS, "loo": sL, "ratio_alone_shapley": sA / sS, "ratio_loo_shapley": sL / sS,
                   "alone_old": sAo, "shapley_old": sSo, "ratio_alone_shapley_old": sAo / sSo,
                   "ratio_loo_shapley_old": sL / sSo, "order_holds": sA > sS > sL,
                   "top2_C": rk(shv)[:2], "top2_old": rk({g: views[m][g]["shapley_old"] for g in G7_EN})[:2],
                   "kendall_tau": float(kendalltau([shv[g] for g in G7_EN],
                                                   [views[m][g]["shapley_old"] for g in G7_EN])[0])}
    res["B3_views"], res["B3_sums"] = views, sums
    res["B6"] = {m: {"sum_C": sum(shC[g][m][0] for g in G7_EN), "empty": baseC[m][0]} for m in ("G2", "NG2")}
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    # in tóm tắt
    L = []
    e = res["B1_empty"]
    L.append(f"B1 rỗng (chỉ điều kiện): OOF4 {e['OOF4']['eer']:.2f} {e['OOF4']['ci95']} | M_MAV {e['M_MAV']['eer']:.2f} "
             f"{e['M_MAV']['ci95']} | VAL4 {e['VAL4']['eer']:.2f} | ô g {e['g_mean']:.2f} ô ng {e['ng_mean']:.2f} "
             f"| H7s OOF4 {full_pt['OOF4']:.2f} M_MAV {full_pt['M_MAV']:.2f}")
    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
    for g in G7_EN:
        k = res["K1"][g]
        L.append(f"K1 {g:11s} Δ OOF4 {f(k['vs_full']['OOF4'])} | MAV {f(k['vs_full']['M_MAV'])} | VAL4 {f(k['vs_full']['VAL4'])}"
                 f" | cũ OOF4 {k['old_vs_full']['OOF4']['delta']:+.2f}")
    for n in ("P", "I", "P_age", "I_age"):
        k = res["K2"][n]
        L.append(f"K2 {n:5s} Δ OOF4 {f(k['vs_full']['OOF4'])} | MAV {f(k['vs_full']['M_MAV'])} | VAL4 {f(k['vs_full']['VAL4'])}"
                 f" | cũ OOF4 {k['old_vs_full']['OOF4']['delta']:+.2f} MAV {k['old_vs_full']['M_MAV']['delta']:+.2f}")
    k = res["K3"]
    L.append(f"K3 pair Δ OOF4 {f(k['vs_full']['OOF4'])} | MAV {f(k['vs_full']['M_MAV'])}")
    for n, x in res["K4"].items():
        L.append(f"K4 {n}: OOF4 {f(x['OOF4'])} | MAV {f(x['M_MAV'])} | VAL4 {f(x['VAL4'])}")
    L.append(f"đọc: K1 tất cả tổn thất {res['read_K1_all_loss']} | K2 {res['read_K2']} | K3 {res['read_K3']} | K4 {res['read_K4']}")
    for m in MEAS_O:
        L.append(f"[{m}] nhóm: giữ riêng C (cũ) | Shapley C [CI95] (cũ) | φC−φ [CI95] | LOO")
        for g in G7_EN:
            v, b = views[m][g], res["B4_shapley"][g][m]
            L.append(f"  {g:11s} {v['alone']:6.2f} ({v['alone_old']:6.2f}) | {v['shapley']:5.2f} {b['C_ci95']} "
                     f"({v['shapley_old']:5.2f}) | {b['diff']:+.2f} {b['diff_ci95']} | {v['loo']:+.2f}")
        s = sums[m]
        L.append(f"  tổng: giữ riêng {s['alone']:.2f} (cũ {s['alone_old']:.2f}) | Shapley {s['shapley']:.2f} (cũ {s['shapley_old']:.2f})"
                 f" | LOO {s['loo']:.2f} | giữ riêng/Shapley {s['ratio_alone_shapley']:.2f} (cũ {s['ratio_alone_shapley_old']:.2f})"
                 f" | LOO/Shapley {s['ratio_loo_shapley']:.3f} (cũ {s['ratio_loo_shapley_old']:.3f}) | thứ tự {s['order_holds']}"
                 f" | hai đầu C {s['top2_C']} cũ {s['top2_old']} | τ {s['kendall_tau']:.2f}")
    L.append(f"B6 tổng φC ô g {res['B6']['G2']['sum_C']:.2f} (rỗng {res['B6']['G2']['empty']:.2f}) | "
             f"ô ng {res['B6']['NG2']['sum_C']:.2f} (rỗng {res['B6']['NG2']['empty']:.2f})")
    L.append(f"R5 nhóm có công Shapley cũ một phần là của biến điều kiện: {res['R5_conditions_credit']}")
    L.append(f"kiểm a {chk_a:.1e} b {chk_b:.1e} c {chk_c:.1e}; {res['seconds']:.0f} s")
    txt = "\n".join(L)
    print(txt, flush=True)
    (HERE / "report.txt").write_text(txt + "\n", encoding="utf-8")


def extra(OC, DC, boot_oof, boot_dev, t0):
    # Ghi thêm 08/12, sau khi có kết quả, chỉ để vẽ / mô tả cho bài (không vào luật): ước lượng điểm của cả 127
    # tập con trong trò chơi C, biên tốt nhất theo cỡ, đường tham lam, và CI95 (200 lần rút) của giá trị giữ riêng.
    b200 = copy.copy(boot_oof)
    b200.counts = boot_oof.counts[:NB]
    pt = {}
    for bits in itertools.product([0, 1], repeat=7):
        c = col(bits)
        po = estim.boot_eers(boot_oof, OC[c], METHOD, unit=True).iloc[0]
        pdv = estim.boot_eers(boot_dev, DC[c], METHOD, unit=True).iloc[0]
        pt[bits] = {"OOF4": float(po["OOF4"]), "M_MAV": float(po["M_MAV"]), "VAL4": float(pdv["VAL4"])}
    full = pt[(1,) * 7]
    lat = [{"k": sum(b), "groups": [g for g, x in zip(G7_EN, b) if x], **v,
            **{f"d_{m}": v[m] - full[m] for m in ("OOF4", "M_MAV", "VAL4")}}
           for b, v in pt.items() if sum(b) > 0]
    front = [min((r for r in lat if r["k"] == k), key=lambda r: r["OOF4"]) for k in range(1, 7)]
    byset = {frozenset(r["groups"]): r for r in lat}
    path, cur = [], frozenset()
    while len(cur) < 7:
        g = min((g for g in G7_EN if g not in cur), key=lambda g: byset[cur | {g}]["OOF4"])
        cur = cur | {g}
        path.append({"add": g, **{m: byset[cur][m] for m in ("OOF4", "M_MAV", "VAL4")}})
    e = estim.boot_eers(b200, OC[col((0,) * 7)], METHOD)
    alone_ci = {}
    for g in G7_EN:
        b = estim.boot_eers(b200, OC[col(bits_of([g]))], METHOD)
        alone_ci[g] = {m: np.nanpercentile((e[m] - b[m]).to_numpy(), [2.5, 97.5]).round(3).tolist()
                       for m in ("OOF4", "M_MAV")}
    out = {"full": full, "empty": pt[(0,) * 7], "lattice": lat, "frontier": front, "greedy": path,
           "alone_ci95": alone_ci, "seconds": time.time() - t0}
    json.dump(out, open(OUT / "extra.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("biên:", [(r["groups"], round(r["d_OOF4"], 2)) for r in front])
    print("tham lam:", " → ".join(f"{p['add']} {p['OOF4']:.2f}" for p in path))
    print(f"xong extra ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["report"]))
