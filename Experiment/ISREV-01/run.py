"""ISREV-01: hai phân tích bổ sung cho bài P2 theo một lượt đọc phản biện 13/12 (luật: README.md, ghi trước khi tính).

    python Experiment/ISREV-01/run.py A     # Holm / BH cho 7 phép bỏ nhóm, từ giá trị p đã lưu của REVSTAT-01
    python Experiment/ISREV-01/run.py B     # trò chơi cốt lõi khi LPCA (L0x) và ISPA (IF0) học lại không có người phụ bị cờ
"""
import copy, importlib.util, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
N, SEED, MARGIN, BLOCK = 10000, 1, 0.3, 1000
G7_EN = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]     # thứ tự bit của SUBSET-01
MEAS = ("OOF4", "M_MAV")


def holm(p):
    p, adj, run = np.asarray(p, float), np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bh(p):
    p, m = np.asarray(p, float), len(p)
    adj, run = np.empty(m), 1.0
    for k, i in enumerate(np.argsort(p)[::-1]):
        run = min(run, p[i] * m / (m - k))
        adj[i] = run
    return adj


def part_a():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]) and np.allclose(bh([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])
    rv = json.load(open(ROOT / "Experiment/REVSTAT-01/out/revstat.json", encoding="utf-8"))
    assert rv["N"] == N and rv["SEED"] == SEED
    floor = 2 / (N + 1)
    rows = {m: {g: rv["face"][f"nest drop {g}"][m] for g in G7_EN} for m in MEAS}
    praw = {m: np.array([max(rows[m][g]["p2"], floor) for g in G7_EN]) for m in MEAS}
    pooled = np.concatenate([praw[m] for m in MEAS])
    hp, bp = holm(pooled), bh(pooled)
    res = {"N": N, "p_floor": floor, "alpha": 0.05, "family": "7 phép bỏ nhóm của một thước đo (lồng, 10 000 lần rút theo người mặt)",
           "measures": {}}
    lines = ["ISREV-01 phần A: Holm / BH cho 7 phép bỏ nhóm (thủ tục lồng)", ""]
    for j, m in enumerate(MEAS):
        h, b = holm(praw[m]), bh(praw[m])
        res["measures"][m] = {}
        lines.append(f"{m}:  nhóm            Δ      CI95               nhãn    p        Holm     BH       Holm-14  BH-14")
        for i, g in enumerate(G7_EN):
            x = rows[m][g]
            keep = lambda padj: bool(x["verdict"] == "harm" and padj < 0.05)
            res["measures"][m][g] = {"delta": x["delta"], "ci95": x["ci95"], "verdict": x["verdict"], "p": float(praw[m][i]),
                                     "p_holm": float(h[i]), "p_bh": float(b[i]), "p_holm14": float(hp[7 * j + i]),
                                     "p_bh14": float(bp[7 * j + i]), "loss_holm": keep(h[i]), "loss_bh": keep(b[i]),
                                     "loss_holm14": keep(hp[7 * j + i]), "loss_bh14": keep(bp[7 * j + i])}
            lines.append(f"      {g:14s} {x['delta']:+.2f}  {str(x['ci95']):18s} {x['verdict']:7s} {praw[m][i]:.4f}   {h[i]:.4f}   "
                         f"{b[i]:.4f}   {hp[7 * j + i]:.4f}   {bp[7 * j + i]:.4f}")
        lines.append("")
    res["summary"] = {m: {k: [g for g in G7_EN if res["measures"][m][g][k]] for k in ("loss_holm", "loss_bh", "loss_holm14", "loss_bh14")}
                      | {"loss_raw": [g for g in G7_EN if rows[m][g]["verdict"] == "harm"]} for m in MEAS}
    lines.append("còn nhãn loss: " + json.dumps(res["summary"], ensure_ascii=False))
    OUT.mkdir(exist_ok=True)
    json.dump(res, open(OUT / "isrev_A.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return lines


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def part_b():
    import pandas as pd
    t0 = time.time()
    sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
    import estim
    S01 = load("subset01", ROOT / "Experiment/SUBSET-01/run.py")
    ISC = load("ispa_score_b", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
    assert S01.G7_EN == G7_EN
    ns = S01.load_ns()
    GROUPS, ALL, base_folders, merged = ns["GROUPS"], ns["ALL_STREAMS"], ns["base_folders"], ns["merged"]
    Z_F1, RFX_NG, cross_fit, f1_fit, rfx_fit = ns["Z_F1"], ns["RFX_NG"], ns["cross_fit"], ns["f1_fit"], ns["rfx_fit"]
    logistic, condition_matrix, rfx_conditions = ns["logistic"], ns["condition_matrix"], ns["rfx_conditions"]
    H7S = [s for s in ALL if s not in GROUPS["ImageBind"]]
    ref = ns["oof"]
    fo = dict(base_folders)
    fo["rfx"], fo["ca"] = ISC.arm_folder("L0x", "rfx"), ISC.arm_folder("IF0", "ca")
    assert fo["rfx"] is not None and fo["ca"] is not None, fo
    print("thư mục nhánh:", {k: str(v) for k, v in fo.items()}, flush=True)
    clean = merged(fo, "oof")
    assert (clean["key"].to_numpy() == ref["key"].to_numpy()).all(), "thứ tự cặp của bảng sạch khác bảng gốc"
    num = [c for c in ref.columns if c in clean.columns and pd.api.types.is_numeric_dtype(ref[c])]
    differ = [c for c in num if float(np.nanmax(np.abs(clean[c].to_numpy(float) - ref[c].to_numpy(float)))) > 1e-9]
    used = [s for s in differ if s in H7S]
    print("cột số khác giữa bảng sạch và bảng gốc:", differ, "| trong đó là luồng của H7s:", used, flush=True)
    assert set(used) == set(GROUPS[S01.G7[0]]) | set(GROUPS[S01.G7[1]]) | set(GROUPS[S01.G7[2]]), used

    def bits_of(groups):
        return tuple(1 if g in groups else 0 for g in G7_EN)

    SUBSETS = {"full": bits_of(G7_EN), "empty": bits_of([]), "pair": bits_of(["LPCA", "ISPA"])}
    SUBSETS |= {f"loo:{g}": bits_of([h for h in G7_EN if h != g]) for g in G7_EN}
    SUBSETS |= {f"only:{g}": bits_of([g]) for g in G7_EN}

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

    def game(table):
        # s_S = (logit ISPA-họ nếu còn luồng, không thì bản chỉ điều kiện) + (logit LPCA nếu còn luồng, không thì bản chỉ điều kiện)
        I0, P0 = cross_fit(table, make_I0), cross_fit(table, make_P0)
        fc, rc, cols = {}, {}, {}
        for name, bits in SUBSETS.items():
            st = S01.streams_of(bits, GROUPS, H7S)
            fk, rk = tuple(s for s in Z_F1 if s in st), tuple(s for s in RFX_NG if s in st)
            if fk and fk not in fc:
                fc[fk] = cross_fit(table, lambda t, st=st: f1_fit(t, st))
            if rk and rk not in rc:
                rc[rk] = cross_fit(table, lambda t, st=st: rfx_fit(t, st))
            cols[name] = (fc[fk] if fk else I0) + (rc[rk] if rk else P0)
        return cols, I0, P0

    R, I0r, P0r = game(ref)
    print(f"trò chơi hệ tham chiếu xong ({time.time() - t0:.0f} s)", flush=True)
    # kiểm nối dây với SUBSET-01 (cột đủ, 7 cột bỏ một nhóm; cột một nhóm theo công thức CONDBASE-01)
    SO = pd.read_parquet(ROOT / "Experiment/SUBSET-01/out/subsets_oof.parquet")
    assert (SO["key"].to_numpy() == ref["key"].to_numpy()).all()
    worst = 0.0
    P_IDX = [G7_EN.index(g) for g in ("LPCA", "LPCA norms", "age")]
    I_IDX = [G7_EN.index(g) for g in ("ISPA", "XALL", "T3", "CCA", "age")]
    for name, bits in SUBSETS.items():
        o = SO[S01.col(bits)].to_numpy(float)
        eP, eI = not any(bits[i] for i in P_IDX), not any(bits[i] for i in I_IDX)
        want = I0r + P0r if eP and eI else o / 2 + P0r if eP else o / 2 + I0r if eI else o
        worst = max(worst, float(np.abs(want - R[name]).max()))
    print(f"kiểm nối dây với SUBSET-01 / CONDBASE-01: sai khác lớn nhất {worst:.1e}", flush=True)
    assert worst <= 1e-9, worst
    X, _, _ = game(clean)
    print(f"trò chơi hệ sạch xong ({time.time() - t0:.0f} s)", flush=True)

    boot = ns["Boot"](ref, "oof", N, SEED)

    def draws(score):
        parts = []
        for b in range(0, N, BLOCK):
            bb = copy.copy(boot)
            bb.counts = boot.counts[b:b + BLOCK]
            parts.append(estim.boot_eers(bb, score, "official")[list(MEAS)])
        return estim.boot_eers(boot, score, "official", unit=True)[list(MEAS)].iloc[0], pd.concat(parts, ignore_index=True)

    ST = {}
    for sysname, cols in (("ref", R), ("clean", X)):
        for name, s in cols.items():
            ST[(sysname, name)] = draws(s)
        print(f"bootstrap {sysname} xong ({time.time() - t0:.0f} s)", flush=True)

    def summ(pt, dr):
        return estim.summarize(float(pt), np.asarray(dr, float), MARGIN)

    def ratio(pt, dr):
        lo, hi = np.nanpercentile(dr, [2.5, 97.5])
        return {"point": float(pt), "ci95": [round(float(lo), 3), round(float(hi), 3)]}

    def con(a, r, m):       # M(a) − M(r)
        return summ(ST[a][0][m] - ST[r][0][m], ST[a][1][m] - ST[r][1][m])

    res = {"N": N, "SEED": SEED, "folders": {k: str(v) for k, v in fo.items()}, "wiring_max_abs": worst,
           "columns_differ": differ, "measures": {}}
    for m in MEAS:
        out = {"M_ref": float(ST[("ref", "full")][0][m]), "M_clean": float(ST[("clean", "full")][0][m]),
               "B1_sys": con(("clean", "full"), ("ref", "full"), m), "B2_loo": {}, "B3": {}, "B4_pair": {}}
        for sysname in ("ref", "clean"):
            full, empty = ST[(sysname, "full")], ST[(sysname, "empty")]
            out["B2_loo"][sysname] = {g: con((sysname, f"loo:{g}"), (sysname, "full"), m) for g in G7_EN}
            out["B4_pair"][sysname] = con((sysname, "pair"), (sysname, "full"), m)
            vN = (empty[0][m] - full[0][m], empty[1][m] - full[1][m])
            al = (sum(empty[0][m] - ST[(sysname, f"only:{g}")][0][m] for g in G7_EN),
                  sum(empty[1][m] - ST[(sysname, f"only:{g}")][1][m] for g in G7_EN))
            lo = (sum(ST[(sysname, f"loo:{g}")][0][m] - full[0][m] for g in G7_EN),
                  sum(ST[(sysname, f"loo:{g}")][1][m] - full[1][m] for g in G7_EN))
            out["B3"][sysname] = {"vN": summ(*vN), "M_empty": float(empty[0][m]), "ratio_alone": ratio(al[0] / vN[0], al[1] / vN[1]),
                                  "ratio_rem": ratio(lo[0] / vN[0], lo[1] / vN[1])}
        res["measures"][m] = out
    # kiểm nối dây bộ rút: Δ_LOO(LPCA) học chéo của hệ tham chiếu phải trùng REVSTAT-01 ("T2 drop LPCA", 10 000 lần rút)
    rv = json.load(open(ROOT / "Experiment/REVSTAT-01/out/revstat.json", encoding="utf-8"))["face"]["T2 drop LPCA"]
    chk = max(abs(res["measures"][m]["B2_loo"]["ref"]["LPCA"]["delta"] - rv[m]["delta"]) for m in MEAS)
    chk_ci = max(abs(a - b) for m in MEAS for a, b in zip(res["measures"][m]["B2_loo"]["ref"]["LPCA"]["ci95"], rv[m]["ci95"]))
    res["wiring_revstat"] = {"delta": chk, "ci95": chk_ci}
    print(f"kiểm bộ rút với REVSTAT-01: Δ lệch {chk:.1e}, CI lệch {chk_ci:.3f}", flush=True)
    assert chk <= 1e-6 and chk_ci <= 0.002, res["wiring_revstat"]
    # luật đọc §3.6
    v = lambda sysname, g, m: res["measures"][m]["B2_loo"][sysname][g]["verdict"]
    rule = {"removal_same": all(v("clean", g, m) == v("ref", g, m) for g in ("LPCA", "ISPA") for m in MEAS),
            "ratios_same_side": all(res["measures"][m]["B3"]["clean"]["ratio_alone"]["ci95"][0] > 1
                                    and res["measures"][m]["B3"]["clean"]["ratio_rem"]["ci95"][1] < 1 for m in MEAS),
            "pair_same": all(res["measures"][m]["B4_pair"]["clean"]["verdict"] == res["measures"][m]["B4_pair"]["ref"]["verdict"]
                             for m in MEAS)}
    rule["all"] = all(rule.values())
    res["rule"] = rule
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "isrev_B.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    lines = ["ISREV-01 phần B: trò chơi cốt lõi (học chéo), hệ tham chiếu so với hệ có LPCA (L0x) và ISPA (IF0) học lại không có "
             "74 người phụ bị cờ", f"thư mục: {res['folders']}", f"kiểm nối dây: SUBSET {worst:.1e}; bộ rút REVSTAT Δ {chk:.1e}, CI {chk_ci:.3f}", ""]
    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
    for m in MEAS:
        o = res["measures"][m]
        lines += [f"{m}: M tham chiếu {o['M_ref']:.2f}, M sạch {o['M_clean']:.2f}; B1 Δ_sys {f(o['B1_sys'])}"]
        for g in G7_EN:
            lines.append(f"   bỏ {g:11s} tham chiếu {f(o['B2_loo']['ref'][g]):38s} | sạch {f(o['B2_loo']['clean'][g])}")
        for sysname in ("ref", "clean"):
            b = o["B3"][sysname]
            lines.append(f"   {sysname:5s} v(N) {b['vN']['delta']:.2f}; R_alone {b['ratio_alone']['point']:.2f} {b['ratio_alone']['ci95']}; "
                         f"R_rem {b['ratio_rem']['point']:.2f} {b['ratio_rem']['ci95']}; cặp {f(o['B4_pair'][sysname])}")
        lines.append("")
    lines.append("luật đọc §3.6: " + json.dumps(rule))
    return lines


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "A"
    out = part_a() if part == "A" else part_b()
    OUT.mkdir(exist_ok=True)
    (OUT / f"report_{part}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
