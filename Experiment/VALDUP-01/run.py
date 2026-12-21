"""VALDUP-01: bỏ khỏi đánh giá những người bị kiểm trùng VGG-Face gắn cờ (luật: README.md, ghi 08/12 trước khi chạy).

    python Experiment/VALDUP-01/run.py      # máy, vài phút → out/report.json, report.txt

(a) VAL4-dup: bỏ khỏi bảng dev mọi cặp chạm người giữ ra bị cờ. (b) OOF-clean: bỏ khỏi bảng OOF mọi cặp chạm 51 người có nhãn
bị cờ. Điểm giữ nguyên; bộ rút theo người mặt dựng lại trên bảng thu hẹp (lớp Boot của notebook 32, 1 000 lần, seed 0).
"""
import importlib.util, itertools, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "Experiment"
OUT = HERE / "out"
DEVD = ROOT / "docs/he_thong/r01_dev"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S01 = load_mod("subset01", EXP / "SUBSET-01/run.py")
FA = load_mod("fuserabl", EXP / "FUSERABL-01/run.py")
G7_EN, col, METHOD = S01.G7_EN, S01.col, S01.METHOD
P_IDX = [G7_EN.index(g) for g in ("LPCA", "LPCA norms", "age")]
I_IDX = [G7_EN.index(g) for g in ("ISPA", "XALL", "T3", "CCA", "age")]
KEEP = {"K1:" + g: [g] for g in G7_EN} | {"K2:P": ["LPCA", "LPCA norms"], "K2:I": ["ISPA", "XALL", "T3", "CCA"],
                                           "K2:P_age": ["LPCA", "LPCA norms", "age"],
                                           "K2:I_age": ["ISPA", "XALL", "T3", "CCA", "age"], "K3": ["LPCA", "ISPA"]}
MO, MD = ("OOF4", "M_MAV"), ("VAL4",)


def bits_of(groups):
    return tuple(1 if g in groups else 0 for g in G7_EN)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ns = S01.load_ns()
    oof, dev, Boot = ns["oof"], ns["dev"], ns["Boot"]
    logistic, condition_matrix, rfx_conditions = ns["logistic"], ns["condition_matrix"], ns["rfx_conditions"]
    cross_fit, full_fit, system = ns["cross_fit"], ns["full_fit"], ns["system"]
    H7S = [s for s in ns["ALL_STREAMS"] if s not in ns["GROUPS"]["ImageBind"]]
    SO = pd.read_parquet(EXP / "SUBSET-01/out/subsets_oof.parquet")
    SD = pd.read_parquet(EXP / "SUBSET-01/out/subsets_dev.parquet")
    assert (SO["key"].to_numpy() == oof["key"].to_numpy()).all() and (SD["key"].to_numpy() == dev["key"].to_numpy()).all()

    # ---- cột điểm: (OOF, dev) ----
    cols = {"base": (SO[col((1,) * 7)].to_numpy(float), SD[col((1,) * 7)].to_numpy(float))}
    for i, g in enumerate(G7_EN):
        c = col(tuple(0 if j == i else 1 for j in range(7)))
        cols["drop:" + g] = (SO[c].to_numpy(float), SD[c].to_numpy(float))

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

    def game_c(bits):
        c = col(bits)
        eP, eI = not any(bits[i] for i in P_IDX), not any(bits[i] for i in I_IDX)
        o, d = SO[c].to_numpy(float), SD[c].to_numpy(float)
        if eP and eI:
            return I0[0] + P0[0], I0[1] + P0[1]
        if eP:
            return o / 2 + P0[0], d / 2 + P0[1]
        if eI:
            return o / 2 + I0[0], d / 2 + I0[1]
        return o, d

    for k, groups in KEEP.items():
        cols[k] = game_c(bits_of(groups))
    for k, (_, kw) in FA.ARMS.items():
        cols["fuser:" + k] = tuple(system(oof, dev, H7S, **kw)["H7"])
    assert np.abs(system(oof, dev, H7S)["H7"][0] - cols["base"][0]).max() <= 1e-9
    # 59 lượt công thức (hình held-out): như EERPIN-01
    O = pd.read_parquet(DEVD / "oof_scores.parquet")
    D = pd.read_parquet(DEVD / "dev_scores.parquet")
    assert (O["key"].to_numpy() == oof["key"].to_numpy()).all() and (D["key"].to_numpy() == dev["key"].to_numpy()).all()
    meta = {a["tag"]: a for a in json.load(open(DEVD / "dev_all.json", encoding="utf-8"))["arms"]}
    runs = []
    for tag, m in meta.items():
        if m.get("ref") and f"{m['ref']}|H7s" in O.columns:
            for t in (tag, m["ref"]):
                cols["run:" + t] = (O[f"{t}|H7s"].to_numpy(float), D[f"{t}|H7s"].to_numpy(float))
            runs.append((tag, m["ref"]))
    print(f"cột điểm: {len(cols)}, lượt công thức: {len(runs)} ({time.time() - t0:.0f} s)", flush=True)

    comps = [("drop:" + g, "base", "T2") for g in G7_EN] + [(k, "base", "T3") for k in KEEP] \
        + [("K3", "K1:LPCA", "K4"), ("K3", "K1:ISPA", "K4")] + [("fuser:" + k, "base", "T4") for k in FA.ARMS]

    # ---- người bị cờ ----
    ov = pd.read_csv(EXP / "ISPA-FACTOR-01/out/aux_overlap.csv")
    flagged = set(ov.loc[ov["flagged"], "labelled"])
    dev_people = set(dev["face_person"]) | set(dev["voice_person"])
    oof_people = set(oof["face_person"]) | set(oof["voice_person"])
    held = flagged & dev_people
    lab = flagged & oof_people
    print(f"bị cờ: {len(flagged)} người; thuộc tập giữ ra: {sorted(held)}; thuộc OOF: {len(lab)}", flush=True)
    keep_dev = ~(dev["face_person"].isin(held) | dev["voice_person"].isin(held)).to_numpy()
    keep_oof = ~(oof["face_person"].isin(lab) | oof["voice_person"].isin(lab)).to_numpy()

    def setup(m_oof, m_dev):
        to, td = oof[m_oof].reset_index(drop=True), dev[m_dev].reset_index(drop=True)
        bo = ns["boot_oof"] if m_oof.all() else Boot(to, "oof", 1000, 0)
        bd = ns["boot_dev"] if m_dev.all() else Boot(td, "dev", 1000, 0)
        return to, td, bo, bd

    def evaluate(m_oof, m_dev, with_runs):
        to, td, bo, bd = setup(m_oof, m_dev)
        memo = {}

        def st(name):
            if name not in memo:
                o, d = cols[name][0][m_oof], cols[name][1][m_dev]
                memo[name] = dict(po=estim.boot_eers(bo, o, METHOD, unit=True).iloc[0], bo=estim.boot_eers(bo, o, METHOD),
                                  pd=estim.boot_eers(bd, d, METHOD, unit=True).iloc[0], bd=estim.boot_eers(bd, d, METHOD))
            return memo[name]

        def contrast(a, r, meas_o=MO, meas_d=MD):
            A, R = st(a), st(r)
            out = {}
            for part, meas in (("o", meas_o), ("d", meas_d)):
                for m in meas:
                    out[m] = estim.summarize(A[f"p{part}"][m] - R[f"p{part}"][m], (A[f"b{part}"][m] - R[f"b{part}"][m]).to_numpy())
            return out
        res = {"n_pairs_oof": int(m_oof.sum()), "n_pairs_dev": int(m_dev.sum()),
               "base": {m: float(st("base")["po"][m]) for m in MO} | {"VAL4": float(st("base")["pd"]["VAL4"])},
               "comps": {f"{a}|{r}": {"table": tb} | contrast(a, r) for a, r, tb in comps}}
        if with_runs:
            rr = {}
            for tag, ref in runs:
                c = contrast("run:" + tag, "run:" + ref, ("OOF4",), ("VAL4",))
                rr[tag] = {"OOF4": c["OOF4"]["delta"], "VAL4": c["VAL4"]["delta"], "VAL4_ci95": c["VAL4"]["ci95"]}
            x = np.array([v["OOF4"] for v in rr.values()]); y = np.array([v["VAL4"] for v in rr.values()])
            res["runs"] = {"n": len(rr), "rho": float(spearmanr(x, y).statistic),
                           "excl0": [t for t, v in rr.items() if v["VAL4_ci95"][0] > 0 or v["VAL4_ci95"][1] < 0],
                           "med_width": float(np.median([v["VAL4_ci95"][1] - v["VAL4_ci95"][0] for v in rr.values()])),
                           "arms": rr}
        # mô tả: tổng ba cách nhìn của trò chơi C (ước lượng điểm, chỉ OOF)
        if not m_oof.all() or True:
            pt = lambda name: {m: float(estim.boot_eers(bo, cols_c[name][m_oof], METHOD, unit=True).iloc[0][m]) for m in MO}
            e, f = pt("empty"), pt("full")
            views = {}
            for m in MO:
                alone = sum(e[m] - pt(f"alone:{g}")[m] for g in G7_EN)
                loo = sum(float(estim.boot_eers(bo, cols[f"drop:{g}"][0][m_oof], METHOD, unit=True).iloc[0][m]) - f[m] for g in G7_EN)
                views[m] = {"empty": e[m], "full": f[m], "sum_alone": alone, "sum_loo": loo, "gain": e[m] - f[m],
                            "ratio_alone_gain": alone / (e[m] - f[m]), "ratio_loo_gain": loo / (e[m] - f[m])}
            res["views_point"] = views
        return res

    cols_c = {"empty": game_c((0,) * 7)[0], "full": cols["base"][0]}
    for g in G7_EN:
        cols_c[f"alone:{g}"] = game_c(bits_of([g]))[0]

    allo, alld = np.ones(len(oof), bool), np.ones(len(dev), bool)
    res = {"held_out_flagged": sorted(held), "n_labelled_flagged_in_oof": len(lab), "method": METHOD}
    print("đầy đủ (kiểm nối dây) ...", flush=True)
    res["full"] = evaluate(allo, alld, True)
    print(f"  xong ({time.time() - t0:.0f} s); (a) VAL4-dup ...", flush=True)
    res["valdup"] = evaluate(allo, keep_dev, True)
    print(f"  xong ({time.time() - t0:.0f} s); (b) OOF-clean ...", flush=True)
    res["oofclean"] = evaluate(keep_oof, alld, False)
    print(f"  xong ({time.time() - t0:.0f} s)", flush=True)

    # ---- kiểm nối dây với số của bài ----
    cb = json.load(open(EXP / "CONDBASE-01/out/report.json", encoding="utf-8"))
    fr = json.load(open(EXP / "FUSERABL-01/out/report.json", encoding="utf-8"))
    ep = json.load(open(EXP / "EERPIN-01/out/eerpin.json", encoding="utf-8"))
    chk = []
    for g in G7_EN:
        x = res["full"]["comps"][f"K1:{g}|base"]
        for m in MO + MD:
            chk.append(("K1 " + g + " " + m, x[m]["delta"], cb["K1"][g]["vs_full"][m]["delta"], x[m]["verdict"],
                        cb["K1"][g]["vs_full"][m]["verdict"]))
    for g in G7_EN:
        x = res["full"]["comps"][f"drop:{g}|base"]
        y = ep["comparisons"][f"drop:{g}"]["official"]
        for m in MO + MD:
            chk.append(("drop " + g + " " + m, x[m]["delta"], y[m]["delta"], x[m]["verdict"], y[m]["verdict"]))
    fz = fr.get("arms") or fr
    for k in FA.ARMS:
        x = res["full"]["comps"][f"fuser:{k}|base"]
        y = fz[k] if k in fz else None
        if y is not None and "OOF4" in y:
            for m in MO + MD:
                chk.append(("fuser " + k + " " + m, x[m]["delta"], y[m]["delta"], x[m]["verdict"], y[m]["verdict"]))
    bad = [c for c in chk if abs(c[1] - c[2]) > 1e-6 or c[3] != c[4]]
    res["wiring"] = {"n": len(chk), "bad": bad}
    print(f"kiểm nối dây: {len(chk)} so sánh, lệch {len(bad)}", flush=True)
    for b in bad[:10]:
        print("   ", b)
    assert len(chk) >= 7 * 3 * 2 and not bad, "kiểm nối dây trượt"

    # ---- đọc ----
    flips = {}
    for part in ("valdup", "oofclean"):
        meas = MD if part == "valdup" else MO
        flips[part] = [(k, m, res["full"]["comps"][k][m]["verdict"], res[part]["comps"][k][m]["verdict"],
                        round(res["full"]["comps"][k][m]["delta"], 3), round(res[part]["comps"][k][m]["delta"], 3))
                       for k in res["full"]["comps"] for m in meas
                       if res["full"]["comps"][k][m]["verdict"] != res[part]["comps"][k][m]["verdict"]]
    res["flips"] = flips
    res["rule"] = "V1" if not flips["valdup"] and not flips["oofclean"] else "V2"
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    L = [f"người giữ ra bị cờ: {res['held_out_flagged']}; người có nhãn bị cờ trong OOF: {len(lab)}",
         f"cặp: OOF {res['full']['n_pairs_oof']} → {res['oofclean']['n_pairs_oof']}; dev {res['full']['n_pairs_dev']} → "
         f"{res['valdup']['n_pairs_dev']}",
         f"H7s: OOF4 {res['full']['base']['OOF4']:.2f} → {res['oofclean']['base']['OOF4']:.2f}; M_MAV "
         f"{res['full']['base']['M_MAV']:.2f} → {res['oofclean']['base']['M_MAV']:.2f}; VAL4 {res['full']['base']['VAL4']:.2f} → "
         f"{res['valdup']['base']['VAL4']:.2f}"]
    for k in res["full"]["comps"]:
        a, v, o = res["full"]["comps"][k], res["valdup"]["comps"][k], res["oofclean"]["comps"][k]
        L.append(f"{k:24s} OOF4 {a['OOF4']['delta']:+.2f} {a['OOF4']['verdict']:7s}→ {o['OOF4']['delta']:+.2f} {o['OOF4']['verdict']:7s}"
                 f"| MAV {a['M_MAV']['delta']:+.2f} {a['M_MAV']['verdict']:7s}→ {o['M_MAV']['delta']:+.2f} {o['M_MAV']['verdict']:7s}"
                 f"| VAL4 {a['VAL4']['delta']:+.2f} {a['VAL4']['verdict']:7s}→ {v['VAL4']['delta']:+.2f} {v['VAL4']['verdict']}")
    for part in ("full", "valdup"):
        r = res[part]["runs"]
        L.append(f"lượt công thức [{part}]: n {r['n']}, ρ {r['rho']:.3f}, CI VAL4 loại 0: {r['excl0']}, độ rộng trung vị {r['med_width']:.2f}")
    for part in ("full", "oofclean"):
        for m in MO:
            v = res[part]["views_point"][m]
            L.append(f"ba cách nhìn [{part}] {m}: rỗng {v['empty']:.2f} đủ {v['full']:.2f} lợi {v['gain']:.2f} | tổng giữ riêng "
                     f"{v['sum_alone']:.2f} ({v['ratio_alone_gain']:.2f}×) | tổng LOO {v['sum_loo']:.2f} ({v['ratio_loo_gain']:.3f}×)")
    L.append(f"đổi nhãn: VAL4-dup {flips['valdup']} | OOF-clean {flips['oofclean']}")
    L.append(f"luật: {res['rule']}; kiểm nối dây {len(chk)} so sánh, lệch 0; {res['seconds']:.0f} s")
    txt = "\n".join(L)
    print(txt, flush=True)
    (HERE / "report.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
