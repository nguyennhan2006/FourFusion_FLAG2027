"""SUBSET-01: H7s cho cả 128 tập con của bảy nhóm luồng (luật: README.md, ghi 01/12 trước khi chạy).

    python Experiment/SUBSET-01/run.py build     # máy, vài phút: out/subsets_{oof,dev}.parquet (+ kiểm với system())
    python Experiment/SUBSET-01/run.py report    # máy, < 1 phút: J1, J2, Shapley, bộ nhỏ nhất → out/report.json, report.txt

Cột "S" + 7 bit theo thứ tự G7 (1 = nhóm có mặt). S1111111 = H7s.
"""
import importlib.util, itertools, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

G7 = ["LPCA", "ISPA", "LPCA-độ dài", "XALL sâu", "T3 sâu", "CCA", "Tuổi"]
G7_EN = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]
J1_DROP = ["XALL sâu", "CCA", "Tuổi", "LPCA-độ dài"]
J2_KEEP = ["LPCA", "ISPA", "LPCA-độ dài"]
METHOD = "official"   # EERPIN-01: script chính thức có bản trọng số → ước lượng chính


def load_ns():
    spec = importlib.util.spec_from_file_location("ispa_score", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    S.ensure_root()
    return S.load_nb32()


def col(bits):
    return "S" + "".join(str(b) for b in bits)


def streams_of(bits, GROUPS, H7S):
    keep = {s for g, b in zip(G7, bits) if b for s in GROUPS[g]}
    return [s for s in H7S if s in keep]


def build():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ns = load_ns()
    oof, dev, GROUPS, ALL = ns["oof"], ns["dev"], ns["GROUPS"], ns["ALL_STREAMS"]
    Z_F1, RFX_NG, cross_fit, full_fit = ns["Z_F1"], ns["RFX_NG"], ns["cross_fit"], ns["full_fit"]
    rfx_fit, f1_fit, system = ns["rfx_fit"], ns["f1_fit"], ns["system"]
    H7S = [s for s in ALL if s not in GROUPS["ImageBind"]]
    print(f"nạp notebook 32 ({time.time() - t0:.0f} s); H7s = {H7S}", flush=True)
    f1_cache, rfx_cache = {}, {}

    def side(cache, key, make):
        if key not in cache:
            cache[key] = (cross_fit(oof, make), full_fit(oof, dev, make))
        return cache[key]

    O = {"key": oof["key"].to_numpy()}
    D = {"key": dev["key"].to_numpy()}
    for bits in itertools.product([0, 1], repeat=7):
        st = streams_of(bits, GROUPS, H7S)
        fk = tuple(s for s in Z_F1 if s in st)
        rk = tuple(s for s in RFX_NG if s in st)
        F1 = side(f1_cache, fk, lambda t, st=st: f1_fit(t, st))
        H6 = side(rfx_cache, rk, lambda t, st=st: rfx_fit(t, st))
        has_rfx, has_f1 = bool(rk), bool(fk)
        w = 0.5
        wr = (w if has_f1 else 1.0) if has_rfx else 0.0
        wf = (1 - w if has_rfx else 1.0) if has_f1 else 0.0
        O[col(bits)] = 2 * (wf * F1[0] + wr * H6[0])
        D[col(bits)] = 2 * (wf * F1[1] + wr * H6[1])
    print(f"128 tập con: {len(f1_cache)} bộ trộn ISPA + {len(rfx_cache)} bộ trộn LPCA ({time.time() - t0:.0f} s)", flush=True)
    O, D = pd.DataFrame(O), pd.DataFrame(D)
    # kiểm với system(): tập đủ và bảy phép bỏ một nhóm
    worst = 0.0
    checks = [(1,) * 7] + [tuple(0 if j == i else 1 for j in range(7)) for i in range(7)]
    for bits in checks:
        r = system(oof, dev, streams_of(bits, GROUPS, H7S))["H7"]
        worst = max(worst, float(np.abs(r[0] - O[col(bits)]).max()), float(np.abs(r[1] - D[col(bits)]).max()))
    print(f"kiểm với system(): sai khác lớn nhất {worst:.2e} ({time.time() - t0:.0f} s)", flush=True)
    assert worst <= 1e-9, worst
    O.to_parquet(OUT / "subsets_oof.parquet", index=False)
    D.to_parquet(OUT / "subsets_dev.parquet", index=False)
    json.dump({"check_max_abs": worst, "n_f1_fits": len(f1_cache), "n_rfx_fits": len(rfx_cache),
               "seconds": time.time() - t0}, open(OUT / "build.json", "w"), indent=1)


def report():
    t0 = time.time()
    ns = load_ns()
    oof, dev, boot_oof, boot_dev = ns["oof"], ns["dev"], ns["boot_oof"], ns["boot_dev"]
    O = pd.read_parquet(OUT / "subsets_oof.parquet")
    D = pd.read_parquet(OUT / "subsets_dev.parquet")
    assert (O["key"].to_numpy() == oof["key"].to_numpy()).all() and (D["key"].to_numpy() == dev["key"].to_numpy()).all()
    memo = {}

    def st(c, boot_kind="full"):
        k = (c, boot_kind)
        if k not in memo:
            memo[k] = dict(po=estim.boot_eers(boot_oof, O[c].to_numpy(float), METHOD, unit=True).iloc[0],
                           bo=estim.boot_eers(boot_oof, O[c].to_numpy(float), METHOD),
                           pd=estim.boot_eers(boot_dev, D[c].to_numpy(float), METHOD, unit=True).iloc[0],
                           bd=estim.boot_eers(boot_dev, D[c].to_numpy(float), METHOD))
        return memo[k]

    def contrast(a, r):
        A, R = st(a), st(r)
        out = {}
        for part, meas in (("o", ("OOF4", "M_MAV")), ("d", ("VAL4",))):
            for m in meas:
                out[m] = estim.summarize(A[f"p{part}"][m] - R[f"p{part}"][m],
                                         (A[f"b{part}"][m] - R[f"b{part}"][m]).to_numpy())
        return out

    full = col((1,) * 7)
    j1 = col([0 if g in J1_DROP else 1 for g in G7])
    j2 = col([1 if g in J2_KEEP else 0 for g in G7])
    res = {"method": METHOD, "J1": {"bits": j1, **contrast(j1, full)}, "J2": {"bits": j2, **contrast(j2, full)}}

    def read(x):
        v = [x[m]["verdict"] for m in ("OOF4", "M_MAV")]
        if all(t == "equiv" for t in v):
            return "jointly removable"
        if "harm" in v:
            return "individually but not jointly removable"
        return "inconclusive"
    for j in ("J1", "J2"):
        res[j]["reading"] = read(res[j])
    print(f"J1 {res['J1']['reading']}: OOF4 {res['J1']['OOF4']}, M_MAV {res['J1']['M_MAV']}", flush=True)
    print(f"J2 {res['J2']['reading']}: OOF4 {res['J2']['OOF4']}, M_MAV {res['J2']['M_MAV']}", flush=True)

    # mọi tập con: điểm OOF4 / M_MAV / VAL4 và hiệu so với H7s
    rows = []
    for bits in itertools.product([0, 1], repeat=7):
        c = col(bits)
        S = st(c)
        x = {"bits": c, "k": sum(bits), "groups": [g for g, b in zip(G7_EN, bits) if b],
             "OOF4": float(S["po"]["OOF4"]), "M_MAV": float(S["po"]["M_MAV"]), "VAL4": float(S["pd"]["VAL4"])}
        if c != full and sum(bits) > 0:
            cc = contrast(c, full)
            x.update({f"d_{m}": cc[m] for m in cc})
        rows.append(x)
    res["subsets"] = rows
    eq = [r for r in rows if r["bits"] != full and r["k"] > 0 and r["d_OOF4"]["verdict"] == "equiv"]
    kmin = min((r["k"] for r in eq), default=None)
    res["minimal_equiv_OOF4"] = [{"groups": r["groups"], "d_OOF4": r["d_OOF4"], "d_VAL4": r["d_VAL4"]}
                                 for r in eq if r["k"] == kmin]
    print(f"bộ nhỏ nhất tương đương trên OOF4 (k = {kmin}): "
          + "; ".join(f"{r['groups']} VAL4 {r['d_VAL4']['delta']:+.2f} {r['d_VAL4']['ci90']}" for r in res['minimal_equiv_OOF4']),
          flush=True)

    # Shapley (giá trị = 50 − EER; tập rỗng 0) trên OOF4 và M_MAV, CI từ 200 lần rút đầu
    nb = 200
    val = {}
    for bits in itertools.product([0, 1], repeat=7):
        c = col(bits)
        if sum(bits) == 0:
            val[bits] = {m: (0.0, np.zeros(nb)) for m in ("OOF4", "M_MAV")}
            continue
        S = st(c)
        val[bits] = {m: (50 - float(S["po"][m]), 50 - S["bo"][m].to_numpy()[:nb]) for m in ("OOF4", "M_MAV")}
    n = 7
    shap = {}
    for i, g in enumerate(G7_EN):
        acc = {m: [0.0, np.zeros(nb)] for m in ("OOF4", "M_MAV")}
        for bits in itertools.product([0, 1], repeat=7):
            if bits[i]:
                continue
            k = sum(bits)
            wgt = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            with_i = tuple(1 if j == i else b for j, b in enumerate(bits))
            for m in acc:
                acc[m][0] += wgt * (val[with_i][m][0] - val[bits][m][0])
                acc[m][1] = acc[m][1] + wgt * (val[with_i][m][1] - val[bits][m][1])
        shap[g] = {m: {"value": acc[m][0], "ci95": np.nanpercentile(acc[m][1], [2.5, 97.5]).round(2).tolist()} for m in acc}
    res["shapley"] = shap
    res["shapley_sum"] = {m: sum(shap[g][m]["value"] for g in G7_EN) for m in ("OOF4", "M_MAV")}
    res["full"] = {m: float(st(full)["po"][m]) for m in ("OOF4", "M_MAV")} | {"VAL4": float(st(full)["pd"]["VAL4"])}
    for g in G7_EN:
        print(f"  Shapley {g:11s} OOF4 {shap[g]['OOF4']['value']:5.2f} {shap[g]['OOF4']['ci95']}  "
              f"M_MAV {shap[g]['M_MAV']['value']:5.2f} {shap[g]['M_MAV']['ci95']}", flush=True)
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(f"xong ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    {"build": build, "report": report}[sys.argv[1]]()
