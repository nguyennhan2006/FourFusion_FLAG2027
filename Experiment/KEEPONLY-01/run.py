"""KEEPONLY-01: chỉ giữ riêng một tổ hợp nhóm luồng của H7s (luật: README.md, ghi 02/12 trước khi chấm).

    python Experiment/KEEPONLY-01/run.py      # máy, vài phút → out/report.json

Điểm của 128 tập con lấy từ SUBSET-01 (không học lại gì). Cột "S" + 7 bit theo thứ tự G7 của SUBSET-01.
"""
import importlib.util, itertools, json, sys, time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
SUB = ROOT / "Experiment/SUBSET-01"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

spec = importlib.util.spec_from_file_location("subset01", SUB / "run.py")
S01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S01)
G7_EN, METHOD, col = S01.G7_EN, S01.METHOD, S01.col

FAM_P = ["LPCA", "LPCA norms"]
FAM_I = ["ISPA", "XALL", "T3", "CCA"]
PAIR = ["LPCA", "ISPA"]


def bits_of(groups):
    return tuple(1 if g in groups else 0 for g in G7_EN)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ns = S01.load_ns()
    oof, dev, boot_oof, boot_dev = ns["oof"], ns["dev"], ns["boot_oof"], ns["boot_dev"]
    O = pd.read_parquet(SUB / "out/subsets_oof.parquet")
    D = pd.read_parquet(SUB / "out/subsets_dev.parquet")
    assert (O["key"].to_numpy() == oof["key"].to_numpy()).all() and (D["key"].to_numpy() == dev["key"].to_numpy()).all()
    print(f"nạp xong ({time.time() - t0:.0f} s)", flush=True)
    memo = {}

    def st(c):
        if c not in memo:
            memo[c] = dict(po=estim.boot_eers(boot_oof, O[c].to_numpy(float), METHOD, unit=True).iloc[0],
                           bo=estim.boot_eers(boot_oof, O[c].to_numpy(float), METHOD),
                           pd=estim.boot_eers(boot_dev, D[c].to_numpy(float), METHOD, unit=True).iloc[0],
                           bd=estim.boot_eers(boot_dev, D[c].to_numpy(float), METHOD))
        return memo[c]

    def contrast(a, r):
        A, R = st(a), st(r)
        out = {}
        for part, meas in (("o", ("OOF4", "M_MAV")), ("d", ("VAL4",))):
            for m in meas:
                out[m] = estim.summarize(A[f"p{part}"][m] - R[f"p{part}"][m],
                                         (A[f"b{part}"][m] - R[f"b{part}"][m]).to_numpy())
        return out

    def level(c):
        S = st(c)
        x = {}
        for part, meas in (("o", ("OOF4", "M_MAV")), ("d", ("VAL4",))):
            for m in meas:
                x[m] = {"eer": float(S[f"p{part}"][m]),
                        "ci95": np.nanpercentile(S[f"b{part}"][m].to_numpy(), [2.5, 97.5]).round(3).tolist()}
        return x

    full = col((1,) * 7)
    res = {"method": METHOD, "full": level(full)}

    def keep(groups):
        c = col(bits_of(groups))
        return {"groups": list(groups), "bits": c, "level": level(c), "vs_full": contrast(c, full)}

    # K1: từng nhóm một mình
    res["K1"] = {g: keep([g]) for g in G7_EN}
    # K2: hai họ một mình (không tuổi); bản + tuổi chỉ mô tả
    res["K2"] = {"P": keep(FAM_P), "I": keep(FAM_I),
                 "P_age": keep(FAM_P + ["age"]), "I_age": keep(FAM_I + ["age"])}
    # K3: cặp cosine chính
    res["K3"] = keep(PAIR)
    # K4: thêm cosine của họ kia
    cp = col(bits_of(PAIR))
    res["K4"] = {"pair_minus_LPCA": contrast(cp, col(bits_of(["LPCA"]))),
                 "pair_minus_ISPA": contrast(cp, col(bits_of(["ISPA"])))}

    # kiểm nối dây: K1 trùng SUBSET-01
    rep = json.load(open(SUB / "out/report.json", encoding="utf-8"))
    rows = {r["bits"]: r for r in rep["subsets"]}
    worst = 0.0
    for g in G7_EN:
        r = rows[res["K1"][g]["bits"]]
        for m in ("OOF4", "M_MAV", "VAL4"):
            worst = max(worst, abs(r[f"d_{m}"]["delta"] - res["K1"][g]["vs_full"][m]["delta"]),
                        max(abs(a - b) for a, b in zip(r[f"d_{m}"]["ci95"], res["K1"][g]["vs_full"][m]["ci95"])))
    res["check_vs_subset01"] = worst
    print(f"kiểm với SUBSET-01: sai khác lớn nhất {worst:.2e}", flush=True)
    assert worst <= 1e-9, worst

    # luật đọc §4
    def verdicts(x):
        return [x["vs_full"][m]["verdict"] for m in ("OOF4", "M_MAV")]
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
    v4 = [res["K4"][k][m]["verdict"] for k in res["K4"] for m in ("OOF4", "M_MAV")]
    res["read_K4"] = "each family's cosine adds to the other's" if all(v == "help" for v in v4) else f"not all gain {v4}"

    # mô tả: biên tốt nhất theo cỡ, đường tham lam, ba cách nhìn
    subs = [r for r in rep["subsets"] if r["k"] > 0]
    front = []
    for k in range(1, 7):
        best = min((r for r in subs if r["k"] == k), key=lambda r: r["OOF4"])
        front.append({"k": k, "groups": best["groups"], "OOF4": best["OOF4"], "M_MAV": best["M_MAV"],
                      "VAL4": best["VAL4"], "d_OOF4": best["d_OOF4"], "d_M_MAV": best["d_M_MAV"],
                      "d_VAL4": best["d_VAL4"], "n_subsets": comb(7, k)})
    res["frontier"] = front
    byset = {frozenset(r["groups"]): r for r in rep["subsets"]}
    path, cur = [], frozenset()
    while len(cur) < 7:
        g = min((g for g in G7_EN if g not in cur), key=lambda g: byset[cur | {g}]["OOF4"])
        cur = cur | {g}
        r = byset[cur]
        path.append({"add": g, "k": len(cur), "OOF4": r["OOF4"], "M_MAV": r["M_MAV"], "VAL4": r["VAL4"]})
    res["greedy"] = path
    views = {}
    for i, g in enumerate(G7_EN):
        alone = res["K1"][g]["level"]["OOF4"]
        loo = rows[col(tuple(0 if j == i else 1 for j in range(7)))]["d_OOF4"]
        views[g] = {"alone_value": 50 - alone["eer"], "alone_ci95": [50 - alone["ci95"][1], 50 - alone["ci95"][0]],
                    "shapley": rep["shapley"][g]["OOF4"]["value"], "shapley_ci95": rep["shapley"][g]["OOF4"]["ci95"],
                    "loo": loo["delta"], "loo_ci95": loo["ci95"],
                    "alone_value_MAV": 50 - res["K1"][g]["level"]["M_MAV"]["eer"],
                    "shapley_MAV": rep["shapley"][g]["M_MAV"]["value"]}
    res["views"] = views
    res["lattice"] = [{"k": r["k"], "groups": r["groups"], "OOF4": r["OOF4"], "M_MAV": r["M_MAV"], "VAL4": r["VAL4"]}
                      for r in subs]
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
    for g in G7_EN:
        k = res["K1"][g]
        print(f"K1 {g:11s} OOF4 {k['level']['OOF4']['eer']:.2f} Δ {f(k['vs_full']['OOF4'])} | "
              f"MAV Δ {f(k['vs_full']['M_MAV'])} | VAL4 Δ {f(k['vs_full']['VAL4'])}", flush=True)
    for n in ("P", "I", "P_age", "I_age"):
        k = res["K2"][n]
        print(f"K2 {n:5s} OOF4 Δ {f(k['vs_full']['OOF4'])} | MAV Δ {f(k['vs_full']['M_MAV'])} | VAL4 Δ {f(k['vs_full']['VAL4'])}")
    k = res["K3"]
    print(f"K3 pair OOF4 Δ {f(k['vs_full']['OOF4'])} | MAV Δ {f(k['vs_full']['M_MAV'])} | VAL4 Δ {f(k['vs_full']['VAL4'])}")
    for n, x in res["K4"].items():
        print(f"K4 {n}: OOF4 {f(x['OOF4'])} | MAV {f(x['M_MAV'])} | VAL4 {f(x['VAL4'])}")
    print("đọc:", res["read_K1_all_loss"], "|", res["read_K2"], "|", res["read_K3"], "|", res["read_K4"])
    for r in front:
        print(f"biên k={r['k']}: {r['groups']} OOF4 {r['OOF4']:.2f} (Δ {r['d_OOF4']['delta']:+.2f}) "
              f"MAV Δ {r['d_M_MAV']['delta']:+.2f} VAL4 Δ {r['d_VAL4']['delta']:+.2f}")
    print("tham lam:", " → ".join(f"{p['add']} {p['OOF4']:.2f}" for p in path))
    for g, v in views.items():
        print(f"ba cách nhìn {g:11s}: một mình {v['alone_value']:.2f}  Shapley {v['shapley']:.2f}  bỏ {v['loo']:+.2f}")
    print(f"xong ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
