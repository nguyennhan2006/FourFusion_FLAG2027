"""FUSERCTL-01: gom output Kaggle của ba họ bộ trộn đối chứng và áp luật R1–R4 (README §4).

    python Experiment/FUSERCTL-01/run.py report      # đọc out/fuserctl_{J,G,A}.json → out/report.txt, out/summary.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
NAMES = {"J": "joint logistic", "G": "gradient boosting", "A": "untrained average"}


def r1(v):
    lo_a, hi_l = v["ratio_alone_ci95"][0], v["ratio_loo_ci95"][1]
    return lo_a > 1 and hi_l < 1


def r2(pair):
    vs = [pair[m]["verdict"] for m in ("OOF4", "M_MAV")]
    if vs == ["equiv", "equiv"]:
        return "the two cosines carry the system"
    if "harm" in vs:
        return "the remaining groups are jointly needed"
    return f"inconclusive {vs}"


def r3(v):
    tau, same = v["tau_vs_h7s"], set(v["top2"]) == set(v["top2_h7s"])
    if tau >= 0.6 and same:
        return "the ranking holds"
    if tau < 0.3:
        return "the ranking depends on the fuser"
    return "partly holds"


def r4(med):
    if med is None:
        return None
    if med <= 0.3:
        return "strong attenuation recurs"
    if med <= 0.5:
        return "attenuation recurs, weaker"
    return "the attenuation is specific to the H7s fuser"


def report():
    L, S = [], {}
    for F in ("J", "G", "A"):
        p = OUT / f"fuserctl_{F}.json"
        parts = [OUT / f"fuserctl_{F}_{q}.json" for q in ("core", "arms")]     # hai notebook song song gộp lại
        if not p.exists() and not all(q.exists() for q in parts):
            L.append(f"[{F}] chưa có output")
            continue
        x = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if not p.exists():
            for q in parts:
                x.update(json.loads(q.read_text(encoding="utf-8")))
        assert not x["smoke"] and x["nb"] == 10000, (F, x["smoke"], x["nb"])
        s = {"name": NAMES[F], "K1": x["K1"], "K2": x.get("K2"), "K4": x.get("K4")}
        sv = x["system_vs_h7s"]
        s["system"] = {m: (sv[m]["delta"], sv[m]["ci95"], sv[m]["verdict"]) for m in sv}
        v = x["views"]
        s["R1"] = {m: r1(v[m]) for m in ("OOF4", "M_MAV")}
        s["R1_read"] = ("recurs on both measures" if all(s["R1"].values()) else
                        f"recurs on {[m for m, b in s['R1'].items() if b]}" if any(s["R1"].values()) else "does not recur")
        s["ratios"] = {m: {"alone": (v[m]["ratio_alone"], v[m]["ratio_alone_ci95"]),
                           "loo": (v[m]["ratio_loo"], v[m]["ratio_loo_ci95"]), "vN": (v[m]["vN"], v[m]["vN_ci95"])}
                       for m in ("OOF4", "M_MAV")}
        s["R2"] = r2(x["pair"])
        s["pair"] = {m: (x["pair"][m]["delta"], x["pair"][m]["ci95"], x["pair"][m]["verdict"]) for m in x["pair"]}
        s["J1"] = {m: (x["J1"][m]["delta"], x["J1"][m]["verdict"]) for m in x["J1"]}
        s["J2"] = {m: (x["J2"][m]["delta"], x["J2"][m]["verdict"]) for m in x["J2"]}
        s["R3"] = {m: (r3(v[m]), v[m]["tau_vs_h7s"], v[m]["top2"], v[m]["top2_h7s"]) for m in ("OOF4", "M_MAV")}
        s["shapley"] = {m: v[m]["shapley"] for m in ("OOF4", "M_MAV")}
        a = x.get("atten") or {}
        s["R4"] = (r4(a.get("median_ratio")), a)
        S[F] = s
        L.append(f"[{F} = {NAMES[F]}] K1 {x['K1']:.1e} K2 {x.get('K2')} K4 {x.get('K4')}; {x['seconds']:.0f} s")
        L.append("  mức hệ − H7s: " + "; ".join(f"{m} {d:+.2f} {c} {vv}" for m, (d, c, vv) in s["system"].items()))
        for m in ("OOF4", "M_MAV"):
            r = s["ratios"][m]
            L.append(f"  {m}: v(N) {r['vN'][0]:.2f} {r['vN'][1]} | giữ riêng / v(N) {r['alone'][0]:.2f} {r['alone'][1]} | "
                     f"bỏ một / v(N) {r['loo'][0]:.3f} {r['loo'][1]} | R1 {s['R1'][m]}")
            L.append(f"     Shapley " + ", ".join(f"{g} {val:.2f}" for g, val in s["shapley"][m].items())
                     + f" | R3 {s['R3'][m][0]} (τ {s['R3'][m][1]:.2f}, đầu {s['R3'][m][2]}, H7s {s['R3'][m][3]})")
        L.append(f"  R1: {s['R1_read']}")
        L.append("  cặp cosine − F đủ: " + "; ".join(f"{m} {d:+.2f} {c} {vv}" for m, (d, c, vv) in s["pair"].items())
                 + f" → R2 {s['R2']}")
        L.append(f"  J1 {s['J1']} | J2 {s['J2']}")
        L.append(f"  R4: {s['R4'][0]} (trung vị {a.get('median_ratio')}, H7s {a.get('median_ratio_h7s')}, n {a.get('n_ratio')}, "
                 f"ρ {a.get('rho')}, đổi dấu {a.get('n_flip')}, theo họ {a.get('median_ratio_family')})")
    txt = "\n".join(L)
    print(txt)
    (HERE / "report.txt").write_text(txt + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"report": report}[sys.argv[1]]()
