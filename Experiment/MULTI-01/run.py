"""MULTI-01: BH-FDR, max-|T| và cận dưới cho 48 nhánh của bài P2 (luật: README.md, ghi 01/12 trước khi chạy).

    python Experiment/MULTI-01/run.py     # máy, vài giây; cần Experiment/EERPIN-01/out/{eerpin.json, boot_diffs_official.npz}

Ra out/multi.json, out/report.txt.
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
EP = ROOT / "Experiment/EERPIN-01/out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
from compute import CATEGORY, MARGIN  # noqa: E402

Q = 0.05


def bh(p, q=Q):
    p = np.asarray(p)
    n = len(p)
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(adj, 1)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    E = json.load(open(EP / "eerpin.json", encoding="utf-8"))
    Z = np.load(EP / "boot_diffs_official.npz")
    tags = [t for c in CATEGORY.values() for t in c]
    cat = {t: c for c, ts in CATEGORY.items() for t in ts}
    res = {"n_arms": len(tags), "measures": {}}
    for m in ("OOF4", "M_MAV"):
        d = np.array([E["comparisons"][t]["official"][m]["delta"] for t in tags])
        Bm = np.stack([Z[f"{t}|{m}"] for t in tags], 1)            # (B × nhánh)
        nb = Bm.shape[0]
        p = np.minimum(1, 2 * np.minimum((Bm <= 0).sum(0) + 1, (Bm >= 0).sum(0) + 1) / (nb + 1))
        p_bh = bh(p)
        sd = Bm.std(0, ddof=1)
        T = d / sd
        M = np.max(np.abs(Bm - d) / sd, axis=1)
        p_mt = (np.sum(M[:, None] >= np.abs(T)[None, :], 0) + 1) / (nb + 1)
        lo, hi = np.percentile(Bm, 2.5, 0), np.percentile(Bm, 97.5, 0)
        rows = {}
        for i, t in enumerate(tags):
            raw = E["comparisons"][t]["official"][m]["verdict"]
            rows[t] = {"category": cat[t], "delta": float(d[i]), "p": float(p[i]), "p_bh": float(p_bh[i]), "p_maxT": float(p_mt[i]),
                       "raw": raw,
                       "bh": ("harm" if d[i] >= MARGIN else "help" if d[i] <= -MARGIN else "-") if p_bh[i] <= Q else "-",
                       "maxT": ("harm" if d[i] >= MARGIN else "help" if d[i] <= -MARGIN else "-") if p_mt[i] <= Q else "-",
                       "beyond_margin": bool(lo[i] > MARGIN or hi[i] < -MARGIN), "ci95": [float(lo[i]), float(hi[i])]}
        counts = {}
        for c in CATEGORY:
            rr = [r for r in rows.values() if r["category"] == c]
            counts[c] = {"n": len(rr), "harm_raw": sum(r["raw"] == "harm" for r in rr), "help_raw": sum(r["raw"] == "help" for r in rr),
                         "harm_bh": sum(r["bh"] == "harm" for r in rr), "help_bh": sum(r["bh"] == "help" for r in rr),
                         "harm_maxT": sum(r["maxT"] == "harm" for r in rr), "help_maxT": sum(r["maxT"] == "help" for r in rr),
                         "beyond_margin": [t for t, r in rows.items() if r["category"] == c and r["beyond_margin"]]}
        top_bh = max(CATEGORY, key=lambda c: counts[c]["harm_bh"])
        tie = [c for c in CATEGORY if counts[c]["harm_bh"] == counts[top_bh]["harm_bh"]]
        data_keeps = tie == ["data"]
        res["measures"][m] = {"arms": rows, "counts": counts, "data_largest_after_bh": data_keeps}
        say(f"{m}:")
        for c, x in counts.items():
            say(f"  {c:9s} n {x['n']:2d}  tệ hơn thô {x['harm_raw']}  BH {x['harm_bh']}  max-T {x['harm_maxT']}  "
                f"(tốt hơn thô {x['help_raw']} / BH {x['help_bh']} / max-T {x['help_maxT']})  cận vượt biên: {x['beyond_margin']}")
        say(f"  câu 'dữ liệu có hiệu lớn nhất' sau BH: {'giữ' if data_keeps else 'hạ thành largest point estimates'}")
    json.dump(res, open(OUT / "multi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
