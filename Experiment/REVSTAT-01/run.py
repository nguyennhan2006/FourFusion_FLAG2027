"""REVSTAT-01: thống kê bổ sung cho P2 theo lượt đọc phản biện 11/12 (luật: README.md, ghi trước khi chạy).

Chạy trên Kaggle CPU với hai gói: <owner>/flag2027-p2review-p (BOOT10K-01) và gói REVSTAT (nested_subsets_oof.parquet,
fuser_scores_{oof,dev}.parquet, boot10k.json). Ở máy: DATA_ROOT=<thư mục chứa cả hai>.
    python revstat_run.py          # SMOKE=1: ít lần rút, ít phép so
Ra revstat.json, report.txt.
  Q-A  10 000 lần rút (seed 1) cho mọi khoảng: phép so có nhãn, giữ riêng, Shapley, tổng / tỉ số, hàng độ nhạy Bảng 4.
  Q-B  độ lệch bootstrap và khoảng BCa (jackknife bỏ từng người mặt).
  Q-C  chỉ số tương tác Shapley 21 cặp, nhãn δ = 0.3, BH.
  Q-D  mọi đại lượng mức thành phần trên bộ trộn lồng (128 tập con của NESTSUB-01).
  Q-E  FNMR @ FMR 1 % / 5 %, minDCF (P_target 0.05) cho H7s và năm biến thể.
"""
print("[boot] REVSTAT-01", flush=True)
print("[cell] 0. nạp thư viện", flush=True)
import glob, itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def find(name):
    for r in os.environ.get("DATA_ROOT", "").split(os.pathsep) + ["/kaggle/input"]:
        if r:
            hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(name)


PACK = find("spec.json").parent
REV = find("nested_subsets_oof.parquet").parent
sys.path.insert(0, str(PACK))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402

SMOKE = os.environ.get("SMOKE", "0") == "1"
N, SEED = (300 if SMOKE else 10000), 1
BLOCK = 1000
METHOD = "official"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_revstat")
OUT.mkdir(exist_ok=True)
NPROC = 1 if os.name == "nt" else max(1, min(4, os.cpu_count() or 1))
T0 = time.time()
MO = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"],
      "OOF4_NG": ["ng/v4_en", "ng/en_ext"], "OOF4_G": ["g/v4_en", "g/en_ext"]}
MD = {"VAL4": ["ng/En", "g/En", "ng/Ur", "g/Ur"], "VAL4_NG": ["ng/En", "ng/Ur"], "VAL4_G": ["g/En", "g/Ur"]}
ALPHA = {"lo95": 0.025, "hi95": 0.975, "lo90": 0.05, "hi90": 0.95}

print("[cell] 1. nạp gói", flush=True)
spec = json.load(open(PACK / "spec.json", encoding="utf-8"))
MARGIN = spec["margin"]
G7 = spec["G7_EN"]
oof = pd.read_parquet(PACK / "oof.parquet")
dev = pd.read_parquet(PACK / "dev.parquet")
SO = pd.read_parquet(PACK / "scores_oof.parquet")
SD = pd.read_parquet(PACK / "scores_dev.parquet")
NS = pd.read_parquet(REV / "nested_subsets_oof.parquet")
FO = pd.read_parquet(REV / "fuser_scores_oof.parquet")
FD = pd.read_parquet(REV / "fuser_scores_dev.parquet")
B10 = json.load(open(REV / "boot10k.json", encoding="utf-8"))
for t, ref in ((SO, oof), (NS, oof), (FO, oof), (SD, dev), (FD, dev)):
    assert (t["key"].to_numpy() == ref["key"].to_numpy()).all()
NS = NS.rename(columns={c: "N:" + c[1:] for c in NS.columns if c.startswith("S") and len(c) == 8})
COLS = {"o": {**{c: SO[c] for c in SO.columns}, **{c: NS[c] for c in NS.columns}, **{c: FO[c] for c in FO.columns}},
        "d": {**{c: SD[c] for c in SD.columns}, **{c: FD[c] for c in FD.columns}}}
BOOT = {"o": FC.Boot(oof, "oof", N, SEED), "d": FC.Boot(dev, "dev", N, SEED)}
LAB = {"o": oof["label"].to_numpy(float), "d": dev["label"].to_numpy(float)}
GRP = {k: dict(b.groups) for k, b in BOOT.items()}
print(f"OOF {len(oof)} cặp ({BOOT['o'].counts.shape[1]} người mặt), dev {len(dev)} ({BOOT['d'].counts.shape[1]}); "
      f"N {N}; {NPROC} tiến trình ({time.time() - T0:.0f} s)", flush=True)

# ---- kiểm nối dây cột ----
chk = {"nest_vs_pack": max(float(np.abs(NS[f"N:{c[5:]}"].to_numpy() - SO[c].to_numpy()).max())
                           for c in SO.columns if c.startswith("nest:")),
       "fuser_vs_pack": max(float(np.abs(FO[c].to_numpy() - SO[c].to_numpy()).max()) for c in SO.columns if c.startswith("fuser:F")),
       "fuser_base": float(np.abs(FO["fuser:base"].to_numpy() - SO["base"].to_numpy()).max()),
       "fuser_dev_vs_pack": max(float(np.abs(FD[c].to_numpy() - SD[c].to_numpy()).max()) for c in SD.columns if c.startswith("fuser:F"))}
print("kiểm cột:", chk, flush=True)
assert max(chk.values()) <= 1e-9, chk


# ---- thước đo vận hành có trọng số ----
def op_w(s, y, W):
    """FNMR @ FMR 1 % / 5 % (bậc thang: ngưỡng chấp nhận nhiều nhất mà FMR ≤ x) và minDCF chuẩn hoá (P_target 0.05)."""
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    W = np.atleast_2d(W)[:, o]
    tp = np.cumsum(W * y, axis=1)[:, ends]
    fp = np.cumsum(W * (1 - y), axis=1)[:, ends]
    P, Nn = tp[:, -1:], fp[:, -1:]
    tpr = np.hstack([np.zeros((len(W), 1)), tp / P])
    fmr = np.hstack([np.zeros((len(W), 1)), fp / Nn])
    fnmr = 1 - tpr
    out = {}
    for x, k in ((0.01, "fnmr1"), (0.05, "fnmr5")):
        ok = fmr <= x + 1e-12
        out[k] = 100 * np.where(ok, fnmr, np.inf).min(axis=1)
    pt = 0.05
    out["mindcf"] = ((pt * fnmr + (1 - pt) * fmr) / min(pt, 1 - pt)).min(axis=1)
    return out


# ---- EER theo ô: ước lượng, lần rút, jackknife ----
def cell_task(task):
    part, col, kind = task              # kind: "eer" hoặc "op"
    s = COLS[part][col].to_numpy(float)
    y, b = LAB[part], BOOT[part]
    npers = b.counts.shape[1]
    out = {}
    for g, m in GRP[part].items():
        idx = np.flatnonzero(m)
        pid = b.pidx[idx]
        if kind == "eer":
            pt = float(estim.eer_w(s[idx], y[idx], None, METHOD))
            dr = np.concatenate([np.atleast_1d(estim.eer_w(s[idx], y[idx], b.counts[i:i + BLOCK][:, pid], METHOD))
                                 for i in range(0, N, BLOCK)]).astype(np.float32)
            present = np.unique(pid)
            J = (pid[None, :] != present[:, None]).astype(np.float32)
            jk = np.full(npers, pt)
            jk[present] = estim.eer_w(s[idx], y[idx], J, METHOD)
            out[g] = (pt, dr, jk)
        else:
            pt = {k: float(v[0]) for k, v in op_w(s[idx], y[idx], np.ones((1, len(idx)))).items()}
            parts = [op_w(s[idx], y[idx], b.counts[i:i + BLOCK][:, pid]) for i in range(0, N, BLOCK)]
            out[g] = (pt, {k: np.concatenate([p_[k] for p_ in parts]).astype(np.float32) for k in pt})
    return task, out


CACHE = {}


def run_tasks(tasks, label):
    tasks = [t for t in dict.fromkeys(tasks) if t not in CACHE]
    if not tasks:
        return
    t0 = time.time()
    print(f"  {label}: {len(tasks)} cột", flush=True)
    pool = mp.get_context("fork").Pool(NPROC) if NPROC > 1 else None     # Windows: NPROC=1, chạy tuần tự
    it = pool.imap_unordered(cell_task, tasks) if pool else map(cell_task, tasks)
    for i, (task, out) in enumerate(it):
        CACHE[task] = out
        if (i + 1) % 20 == 0 or i + 1 == len(tasks):
            print(f"    {i + 1}/{len(tasks)} cột [{time.time() - t0:.0f} s, tổng {time.time() - T0:.0f} s]", flush=True)
    if pool:
        pool.close(); pool.join()


def meas(part, col, m):
    cells = (MO if part == "o" else MD)[m]
    x = CACHE[(part, col, "eer")]
    return (float(np.mean([x[c][0] for c in cells])), np.mean([x[c][1] for c in cells], axis=0),
            np.mean([x[c][2] for c in cells], axis=0))


def bca(dp, db, jk):
    db = np.asarray(db, float)
    prop = (np.mean(db < dp) + 0.5 * np.mean(db == dp))
    prop = min(max(prop, 1 / (2 * len(db))), 1 - 1 / (2 * len(db)))
    z0 = norm.ppf(prop)
    d = jk.mean() - jk
    den = 6 * (np.sum(d ** 2)) ** 1.5
    a = float(np.sum(d ** 3) / den) if den > 0 else 0.0
    q = {}
    for k, al in ALPHA.items():
        za = norm.ppf(al)
        q[k] = float(np.nanpercentile(db, 100 * norm.cdf(z0 + (z0 + za) / (1 - a * (z0 + za)))))
    ci95, ci90 = [round(q["lo95"], 3), round(q["hi95"], 3)], [round(q["lo90"], 3), round(q["hi90"], 3)]
    return {"z0": float(z0), "a": a, "ci95": ci95, "ci90": ci90, "verdict": estim.verdict(dp, ci95, ci90, MARGIN)}


def contrast(part, a, r, m):
    pa, da, ja = meas(part, a, m)
    pr, dr_, jr = meas(part, r, m)
    dp, db, jk = pa - pr, da - dr_, ja - jr
    s = estim.summarize(dp, db, MARGIN)
    lo, hi = s["ci95"]
    s.update({"bias_median": float(np.nanmedian(db) - dp), "bias_mean": float(np.nanmean(db) - dp),
              "pos95": float((dp - lo) / (hi - lo)) if hi > lo else None, "bca": bca(dp, db, jk),
              "p2": float(min(1.0, 2 * min(np.mean(db <= 0), np.mean(db >= 0))))})
    s["bca_flip"] = s["bca"]["verdict"] != s["verdict"]
    return s


def bh(p, q=0.05):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(adj, 1.0)


res = {"N": N, "SEED": SEED, "smoke": SMOKE, "checks": chk}

# ---- A + B: mọi phép so có nhãn của gói ----
print("[cell] 2. phép so có nhãn của gói (Q-A, Q-B)", flush=True)
face = spec["face"]
if SMOKE:
    face = [x for x in face if x["name"].startswith(("T2 drop", "T3 K1 LPCA", "T4 F1", "nest drop LPCA"))] + \
        [x for x in face if x["name"].startswith("arm ")][:2]
run_tasks([(("d" if m == "VAL4" else "o"), c, "eer") for x in face for m in x["meas"] for c in (x["a"], x["r"])], "gói")
res["face"], wire = {}, []
for x in face:
    r = {}
    for m in x["meas"]:
        r[m] = contrast("d" if m == "VAL4" else "o", x["a"], x["r"], m)
        if not SMOKE:
            b = B10["face"][x["name"]][m]["big"]
            if not (abs(b["delta"] - r[m]["delta"]) <= 1e-6 and all(abs(u - v) <= 1e-6 for u, v in zip(b["ci95"], r[m]["ci95"]))):
                wire.append((x["name"], m, b["ci95"], r[m]["ci95"]))
    res["face"][x["name"]] = r
res["wiring_boot10k"] = wire
print(f"  xong {len(face)} phép so; lệch so với BOOT10K-01: {len(wire)} ({time.time() - T0:.0f} s)", flush=True)

# ---- A: hàng độ nhạy của Bảng 4 ----
print("[cell] 3. hàng độ nhạy của Bảng 4 (w, C, giới thật)", flush=True)
SENS = [c for c in FO.columns if c.startswith("fuser:") and not c.startswith("fuser:F") and c != "fuser:base"]
run_tasks([(p, c, "eer") for c in SENS + ["fuser:base"] for p in ("o", "d")], "độ nhạy")
res["fuser_sens"] = {c[6:]: {m: contrast("d" if m == "VAL4" else "o", c, "fuser:base", m) for m in ("OOF4", "M_MAV", "VAL4")}
                     for c in SENS}

# ---- C + D: hai trò chơi tập con (học chéo C, lồng N) ----
print("[cell] 4. trò chơi tập con: giữ riêng, Shapley, tương tác (Q-A, Q-C, Q-D)", flush=True)
ALL = list(itertools.product([0, 1], repeat=7))
bs = lambda b: "".join(map(str, b))
FULL, EMPTY = (1,) * 7, (0,) * 7
for game in ("C", "N"):
    run_tasks([("o", f"{game}:{bs(b)}", "eer") for b in ALL], f"trò chơi {game}")


def onehot(*gs):
    return tuple(1 if g in gs else 0 for g in G7)


K_ROWS = {**{f"K1 {g}": onehot(g) for g in G7},
          "K2 P": onehot("LPCA", "LPCA norms"), "K2 I": onehot("ISPA", "XALL", "T3", "CCA"),
          "K2 P_age": onehot("LPCA", "LPCA norms", "age"), "K2 I_age": onehot("ISPA", "XALL", "T3", "CCA", "age"),
          "K3 pair": onehot("LPCA", "ISPA"), "J2 pair+norms": onehot("LPCA", "ISPA", "LPCA norms"),
          "J1 keep LPCA ISPA T3": onehot("LPCA", "ISPA", "T3")}
res["game"] = {}
for game in ("C", "N"):
    col = lambda b: f"{game}:{bs(b)}"
    R = {}
    for m in ("OOF4", "M_MAV"):
        V = {}
        e_pt, e_dr, e_jk = meas("o", col(EMPTY), m)
        for b in ALL:
            p_, d_, j_ = meas("o", col(b), m)
            V[b] = (e_pt - p_, e_dr - d_, e_jk - j_)

        def summ_v(pt, dr):
            return {"point": float(pt), "ci95": np.nanpercentile(dr, [2.5, 97.5]).round(3).tolist(),
                    "ci90": np.nanpercentile(dr, [5, 95]).round(3).tolist()}

        n = 7
        views = {}
        for i, g in enumerate(G7):
            sh_pt, sh_dr = 0.0, 0.0
            for b in ALL:
                if b[i]:
                    continue
                w = math.factorial(sum(b)) * math.factorial(n - 1 - sum(b)) / math.factorial(n)
                bi = tuple(1 if j == i else v for j, v in enumerate(b))
                sh_pt += w * (V[bi][0] - V[b][0])
                sh_dr = sh_dr + w * (V[bi][1] - V[b][1])
            nb = tuple(0 if j == i else 1 for j in range(n))
            al = onehot(g)
            views[g] = {"alone": summ_v(V[al][0], V[al][1]), "shapley": summ_v(sh_pt, sh_dr),
                        "loo": summ_v(V[FULL][0] - V[nb][0], V[FULL][1] - V[nb][1]),
                        "loo_label": contrast("o", col(nb), col(FULL), m)}
        sums = {k: (sum(views[g][k]["point"] for g in G7), None) for k in ("alone", "loo")}
        dr_al = sum(V[onehot(g)][1] for g in G7)
        dr_lo = sum(V[FULL][1] - V[tuple(0 if j == i else 1 for j in range(n))][1] for i in range(n))
        vN_pt, vN_dr = V[FULL][0], V[FULL][1]
        R[m] = {"views": views, "vN": summ_v(vN_pt, vN_dr), "M_full": meas("o", col(FULL), m)[0],
                "M_empty": e_pt, "sum_alone": summ_v(sums["alone"][0], dr_al), "sum_loo": summ_v(sums["loo"][0], dr_lo),
                "ratio_alone": summ_v(sums["alone"][0] / vN_pt, dr_al / vN_dr),
                "ratio_loo": summ_v(sums["loo"][0] / vN_pt, dr_lo / vN_dr),
                "keep": {k: contrast("o", col(b), col(FULL), m) for k, b in K_ROWS.items()},
                "keep_add": {"pair-LPCA": contrast("o", col(K_ROWS["K3 pair"]), col(onehot("LPCA")), m),
                             "pair-ISPA": contrast("o", col(K_ROWS["K3 pair"]), col(onehot("ISPA")), m)}}
        # tập tốt nhất mỗi cỡ (mô tả, chọn trên chính thước đo này)
        best = {}
        for k in range(1, 8):
            cand = [b for b in ALL if sum(b) == k]
            bb = max(cand, key=lambda b: V[b][0])
            best[k] = {"bits": bs(bb), "groups": [g for g, v in zip(G7, bb) if v], "keep": contrast("o", col(bb), col(FULL), m)}
        R[m]["best"] = best
        # Q-C: chỉ số tương tác Shapley 21 cặp
        inter = {}
        for i, j in itertools.combinations(range(n), 2):
            pt, dr, jk = 0.0, 0.0, 0.0
            for b in ALL:
                if b[i] or b[j]:
                    continue
                s_ = sum(b)
                w = math.factorial(s_) * math.factorial(n - s_ - 2) / math.factorial(n - 1)
                bij = tuple(1 if t in (i, j) else v for t, v in enumerate(b))
                bi = tuple(1 if t == i else v for t, v in enumerate(b))
                bj = tuple(1 if t == j else v for t, v in enumerate(b))
                pt += w * (V[bij][0] - V[bi][0] - V[bj][0] + V[b][0])
                dr = dr + w * (V[bij][1] - V[bi][1] - V[bj][1] + V[b][1])
                jk = jk + w * (V[bij][2] - V[bi][2] - V[bj][2] + V[b][2])
            s = estim.summarize(pt, dr, MARGIN)
            s["label"] = {"harm": "synergy", "help": "redundancy"}.get(s["verdict"], s["verdict"]) if pt != 0 else s["verdict"]
            # v là mức giảm lỗi: I > 0 bổ trợ; estim.verdict gọi Δ ≥ δ là "harm" nên đổi tên nhãn ở trên
            s["p2"] = float(min(1.0, 2 * min(np.mean(dr <= 0), np.mean(dr >= 0))))
            s["bca"] = bca(pt, dr, jk)
            inter[f"{G7[i]}|{G7[j]}"] = s
        padj = bh([v["p2"] for v in inter.values()])
        for (k, v), pa in zip(inter.items(), padj):
            v["p_bh"] = float(pa)
        R[m]["interactions"] = inter
    res["game"][game] = R
    print(f"  trò chơi {game} xong ({time.time() - T0:.0f} s)", flush=True)

# ---- E: thước đo vận hành ----
print("[cell] 5. thước đo vận hành (Q-E)", flush=True)
OPS = {"o": {"H7s": "N:1111111", "no LPCA cos": "N:0111111", "no ISPA cos": "N:1011111", "pair only": "N:1100000",
             "LPCA family only": "N:1010000", "conditions only": "N:0000000"},
       "d": {"H7s": "base", "no LPCA cos": "drop:LPCA", "no ISPA cos": "drop:ISPA", "pair only": "C:1100000",
             "LPCA family only": "C:1010000", "conditions only": "C:0000000"}}
run_tasks([(p, c, "op") for p, d in OPS.items() for c in d.values()], "vận hành")
res["oper"] = {}
for p, d in OPS.items():
    for m, cells in (MO if p == "o" else MD).items():
        if m == "M_MAV":
            continue
        for name, c in d.items():
            x = CACHE[(p, c, "op")]
            r = {}
            for k in ("fnmr1", "fnmr5", "mindcf"):
                pt = float(np.mean([x[cc][0][k] for cc in cells]))
                dr = np.mean([x[cc][1][k] for cc in cells], axis=0)
                xb = CACHE[(p, d["H7s"], "op")]
                bpt = float(np.mean([xb[cc][0][k] for cc in cells]))
                bdr = np.mean([xb[cc][1][k] for cc in cells], axis=0)
                r[k] = {"point": pt, "delta": pt - bpt, "delta_ci95": np.nanpercentile(dr - bdr, [2.5, 97.5]).round(3).tolist()}
            res["oper"].setdefault(m, {})[name] = r
    print(f"  {p} xong ({time.time() - T0:.0f} s)", flush=True)

# ---- tổng hợp ----
print("[cell] 6. tổng hợp", flush=True)


def flips(items):
    return [(n_, m) for n_, r in items for m, x in r.items() if x.get("bca_flip")]


allc = list(res["face"].items()) + [(f"sens {k}", v) for k, v in res["fuser_sens"].items()]
bias_val = [x["bias_median"] for _, r in allc for m, x in r.items() if m == "VAL4"]
bias_oof = [x["bias_median"] for _, r in allc for m, x in r.items() if m != "VAL4"]
res["summary"] = {
    "bca_flips": flips(allc),
    "bca_flips_nested": [(g, m, k) for g in ("N",) for m in ("OOF4", "M_MAV")
                         for k, x in res["game"][g][m]["keep"].items() if x["bca_flip"]],
    "val4_bias": {"n": len(bias_val), "share_negative": float(np.mean(np.array(bias_val) < 0)) if bias_val else None,
                  "median": float(np.median(bias_val)) if bias_val else None,
                  "median_abs": float(np.median(np.abs(bias_val))) if bias_val else None},
    "oof_bias": {"n": len(bias_oof), "share_negative": float(np.mean(np.array(bias_oof) < 0)) if bias_oof else None,
                 "median": float(np.median(bias_oof)) if bias_oof else None,
                 "median_abs": float(np.median(np.abs(bias_oof))) if bias_oof else None},
    "seconds": time.time() - T0}
res["summary"]["R2_val4_rule"] = bool(res["summary"]["val4_bias"]["share_negative"] is not None
                                      and res["summary"]["val4_bias"]["share_negative"] >= 2 / 3
                                      and res["summary"]["val4_bias"]["median_abs"] >= 0.1)
json.dump(res, open(OUT / "revstat.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

L = [f"REVSTAT-01: {N} lần rút seed {SEED} (smoke {SMOKE}); {res['summary']['seconds']:.0f} s; kiểm cột {chk}",
     f"lệch so với BOOT10K-01: {len(res['wiring_boot10k'])}", "", "Q-B độ lệch và BCa:",
     f"  VAL4 {res['summary']['val4_bias']}", f"  OOF {res['summary']['oof_bias']}",
     f"  luật R2 cho VAL4: {res['summary']['R2_val4_rule']}", f"  nhãn đổi dưới BCa: {res['summary']['bca_flips']}",
     f"  nhãn giữ riêng lồng đổi dưới BCa: {res['summary']['bca_flips_nested']}", ""]
for game in ("N", "C"):
    for m in ("OOF4", "M_MAV"):
        R = res["game"][game][m]
        L.append(f"Trò chơi {game} {m}: M đủ {R['M_full']:.2f}, chỉ điều kiện {R['M_empty']:.2f}, v(N) {R['vN']['point']:.2f} "
                 f"{R['vN']['ci95']}; tổng giữ riêng {R['sum_alone']['point']:.2f}, LOO {R['sum_loo']['point']:.2f}; "
                 f"tỉ số {R['ratio_alone']['point']:.2f} {R['ratio_alone']['ci95']}, {R['ratio_loo']['point']:.3f} "
                 f"{R['ratio_loo']['ci95']}")
        for g in G7:
            v = R["views"][g]
            L.append(f"  {g:11s} giữ riêng {v['alone']['point']:6.2f} {v['alone']['ci95']}  Shapley {v['shapley']['point']:6.2f} "
                     f"{v['shapley']['ci95']}  LOO {v['loo']['point']:+.2f} {v['loo_label']['ci95']} {v['loo_label']['verdict']}")
        for k, x in R["keep"].items():
            L.append(f"  giữ {k:22s} {x['delta']:+.2f} {x['ci95']} {x['verdict']} (BCa {x['bca']['verdict']})")
        for k, x in R["keep_add"].items():
            L.append(f"  thêm {k:21s} {x['delta']:+.2f} {x['ci95']} {x['verdict']}")
        for k, x in R["best"].items():
            L.append(f"  tốt nhất cỡ {k}: {'+'.join(x['groups'])} {x['keep']['delta']:+.2f}")
        L.append("  tương tác (I, CI95, nhãn, p BH):")
        for k, x in sorted(R["interactions"].items(), key=lambda kv: kv[1]["delta"]):
            L.append(f"    {k:24s} {x['delta']:+.2f} {x['ci95']} {x['label']} p_BH {x['p_bh']:.3f}")
        L.append("")
L.append("Q-E thước đo vận hành (điểm; hiệu so với H7s, CI95):")
for m, d in res["oper"].items():
    for name, r in d.items():
        L.append(f"  {m:8s} {name:17s} " + "  ".join(f"{k} {v['point']:.2f} ({v['delta']:+.2f} {v['delta_ci95']})" for k, v in r.items()))
(OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[:12]), flush=True)
print("[cell] xong", flush=True)
