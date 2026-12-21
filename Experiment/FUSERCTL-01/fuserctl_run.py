"""FUSERCTL-01 (luật: README.md cùng thư mục): một họ bộ trộn đối chứng trên 128 tập con + 62 lượt công thức.

    FAMILY=J|G|A [SMOKE=1] python -u fuserctl_run.py

Đọc gói p2review (oof / dev / fuser_core / estim / scores) và gói p2fuserctl (luồng 62 lượt, stream_level.csv,
h7s_ref.json). Ghi /kaggle/working (hoặc ./out_fuserctl) fuserctl_<F>.json và subsets_<F>_{oof,dev}.parquet.
"""
import glob
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def find_dir(marker, env):
    for r in (os.environ.get(env, ""), "/kaggle/input"):
        if r:
            hits = sorted(glob.glob(os.path.join(r, "**", marker), recursive=True))
            if hits:
                return Path(hits[0]).parent
    raise FileNotFoundError(marker)


REV = find_dir("fuser_core.py", "REVIEW_DIR")
CTL = find_dir("arms_meta.json", "CTL_DIR")
sys.path.insert(0, str(REV))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

FAMILY = os.environ.get("FAMILY", "J")
SMOKE = os.environ.get("SMOKE", "0") == "1"
PART = os.environ.get("PART", "all")          # all | core (K1, tập con, lần rút, cách nhìn) | arms (suy giảm, K4): hai notebook song song
NB, SEED, BLOCK = (500 if SMOKE else 10000), 1, 1000
METHOD = "official"
OUT = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path(os.environ.get("OUT_DIR", "out_fuserctl"))
OUT.mkdir(exist_ok=True)
T0 = time.time()
G7_EN = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]
GROUP_STREAMS = {"LPCA": ["lpca"], "ISPA": ["ca"], "LPCA norms": ["rfx_nf", "rfx_nv"], "XALL": ["xall_deep"],
                 "T3": ["t3_deep"], "CCA": ["xall_cca", "t3_cca"], "age": ["xall_age", "rfx_age"]}
H7S = [s for s in FC.ALL_STREAMS if s not in FC.GROUPS["ImageBind"]]
IN_G = set(FC.Z_F1) | set(FC.RFX_G)          # protocol g không có rfx_age
MO = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"]}
MD = {"VAL4": ["ng/En", "g/En", "ng/Ur", "g/Ur"]}


def log(*a):
    print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)


print(f"[cell] FUSERCTL-01 họ {FAMILY} SMOKE={SMOKE} NB={NB}", flush=True)
oof = pd.read_parquet(REV / "oof.parquet")
dev = pd.read_parquet(REV / "dev.parquet")
SO = pd.read_parquet(REV / "scores_oof.parquet")
SD = pd.read_parquet(REV / "scores_dev.parquet")
AO = pd.read_parquet(CTL / "arms_oof.parquet")
META = json.loads((CTL / "arms_meta.json").read_text(encoding="utf-8"))
SL = pd.read_csv(CTL / "stream_level.csv")
REF = json.loads((CTL / "h7s_ref.json").read_text(encoding="utf-8"))
assert (SO["key"].to_numpy() == oof["key"].to_numpy()).all() and (SD["key"].to_numpy() == dev["key"].to_numpy()).all()
assert (AO["key"].to_numpy() == oof["key"].to_numpy()).all()
log(f"nạp: OOF {len(oof)}, dev {len(dev)}, {len(META)} lượt")


def bits_streams(bits):
    keep = {s for g, b in zip(G7_EN, bits) if b for s in GROUP_STREAMS[g]}
    return [s for s in H7S if s in keep]


def col(bits):
    return "".join(str(b) for b in bits)


# ---------------- ba họ bộ trộn: make(train) → predict(table) ----------------
def design(t, streams, kind):
    c = FC.condition_matrix(t)
    if not streams:
        return c
    z = t[streams].to_numpy(float)
    if kind == "J":
        return np.hstack([z, c, (z[:, :, None] * c[:, None, :]).reshape(len(z), -1)])
    return np.hstack([z, c])


def fit_protocol(d, streams, kind):
    y = d["label"].to_numpy()
    if kind == "J":
        f = FC.logistic(design(d, streams, "J"), y)
        return lambda s: f(design(s, streams, "J"))
    if kind == "G":
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                           l2_regularization=1.0, early_stopping=False, random_state=0)
        m.fit(design(d, streams, "G"), y)
        return lambda s: m.decision_function(design(s, streams, "G"))
    # A: trung bình có dấu của luồng đã chuẩn hoá, không học trọng số
    if not streams:
        return lambda s: np.zeros(len(s))
    z = d[streams].to_numpy(float)
    mu, sd = z.mean(0), z.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    zs = (z - mu) / sd
    sign = np.sign(np.nan_to_num([np.corrcoef(zs[:, k], y)[0, 1] for k in range(zs.shape[1])], nan=1.0))
    sign = np.where(sign == 0, 1.0, sign)
    return lambda s: (((s[streams].to_numpy(float) - mu) / sd) * sign).mean(1)


def make_family(streams, kind):
    def make(train):
        parts = {}
        for p in ("ng", "g"):
            st = [s for s in streams if p == "ng" or s in IN_G]
            parts[p] = fit_protocol(train[train["protocol"] == p], st, kind)

        def predict(s):
            out = np.zeros(len(s))
            for p, f in parts.items():
                m = (s["protocol"] == p).to_numpy()
                if m.any():
                    out[m] = f(s[m])
            return out
        return predict
    return make


def score_subset(bits):
    mk = make_family(bits_streams(bits), FAMILY)
    return bits, FC.cross_fit(oof, mk), FC.full_fit(oof, dev, mk)


def arm_table(tag):
    t = oof.copy()
    for c in META[tag]["changed"]:
        t[c] = AO[f"{tag}|{c}"].to_numpy(float)
    return t


def arm_score(tag):
    return tag, FC.cross_fit(arm_table(tag), make_family(H7S, FAMILY))


def pmap(fn, tasks):
    # ponytail: một tiến trình. Đặt OMP_NUM_THREADS=1 để chạy song song làm LBFGS lệch 1e-3 so với số của bài (K1 trượt),
    # nên giữ số luồng BLAS mặc định và chạy tuần tự (khoảng 1–2 h trên Kaggle CPU mỗi họ).
    for t in tasks:
        yield fn(t)


# ---------------- EER ----------------
BO, BD = FC.Boot(oof, "oof", NB, SEED), FC.Boot(dev, "dev", NB, SEED)
GO, GD = dict(BO.groups), dict(BD.groups)
LO, LD = oof["label"].to_numpy(float), dev["label"].to_numpy(float)


def point(score, part):
    groups, lab = (GO, LO) if part == "o" else (GD, LD)
    x = {g: estim.eer_w(score[m], lab[m], None, METHOD) for g, m in groups.items()}
    return {k: float(np.mean([x[c] for c in v])) for k, v in (MO if part == "o" else MD).items()}


def draws(score, part):
    boot, groups, lab = (BO, GO, LO) if part == "o" else (BD, GD, LD)
    x = {}
    for g, m in groups.items():
        idx = np.flatnonzero(m)
        x[g] = np.concatenate([estim.eer_w(score[idx], lab[idx], boot.counts[b0:min(NB, b0 + BLOCK)][:, boot.pidx[idx]],
                                           METHOD) for b0 in range(0, NB, BLOCK)])
    return {k: np.mean([x[c] for c in v], axis=0) for k, v in (MO if part == "o" else MD).items()}


def summ(dp, db):
    return estim.summarize(dp, db, 0.3)


def main():
    res = {"family": FAMILY, "smoke": SMOKE, "nb": NB, "seed": SEED, "part": PART}
    if PART in ("all", "core"):
        core(res)
    if PART in ("all", "arms"):
        arms(res)
    res["seconds"] = time.time() - T0
    name = f"fuserctl_{FAMILY}.json" if PART == "all" else f"fuserctl_{FAMILY}_{PART}.json"
    (OUT / name).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log("xong")


def core(res):
    # ---- K1: cùng máy tính với bộ trộn H7s trùng cột C:<bits> (CONDBASE-01) ----
    # README §5, ghi thêm 13/12: LBFGS lệch nhẹ giữa hai máy -> K1 đo cả logit và EER; gốc so sánh là H7s dựng lại ở đây
    global HREF
    k1, k1e = 0.0, 0.0
    for bits in [(1,) * 7] + [tuple(0 if j == i else 1 for j in range(7)) for i in range(7)][:(2 if SMOKE else 7)]:
        h = FC.system(oof, dev, bits_streams(bits))["H7"]
        if bits == (1,) * 7:
            HREF = h
        so, sd = SO["C:" + col(bits)].to_numpy(float), SD["C:" + col(bits)].to_numpy(float)
        k1 = max(k1, float(np.abs(h[0] - so).max()), float(np.abs(h[1] - sd).max()))
        pr, ps = {**point(h[0], "o"), **point(h[1], "d")}, {**point(so, "o"), **point(sd, "d")}
        k1e = max(k1e, max(abs(pr[m] - ps[m]) for m in pr))
    res["K1"], res["K1_eer"] = k1, k1e
    log(f"K1 bộ trộn H7s so với cột C:<bits>: logit {k1:.1e}, EER {k1e:.2e} điểm")
    assert k1 <= 0.1 and k1e <= 0.02, (k1, k1e)

    # ---- 128 tập con ----
    allbits = list(itertools.product([0, 1], repeat=7))
    if SMOKE:
        need = {(0,) * 7, (1,) * 7, (1, 1, 0, 0, 0, 0, 0)} | {tuple(1 if j == i else 0 for j in range(7)) for i in range(2)}
        allbits = [b for b in allbits if b in need]
    O, D = {"key": oof["key"].to_numpy()}, {"key": dev["key"].to_numpy()}
    for i, (bits, o, d) in enumerate(pmap(score_subset, allbits)):
        O[col(bits)], D[col(bits)] = o, d
        if (i + 1) % 8 == 0 or i + 1 == len(allbits):
            log(f"  tập con {i + 1}/{len(allbits)}")
    assert all(np.isfinite(v).all() for k, v in O.items() if k != "key") and all(
        np.isfinite(v).all() for k, v in D.items() if k != "key")
    pd.DataFrame(O).to_parquet(OUT / f"subsets_{FAMILY}_oof.parquet", index=False)
    pd.DataFrame(D).to_parquet(OUT / f"subsets_{FAMILY}_dev.parquet", index=False)
    if FAMILY == "G":                                         # K2: tất định
        b = (1, 1, 0, 0, 0, 0, 0)
        res["K2"] = float(np.abs(score_subset(b)[1] - O[col(b)]).max())
        log(f"K2 G chạy lại {res['K2']:.1e}")
        assert res["K2"] == 0.0
    P = {c: {**point(O[c], "o"), **point(D[c], "d")} for c in O if c != "key"}
    res["points"] = P
    log("điểm 128 tập con xong")

    # ---- 10 000 lần rút cho các cột cần khoảng ----
    full, empty = col((1,) * 7), col((0,) * 7)
    single = {g: col(tuple(1 if j == i else 0 for j in range(7))) for i, g in enumerate(G7_EN)}
    loo = {g: col(tuple(0 if j == i else 1 for j in range(7))) for i, g in enumerate(G7_EN)}
    pair = col((1, 1, 0, 0, 0, 0, 0))
    j1 = col(tuple(0 if g in ("XALL", "CCA", "age", "LPCA norms") else 1 for g in G7_EN))
    j2 = col(tuple(1 if g in ("LPCA", "ISPA", "LPCA norms") else 0 for g in G7_EN))
    need = [c for c in dict.fromkeys([full, empty, pair, j1, j2] + list(single.values()) + list(loo.values())) if c in O]
    Bo = {c: draws(O[c], "o") for c in need}
    Bd = {c: draws(D[c], "d") for c in need}
    h7o, h7d = HREF[0], HREF[1]                                 # H7s dựng lại trên cùng máy (README §5, ghi thêm)
    Hb, Hbd = draws(h7o, "o"), draws(h7d, "d")
    Hp = {**point(h7o, "o"), **point(h7d, "d")}
    log(f"rút {NB} lần xong ({len(need) + 1} cột)")

    def contrast(a, r):
        x = {}
        for m in ("OOF4", "M_MAV"):
            x[m] = summ(P[a][m] - P[r][m], Bo[a][m] - Bo[r][m])
        x["VAL4"] = summ(P[a]["VAL4"] - P[r]["VAL4"], Bd[a]["VAL4"] - Bd[r]["VAL4"])
        return x

    res["system_vs_h7s"] = {m: summ(P[full][m] - Hp[m], (Bo[full] if m != "VAL4" else Bd[full])[m]
                                    - (Hb if m != "VAL4" else Hbd)[m]) for m in ("OOF4", "M_MAV", "VAL4")}
    res["h7s_points"] = Hp
    if all(c in Bo for c in [pair]):
        res["pair"] = contrast(pair, full)
    if j1 in Bo and j2 in Bo:
        res["J1"], res["J2"] = contrast(j1, full), contrast(j2, full)

    # ---- ba cách nhìn, tỉ số ----
    def mval(c, m, b=None):
        if FAMILY == "A" and c == empty:
            return 50.0 if b is None else np.full(NB, 50.0)
        return P[c][m] if b is None else Bo[c][m]

    views = {}
    if all(c in P for c in [full, empty] + list(single.values()) + list(loo.values())):
        for m in ("OOF4", "M_MAV"):
            vN = mval(empty, m) - mval(full, m)
            vNb = mval(empty, m, 1) - mval(full, m, 1)
            al = {g: mval(empty, m) - mval(single[g], m) for g in G7_EN}
            lo = {g: mval(loo[g], m) - mval(full, m) for g in G7_EN}
            alb = sum(mval(empty, m, 1) - mval(single[g], m, 1) for g in G7_EN)
            lob = sum(mval(loo[g], m, 1) - mval(full, m, 1) for g in G7_EN)
            ra, rl = alb / vNb, lob / vNb
            pc = lambda a: np.nanpercentile(a, [2.5, 97.5]).round(4).tolist()
            views[m] = {"vN": vN, "vN_ci95": pc(vNb), "alone": al, "loo": lo, "sum_alone": sum(al.values()),
                        "sum_loo": sum(lo.values()), "ratio_alone": sum(al.values()) / vN,
                        "ratio_alone_ci95": pc(ra), "ratio_loo": sum(lo.values()) / vN, "ratio_loo_ci95": pc(rl)}
        # Shapley (điểm) từ 128 tập con
        if len(P) - 0 >= 128:
            for m in ("OOF4", "M_MAV"):
                v = {b: (0.0 if sum(b) == 0 else mval(empty, m) - mval(col(b), m)) for b in itertools.product([0, 1], repeat=7)}
                sh = {}
                for i, g in enumerate(G7_EN):
                    acc = 0.0
                    for b in v:
                        if b[i]:
                            continue
                        k = sum(b)
                        w = math.factorial(k) * math.factorial(6 - k) / math.factorial(7)
                        acc += w * (v[tuple(1 if j == i else x for j, x in enumerate(b))] - v[b])
                    sh[g] = acc
                ref = REF["shapley_cross"][m]
                tau = float(kendalltau([sh[g] for g in G7_EN], [ref[g] for g in G7_EN])[0])
                rk = sorted(sh, key=sh.get, reverse=True)
                views[m].update({"shapley": sh, "shapley_sum": sum(sh.values()), "tau_vs_h7s": tau, "top2": rk[:2],
                                 "top2_h7s": sorted(ref, key=ref.get, reverse=True)[:2]})
    res["views"] = views
    log("ba cách nhìn xong")


def arms(res):
    # ---- suy giảm: 62 lượt ----
    tags = list(META) if not SMOKE else ["L00", "I00", "I10"]
    tags = [t for t in tags if t in META]

    AM = {}
    for i, (tag, s) in enumerate(pmap(arm_score, tags)):
        AM[tag] = point(s, "o")["OOF4"]
        if (i + 1) % 10 == 0 or i + 1 == len(tags):
            log(f"  lượt {i + 1}/{len(tags)}")
    k4 = None
    if FAMILY == "J":                                         # K4: Δ_sys của H7s dựng lại từ gói trùng stream_level
        hm = {t: point(FC.cross_fit(arm_table(t), lambda tr: (lambda f1, rf: (lambda s: 2 * (0.5 * f1(s) + 0.5 * rf(s))))(
            FC.f1_fit(tr, H7S), FC.rfx_fit(tr, H7S))), "o")["OOF4"] for t in tags}
        diffs = [abs((hm[r.tag] - hm[r.ref]) - r.system) for r in SL.itertuples() if r.tag in hm and r.ref in hm]
        k4 = max(diffs) if diffs else None
        log(f"K4 Δ_sys H7s so với stream_level: {k4}")
        assert k4 is None or k4 <= 0.02, k4
    res["K4"] = k4
    rows = []
    for r in SL.itertuples():
        if r.tag in AM and r.ref in AM:
            rows.append({"tag": r.tag, "ref": r.ref, "in_scan": bool(r.in_scan), "family": r.family,
                         "stream": float(r.stream), "system_h7s": float(r.system), "system_F": AM[r.tag] - AM[r.ref]})
    A = pd.DataFrame(rows)
    res["arms"] = rows
    if len(A):
        S = A[A["in_scan"]]
        sel = S[S["stream"].abs() >= 0.3]
        res["atten"] = {"n_scan": len(S), "rho": float(S["stream"].rank().corr(S["system_F"].rank())) if len(S) > 2 else None,
                        "n_ratio": len(sel), "median_ratio": float((sel["system_F"] / sel["stream"]).median()) if len(sel) else None,
                        "median_ratio_h7s": float((sel["system_h7s"] / sel["stream"]).median()) if len(sel) else None,
                        "median_ratio_family": {f: float((g["system_F"] / g["stream"]).median()) for f, g in sel.groupby("family")},
                        "n_flip": int((np.sign(sel["system_F"]) * np.sign(sel["stream"]) < 0).sum())}
        log(f"suy giảm: {res['atten']}")


if __name__ == "__main__":
    main()
