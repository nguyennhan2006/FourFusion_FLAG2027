"""BOOT10K-01: 10 000 lần rút bootstrap (seed 1) cho mọi đại lượng có nhãn của bài (luật: README.md, ghi 08/12 trước khi chạy).

Chạy trên Kaggle CPU trong gói <owner>/flag2027-p2review-p (dựng bằng pack.py); ở máy: DATA_ROOT=D:/FLAG2027_p2review_pack.
    python boot10k_run.py            # SMOKE=1: ít lần rút, ít phép so
Mỗi đại lượng: nhãn 1 000 lần rút seed 0 (tính lại, phải trùng nhãn trong bài = kiểm nối dây) và 10 000 lần rút seed 1;
độ dịch đầu mút; sai số Monte Carlo của đầu mút ước từ 10 khối 1 000 lần. Ra boot10k.json, report.txt.
"""
print("[boot] BOOT10K-01", flush=True)
import copy, glob, itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd


def find_root():
    for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input"):
        if r:
            hits = sorted(glob.glob(os.path.join(r, "**", "spec.json"), recursive=True))
            if hits:
                return Path(hits[0]).parent
    raise FileNotFoundError("spec.json")


DATA = find_root()
sys.path.insert(0, str(DATA))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402

SMOKE = os.environ.get("SMOKE", "0") == "1"
N_BIG, SEED_BIG, N_OLD, SEED_OLD = (2000 if SMOKE else 10000), 1, 1000, 0
BLOCK = 1000
N_SH = 200 if SMOKE else 1000
METHOD = "official"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_boot10k")
OUT.mkdir(exist_ok=True)
NPROC = max(1, min(4, os.cpu_count() or 1))
T0 = time.time()
MO = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"]}
MD = {"VAL4": ["ng/En", "g/En", "ng/Ur", "g/Ur"]}

print("[cell] 1. nạp gói", flush=True)
spec = json.load(open(DATA / "spec.json", encoding="utf-8"))
MARGIN = spec["margin"]
oof = pd.read_parquet(DATA / "oof.parquet")
dev = pd.read_parquet(DATA / "dev.parquet")
SO = pd.read_parquet(DATA / "scores_oof.parquet")
SD = pd.read_parquet(DATA / "scores_dev.parquet")
assert (SO["key"].to_numpy() == oof["key"].to_numpy()).all() and (SD["key"].to_numpy() == dev["key"].to_numpy()).all()
BO = {"old": FC.Boot(oof, "oof", N_OLD, SEED_OLD), "big": FC.Boot(oof, "oof", N_BIG, SEED_BIG)}
BD = {"old": FC.Boot(dev, "dev", N_OLD, SEED_OLD), "big": FC.Boot(dev, "dev", N_BIG, SEED_BIG)}
TD = {"old": estim.TableDraws(oof, N_OLD, SEED_OLD), "big": estim.TableDraws(oof, N_BIG, SEED_BIG)}
LAB_O, LAB_D = oof["label"].to_numpy(float), dev["label"].to_numpy(float)
GRP_O, GRP_D = dict(BO["old"].groups), dict(BD["old"].groups)
print(f"OOF {len(oof)} cặp, dev {len(dev)}; {SO.shape[1] - 1} cột OOF; N_BIG {N_BIG}; {NPROC} tiến trình ({time.time() - T0:.0f} s)",
      flush=True)


# ---- EER theo ô cho một cột, theo khối ----
def cell_eers(task):
    """task = (part, col, draws, scheme) → {ô: vectơ EER (n_draws,)}; scheme ∈ face / dyad / actor / point."""
    part, col, draws, scheme = task
    s = (SO if part == "o" else SD)[col].to_numpy(float)
    groups, labels = (GRP_O, LAB_O) if part == "o" else (GRP_D, LAB_D)
    bkey = "big" if draws == "sh" else draws          # "sh": N_SH lần rút đầu của bộ 10 000 (Shapley)
    boot = (BO if part == "o" else BD)[bkey]
    out = {}
    for g, m in groups.items():
        idx = np.flatnonzero(m)
        if scheme == "point":
            out[g] = np.atleast_1d(estim.eer_w(s[idx], labels[idx], None, METHOD))
            continue
        n = N_SH if draws == "sh" else boot.counts.shape[0] if scheme == "face" else TD[bkey].d1.shape[0]
        parts = []
        for b0 in range(0, n, BLOCK):
            b1 = min(n, b0 + BLOCK)
            if scheme == "face":
                W = boot.counts[b0:b1][:, boot.pidx[idx]]
            else:
                t = TD[bkey]
                W = t.d1[b0:b1][:, t.fi[idx]] * (t.d1 if scheme == "actor" else t.d2)[b0:b1][:, t.vi[idx]]
            parts.append(np.atleast_1d(estim.eer_w(s[idx], labels[idx], W, METHOD)))
        out[g] = np.concatenate(parts)
    return task, out


CACHE = {}


def run_tasks(tasks):
    tasks = [t for t in dict.fromkeys(tasks) if t not in CACHE]
    if not tasks:
        return
    t0 = time.time()
    with mp.get_context("fork").Pool(NPROC) as pool:
        for i, (task, out) in enumerate(pool.imap_unordered(cell_eers, tasks)):
            CACHE[task] = out
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                print(f"  {i + 1}/{len(tasks)} cột [{time.time() - t0:.0f} s]", flush=True)


def meas(part, col, draws, scheme, m):
    cells = (MO if part == "o" else MD)[m]
    x = CACHE[(part, col, draws, scheme)]
    return np.mean([x[c] for c in cells], axis=0)


def summ(d_point, d_boot):
    return estim.summarize(d_point, d_boot, MARGIN)


def block_endpoints(d_boot):
    """Sai số Monte Carlo của đầu mút 10 000 lần, ước từ các khối 1 000 lần."""
    k = len(d_boot) // BLOCK
    if k < 2:
        return None
    e = np.array([np.nanpercentile(d_boot[i * BLOCK:(i + 1) * BLOCK], [2.5, 97.5, 5, 95]) for i in range(k)])
    return (e.std(0, ddof=1) / math.sqrt(k)).round(4).tolist()


def same(a, b, tol=2e-3):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# ---- 1. các phép so theo người mặt ----
print("[cell] 2. phép so theo người mặt (Bảng 2–4, nhánh quét, lồng, che đông cứng)", flush=True)
face = spec["face"]
if SMOKE:
    face = [x for x in face if x["name"].startswith(("T2 drop LPCA", "T3 K1 LPCA", "T4 F1", "frozen LPCA", "nest drop LPCA"))] + \
        [x for x in face if x["name"].startswith("arm ")][:3]
tasks = []
for x in face:
    for c in [x["a"], x["r"]] + ([x["refit"]] if "refit" in x else []):
        for m in x["meas"]:
            part = "d" if m == "VAL4" else "o"
            for dr in ("old", "big"):
                tasks.append((part, c, dr, "face"))
            tasks.append((part, c, "old", "point"))
run_tasks(tasks)
res = {"N_BIG": N_BIG, "SEED_BIG": SEED_BIG, "smoke": SMOKE, "face": {}, "wiring_fail": []}
for x in face:
    r = {}
    for m in x["meas"]:
        part = "d" if m == "VAL4" else "o"
        dp = float(meas(part, x["a"], "old", "point", m)[0] - meas(part, x["r"], "old", "point", m)[0])
        do = meas(part, x["a"], "old", "face", m) - meas(part, x["r"], "old", "face", m)
        db = meas(part, x["a"], "big", "face", m) - meas(part, x["r"], "big", "face", m)
        so, sb = summ(dp, do), summ(dp, db)
        src = x["src"][m]
        ok = abs(so["delta"] - src["delta"]) <= 1e-6 and same(so["ci95"], src["ci95"]) and so["verdict"] == src["verdict"]
        r[m] = {"old": so, "big": sb, "mcse_big": block_endpoints(db), "src_verdict": src["verdict"], "wiring_ok": ok,
                "shift95": [round(sb["ci95"][i] - so["ci95"][i], 3) for i in (0, 1)], "flip": so["verdict"] != sb["verdict"]}
        if "refit" in x:     # che đông cứng: phép đọc bù (che − học lại)
            def reading(fr, cp):
                if cp["delta"] >= MARGIN and cp["ci95"][0] > 0:
                    return "fuser recovers"
                return "little use" if -MARGIN <= fr["ci90"][0] and fr["ci90"][1] <= MARGIN else "inconclusive"
            rp = float(meas(part, x["refit"], "old", "point", m)[0] - meas(part, x["r"], "old", "point", m)[0])
            for dr, d_, s_ in (("old", do, so), ("big", db, sb)):
                rb = meas(part, x["refit"], dr, "face", m) - meas(part, x["r"], dr, "face", m)
                r[m][f"reading_{dr}"] = reading(s_, summ(dp - rp, d_ - rb))
            r[m]["wiring_ok"] = ok and r[m]["reading_old"] == src["reading"]
            r[m]["flip_reading"] = r[m]["reading_old"] != r[m]["reading_big"]
        if not r[m]["wiring_ok"]:
            res["wiring_fail"].append((x["name"], m, so["delta"], so["ci95"], so["verdict"], src["delta"], src["ci95"], src["verdict"]))
    res["face"][x["name"]] = r
print(f"  xong {len(face)} phép so; kiểm nối dây trượt {len(res['wiring_fail'])} ({time.time() - T0:.0f} s)", flush=True)

# ---- 2. BH / max-T trên 48 nhánh ----
print("[cell] 3. BH và max-T, 48 nhánh", flush=True)
mu = spec["multi"]
REF = {x["a"][4:]: x["r"] for x in spec["face"] if x["name"].startswith("arm ")}
tags = [t for t in mu["tags"] if t in REF]
run_tasks([("o", c, dr, s) for t in tags for c in (f"run:{t}", REF[t]) for dr, s in (("old", "face"), ("big", "face"), ("old", "point"))])


def bh(p, q=0.05):
    p = np.asarray(p)
    n = len(p)
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(adj, 1)
    return out


res["multi"] = {}
for m in ("OOF4", "M_MAV"):
    d = np.array([meas("o", f"run:{t}", "old", "point", m)[0] - meas("o", REF[t], "old", "point", m)[0] for t in tags])
    rr = {}
    for dr in ("old", "big"):
        Bm = np.stack([meas("o", f"run:{t}", dr, "face", m) - meas("o", REF[t], dr, "face", m) for t in tags], 1)
        nb = Bm.shape[0]
        p = np.minimum(1, 2 * np.minimum((Bm <= 0).sum(0) + 1, (Bm >= 0).sum(0) + 1) / (nb + 1))
        pb = bh(p)
        sd = Bm.std(0, ddof=1)
        T = d / sd
        M = np.max(np.abs(Bm - d) / sd, axis=1)
        pm = (np.sum(M[:, None] >= np.abs(T)[None, :], 0) + 1) / (nb + 1)
        cbh = [("harm" if d[i] >= MARGIN else "help" if d[i] <= -MARGIN else "-") if pb[i] <= 0.05 else "-" for i in range(len(tags))]
        cmt = [("harm" if d[i] >= MARGIN else "help" if d[i] <= -MARGIN else "-") if pm[i] <= 0.05 else "-" for i in range(len(tags))]
        counts = {}
        for c in sorted(set(mu["category"].values())):
            ii = [i for i, t in enumerate(tags) if mu["category"][t] == c]
            counts[c] = {"harm_bh": sum(cbh[i] == "harm" for i in ii), "help_bh": sum(cbh[i] == "help" for i in ii),
                         "harm_maxT": sum(cmt[i] == "harm" for i in ii), "help_maxT": sum(cmt[i] == "help" for i in ii)}
        rr[dr] = {"counts": counts, "arms": {t: {"p": float(p[i]), "p_bh": float(pb[i]), "p_maxT": float(pm[i]), "bh": cbh[i],
                                                 "maxT": cmt[i]} for i, t in enumerate(tags)}}
    src = mu["src"][m]
    rr["wiring_ok"] = all(rr["old"]["counts"][c][k] == src[c][k] for c in rr["old"]["counts"] for k in rr["old"]["counts"][c]) \
        if not SMOKE else None
    rr["changed_arms"] = [t for t in tags if (rr["old"]["arms"][t]["bh"], rr["old"]["arms"][t]["maxT"])
                          != (rr["big"]["arms"][t]["bh"], rr["big"]["arms"][t]["maxT"])]
    if rr["wiring_ok"] is False:
        res["wiring_fail"].append(("multi", m, rr["old"]["counts"], src))
    res["multi"][m] = rr
print(f"  xong ({time.time() - T0:.0f} s)", flush=True)

# ---- 3. ba cách rút (ACTORBOOT-01) ----
print("[cell] 4. ba cách rút: theo người mặt, dyadic, theo người", flush=True)
actor = spec["actor"][:2] if SMOKE else spec["actor"]
run_tasks([("o", x[k], dr, s) for x in actor for k in ("a", "r") for dr in ("old", "big") for s in ("face", "dyad", "actor")]
          + [("o", x[k], "old", "point") for x in actor for k in ("a", "r")])
res["actor"] = {}
for x in actor:
    r = {}
    for m in ("OOF4", "M_MAV"):
        dp = float(meas("o", x["a"], "old", "point", m)[0] - meas("o", x["r"], "old", "point", m)[0])
        r[m] = {"delta": dp}
        for dr in ("old", "big"):
            for s in ("face", "dyad", "actor"):
                db = meas("o", x["a"], dr, s, m) - meas("o", x["r"], dr, s, m)
                r[m][f"ci95_{s}_{dr}"] = np.nanpercentile(db, [2.5, 97.5]).round(3).tolist()
            r[m][f"robust_{dr}"] = all(r[m][f"ci95_{s}_{dr}"][0] > 0 or r[m][f"ci95_{s}_{dr}"][1] < 0 for s in ("face", "dyad", "actor"))
        src = x["src"][m] if m in x["src"] else None
        if src is not None:
            r[m]["wiring_ok"] = abs(dp - src["delta"]) <= 1e-6 and all(same(r[m][f"ci95_{s}_old"], src[f"ci95_{s}"]) for s in ("face", "dyad", "actor"))
            if not r[m]["wiring_ok"]:
                res["wiring_fail"].append(("actor " + x["name"], m, [r[m][f"ci95_{s}_old"] for s in ("face", "dyad", "actor")],
                                           [src[f"ci95_{s}"] for s in ("face", "dyad", "actor")]))
    if x["prereg"]:
        m = x["meas"]
        r["main"] = m
        r["robust_flip"] = r[m]["robust_old"] != r[m]["robust_big"]
        r["src_robust"] = x["src"]["robust"]
    res["actor"][x["name"]] = r
pre = [r for r in res["actor"].values() if "main" in r]
res["actor_counts"] = {dr: sum(r[r["main"]][f"robust_{dr}"] for r in pre) for dr in ("old", "big")} | {"n": len(pre)}
print(f"  xong; bền dưới mọi cách rút: {res['actor_counts']} ({time.time() - T0:.0f} s)", flush=True)

# ---- 4. ISPA-FACTOR-01 (Q1–Q4′; bộ rút riêng theo ô như EERPIN-01) ----
print("[cell] 5. ISPA-FACTOR-01, bảng Q", flush=True)
IS = pd.read_parquet(DATA / "ispa_systems.parquet")
isp = spec["ispa"]
hit = set(isp["hit"])
CELLS = [tuple(c) for c in isp["cells"]]
MEAS_I = {k: [tuple(c) for c in v] for k, v in isp["measures"].items()}


def ispa_draws(seed, n):
    rng = np.random.default_rng(seed)
    B = {}
    for c, p in CELLS:
        m = ((IS["cell"] == c) & (IS["protocol"] == p)).to_numpy()
        fp, vp = IS.loc[m, "face_person"].to_numpy(), IS.loc[m, "voice_person"].to_numpy()
        P = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(range(len(P)), index=P)
        Fp = np.unique(fp)
        fx = pd.Series(range(len(Fp)), index=Fp)[fp].to_numpy()
        face = rng.multinomial(len(Fp), np.full(len(Fp), 1 / len(Fp)), size=n).astype(np.float32)
        d1 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=n).astype(np.float32)
        d2 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=n).astype(np.float32)
        clean = ~(np.isin(fp, list(hit)) | np.isin(vp, list(hit)))
        B[(c, p)] = dict(m=m, y=IS.loc[m, "label"].to_numpy(float), fx=fx, fi=ix[fp].to_numpy(), vi=ix[vp].to_numpy(),
                         face=face, d1=d1, d2=d2, clean=clean)
    return B


IB = {"old": ispa_draws(0, N_OLD), "big": ispa_draws(SEED_BIG, N_BIG)}


def ispa_cell(task):
    col, cell, dr = task
    b = IB[dr][cell]
    s = IS[col].to_numpy(float)[b["m"]]
    out = {"point": float(estim.eer_w(s, b["y"], None, METHOD)),
           "clean": float(estim.eer_w(s[b["clean"]], b["y"][b["clean"]], None, METHOD))}
    for sch in ("face", "dyad"):
        parts = []
        for b0 in range(0, b["face"].shape[0], BLOCK):
            sl = slice(b0, b0 + BLOCK)
            W = b["face"][sl][:, b["fx"]] if sch == "face" else b["d1"][sl][:, b["fi"]] * b["d2"][sl][:, b["vi"]]
            parts.append(np.atleast_1d(estim.eer_w(s, b["y"], W, METHOD)))
        out[sch] = np.concatenate(parts)
    return task, out


contr = [c for c in isp["contrasts"] if f"{c[0]}|H7s" in IS.columns and f"{c[1]}|H7s" in IS.columns]
if SMOKE:
    contr = contr[:3]
need = {f"{t}|H7s" for c in contr for t in c[:2]} | {f"{t}|H7s" for t in ("I01", "I00", "L01", "L00") if f"{t}|H7s" in IS.columns}
need |= {"L0x|noISPA", "IF3|noISPA", "L0x|H7s"} if not SMOKE else set()
itasks = [(col, cell, dr) for col in sorted(need) for cell in CELLS for dr in ("old", "big")]
ICACHE = {}
t0 = time.time()
with mp.get_context("fork").Pool(NPROC) as pool:
    for i, (task, out) in enumerate(pool.imap_unordered(ispa_cell, itasks)):
        ICACHE[task] = out
        if (i + 1) % 20 == 0 or i + 1 == len(itasks):
            print(f"  {i + 1}/{len(itasks)} ô × cột [{time.time() - t0:.0f} s]", flush=True)


def imeasure(col, mname, dr):
    parts = [ICACHE[(col, c, dr)] for c in MEAS_I[mname]]
    return {k: np.mean([x[k] for x in parts], axis=0) for k in ("point", "clean", "face", "dyad")}


def idelta(a, r, mname, dr):
    A, R = imeasure(f"{a}|H7s", mname, dr), imeasure(f"{r}|H7s", mname, dr)
    d = {k: A[k] - R[k] for k in A}
    return {"delta": float(d["point"]), "clean": float(d["clean"]),
            "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
            "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
            "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist()}


def floor(nb, mname):
    a, r = ("I01", "I00") if nb == "21" else ("L01", "L00")
    return abs(idelta(a, r, mname, "old")["delta"]) if (f"{a}|H7s", CELLS[0], "old") in ICACHE else 0.142


def iverdict(x, fl):
    lo, hi = x["ci95"]
    dlo, dhi = x["ci95_dyad"]
    big = abs(x["delta"]) >= max(isp["margin"], 2 * fl) and (lo > 0 or hi < 0)
    if big and (dlo > 0 or dhi < 0) and np.sign(x["clean"]) == np.sign(x["delta"]):
        return "có tác động"
    if big:
        return "chưa kết luận (nhạy với cách rút / người trùng)"
    if -isp["margin"] <= x["ci90"][0] and x["ci90"][1] <= isp["margin"]:
        return "không tác động (tương đương ±0.3)"
    return "chưa kết luận"


res["ispa"] = {}
for a, r, main_m, q in contr:
    row = {"question": q, "main": main_m}
    for mname in MEAS_I:
        fl = floor(isp["arms_nb"][a], mname)
        xo, xb = idelta(a, r, mname, "old"), idelta(a, r, mname, "big")
        xo["verdict"], xb["verdict"] = iverdict(xo, fl), iverdict(xb, fl)
        src = isp["src"].get(f"{a}-{r}", {}).get(mname)
        ok = src is not None and abs(xo["delta"] - src["delta"]) <= 1e-6 and same(xo["ci95"], src["ci95"]) \
            and same(xo["ci95_dyad"], src["ci95_dyad"]) and xo["verdict"] == src["verdict"]
        row[mname] = {"old": xo, "big": xb, "floor": fl, "wiring_ok": ok, "flip": xo["verdict"] != xb["verdict"]}
        if not ok:
            res["wiring_fail"].append(("ispa " + f"{a}-{r}", mname, xo, src))
    res["ispa"][f"{a}-{r}"] = row
if not SMOKE:
    res["ispa_R"] = {}
    for mname in ("M_MAV", "M_OOF4"):
        r_ = {}
        for dr in ("old", "big"):
            nl, ni, hl = imeasure("L0x|noISPA", mname, dr), imeasure("IF3|noISPA", mname, dr), imeasure("L0x|H7s", mname, dr)
            num, den = nl["point"] - ni["point"], nl["point"] - hl["point"]
            r_[dr] = {"R": float(num / den), "numerator": float(num),
                      "numerator_ci95": np.nanpercentile(nl["face"] - ni["face"], [2.5, 97.5]).round(3).tolist()}
        r_["src"] = isp["src_R"].get(f"R_{mname}")
        res["ispa_R"][mname] = r_
print(f"  xong ({time.time() - T0:.0f} s)", flush=True)

# ---- 5. Shapley trò chơi C, 1 000 lần rút (thay 200) ----
print("[cell] 6. Shapley trò chơi C", flush=True)
G7_EN = spec["G7_EN"]
ALL_BITS = list(itertools.product([0, 1], repeat=7))
ccol = lambda bits: "C:" + "".join(map(str, bits))
run_tasks([("o", ccol(b), "sh", "face") for b in ALL_BITS] + [("o", ccol(b), "old", "point") for b in ALL_BITS])
res["shapley"] = {}
for m in ("OOF4", "M_MAV"):
    E = (meas("o", ccol((0,) * 7), "old", "point", m)[0], meas("o", ccol((0,) * 7), "sh", "face", m))
    val = {b: (E[0] - meas("o", ccol(b), "old", "point", m)[0], E[1] - meas("o", ccol(b), "sh", "face", m)) for b in ALL_BITS}
    for i, g in enumerate(G7_EN):
        pt, bb = 0.0, np.zeros(N_SH)
        for b in ALL_BITS:
            if b[i]:
                continue
            w = math.factorial(sum(b)) * math.factorial(6 - sum(b)) / math.factorial(7)
            wi = tuple(1 if j == i else v for j, v in enumerate(b))
            pt += w * (val[wi][0] - val[b][0])
            bb = bb + w * (val[wi][1] - val[b][1])
        src = spec["shapley_src"][g][m]
        res["shapley"].setdefault(g, {})[m] = {"point": float(pt), "ci95_1000": np.nanpercentile(bb, [2.5, 97.5]).round(3).tolist(),
                                               "ci95_200_src": src["C_ci95"], "point_src": src["C"],
                                               "point_ok": abs(pt - src["C"]) <= 1e-6}
print(f"  xong ({time.time() - T0:.0f} s)", flush=True)

# ---- tổng ----
print("[cell] 7. tổng hợp", flush=True)
flips = [(n, m) for n, r in res["face"].items() for m, x in r.items() if x["flip"]]
flips_rd = [(n, m) for n, r in res["face"].items() for m, x in r.items() if x.get("flip_reading")]
iflips = [(k, m) for k, r in res["ispa"].items() for m, x in r.items() if isinstance(x, dict) and x.get("flip")]
aflips = [n for n, r in res["actor"].items() if r.get("robust_flip")]
shifts = [abs(v) for r in res["face"].values() for x in r.values() for v in x["shift95"]]
mcse = [v for r in res["face"].values() for x in r.values() if x["mcse_big"] for v in x["mcse_big"][:2]]
res["summary"] = {"face_flips": flips, "frozen_reading_flips": flips_rd, "ispa_flips": iflips, "actor_robust_flips": aflips,
                  "multi_changed": {m: res["multi"][m]["changed_arms"] for m in res["multi"]},
                  "multi_counts_changed": {m: res["multi"][m]["old"]["counts"] != res["multi"][m]["big"]["counts"] for m in res["multi"]},
                  "max_shift95": max(shifts) if shifts else None, "median_shift95": float(np.median(shifts)) if shifts else None,
                  "max_mcse95": max(mcse) if mcse else None, "n_wiring_fail": len(res["wiring_fail"]),
                  "rule": "T2" if not (flips or flips_rd or iflips or aflips or any(res["multi"][m]["changed_arms"] for m in res["multi"])) else "T3/T4",
                  "seconds": time.time() - T0}
json.dump(res, open(OUT / "boot10k.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
L = [f"BOOT10K-01: {N_BIG} lần rút seed {SEED_BIG} (smoke {SMOKE}); {res['summary']['seconds']:.0f} s",
     f"kiểm nối dây trượt: {len(res['wiring_fail'])}"] + [f"  {w}" for w in res["wiring_fail"][:30]]
L.append(f"đổi nhãn theo người mặt: {flips}")
L.append(f"đổi phép đọc che đông cứng: {flips_rd}")
L.append(f"đổi nhãn bảng Q: {iflips}")
L.append(f"đổi 'bền dưới mọi cách rút': {aflips}; đếm {res['actor_counts']}")
for m in res["multi"]:
    L.append(f"BH / max-T {m}: đổi nhánh {res['multi'][m]['changed_arms']}; đếm cũ {res['multi'][m]['old']['counts']} | mới {res['multi'][m]['big']['counts']}")
L.append(f"độ dịch đầu mút CI95: lớn nhất {res['summary']['max_shift95']}, trung vị {res['summary']['median_shift95']}; "
         f"sai số Monte Carlo lớn nhất (10 000 lần) {res['summary']['max_mcse95']}")
for n, r in res["face"].items():
    for m, x in r.items():
        L.append(f"{n:24s} {m:5s} {x['old']['delta']:+.3f} cũ {x['old']['ci95']} {x['old']['verdict']:7s} | mới {x['big']['ci95']} "
                 f"{x['big']['verdict']:7s} | mcse {x['mcse_big']}" + (f" | đọc {x['reading_old']} → {x['reading_big']}" if "reading_old" in x else ""))
for k, r in res["ispa"].items():
    x = r[r["main"]]
    L.append(f"Q {k:12s} {r['main']:6s} {x['old']['delta']:+.3f} cũ {x['old']['ci95']} dy {x['old']['ci95_dyad']} {x['old']['verdict']} | "
             f"mới {x['big']['ci95']} dy {x['big']['ci95_dyad']} {x['big']['verdict']}")
for g, r in res["shapley"].items():
    L.append(f"Shapley {g:11s} " + " | ".join(f"{m} {x['point']:.2f} CI 200 {x['ci95_200_src']} → 1000 {x['ci95_1000']}" for m, x in r.items()))
L.append(f"luật: {res['summary']['rule']}")
txt = "\n".join(L)
print(txt, flush=True)
(OUT / "report.txt").write_text(txt + "\n", encoding="utf-8")
print("[cell] xong", flush=True)
