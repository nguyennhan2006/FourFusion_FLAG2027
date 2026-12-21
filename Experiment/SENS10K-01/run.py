"""SENS10K-01: sáu phân tích độ nhạy S1–S6 của P2 ở 10 000 lần rút, seed 1 (luật: README.md, ghi 12/12 trước khi tính).

    python run.py --nboot 10000 --seed 1          # Kaggle CPU (gói flag2027-sens10k-p + flag2027-p2review-p)
    python run.py --wiring-only                   # chỉ 1 000 lần rút, seed 0: kiểm nối dây với số của sáu nguồn
    python run.py --wiring-only --only S3,S5      # chạy một phần (máy)

Mỗi phân tích tính lại đúng các đại lượng của thí nghiệm nguồn, giữ nguyên cách rút của nguồn, chỉ đổi số lần rút và seed:
bộ rút theo người mặt của notebook 32 (FC.Boot) trên đúng bảng phân tích dùng (S1, S3, S4, S5, nhánh quét của S2, phía OOF
của D), bộ rút theo ô kiểu ISPA-FACTOR-01 (người mặt + dyadic; bảng Q của S2, SpeakingFaces và H_src của S6). Ước lượng EER
chính thức (estim.eer_w). Cài đặt "old" = (1 000, 0) để kiểm nối dây và đặt cạnh; "big" = (--nboot, --seed); "sf2" =
(--nboot, 2) chỉ cho phía SF của hiệu SF − OOF (D, README §2).
"""
import argparse, glob, itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

print("[cell] SENS10K-01: nạp gói", flush=True)


def find(name, env):
    for r in (os.environ.get(env, ""), "/kaggle/input"):
        if r:
            hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
            if hits:
                return Path(hits[0]).parent
    raise FileNotFoundError(name)


P2R, SENS = find("spec.json", "P2R_ROOT"), find("sens_ref.json", "SENS_ROOT")
sys.path.insert(0, str(P2R))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--old-nboot", type=int, default=1000)
ap.add_argument("--old-seed", type=int, default=0)
ap.add_argument("--wiring-only", action="store_true")
ap.add_argument("--only", default="S1,S2,S3,S4,S5,S6,D")
ap.add_argument("--nproc", type=int, default=min(4, os.cpu_count() or 1))
ap.add_argument("--out", default="/kaggle/working" if Path("/kaggle/working").exists() else "out")
A = ap.parse_args()
ONLY = set(A.only.split(","))
if A.wiring_only:
    ONLY.discard("D")
SETS = {"old": (A.old_nboot, A.old_seed)} | ({} if A.wiring_only else {"big": (A.nboot, A.seed), "sf2": (A.nboot, 2)})
WIRE = SETS["old"] == (1000, 0)
NPROC = A.nproc if "fork" in mp.get_all_start_methods() else 1
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
METHOD, BLOCK = "official", 1000

spec = json.load(open(P2R / "spec.json", encoding="utf-8"))
REF = json.load(open(SENS / "sens_ref.json", encoding="utf-8"))
MARGIN = spec["margin"]
G7_EN, P_IDX, I_IDX = spec["G7_EN"], spec["P_IDX"], spec["I_IDX"]
N7 = 7
ALL_BITS = list(itertools.product([0, 1], repeat=N7))
FULL, EMPTY = (1,) * N7, (0,) * N7
bstr = lambda b: "".join(str(x) for x in b)
bits_of = lambda groups: tuple(1 if g in groups else 0 for g in G7_EN)
alone_b = lambda i: tuple(int(j == i) for j in range(N7))
rest_b = lambda i: tuple(int(j != i) for j in range(N7))
MEAS_O = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"],
          "OOF4_ng": ["ng/v4_en", "ng/en_ext"], "OOF4_g": ["g/v4_en", "g/en_ext"],
          "G2": ["g/v4_en", "g/en_ext"], "NG2": ["ng/v4_en", "ng/en_ext"]}
MEAS_D = {"VAL4": ["ng/En", "g/En", "ng/Ur", "g/Ur"]}
CELLS_O, CELLS_D = sorted(set(sum(MEAS_O.values(), []))), MEAS_D["VAL4"]
MO, MD = ("OOF4", "M_MAV"), ("VAL4",)

oof, dev = pd.read_parquet(P2R / "oof.parquet"), pd.read_parquet(P2R / "dev.parquet")
SO, SD = pd.read_parquet(P2R / "scores_oof.parquet"), pd.read_parquet(P2R / "scores_dev.parquet")
EX = pd.read_parquet(SENS / "sens_oof.parquet")
assert (SO["key"].to_numpy() == oof["key"].to_numpy()).all() and (SD["key"].to_numpy() == dev["key"].to_numpy()).all()
assert (EX["key"].to_numpy() == oof["key"].to_numpy()).all()
held, lab = set(REF["flag"]["held"]), set(REF["flag"]["lab"])
RUNS = [tuple(r) for r in REF["flag"]["runs"]]
MASK = {"oof": np.ones(len(oof), bool), "oofc": ~(oof["face_person"].isin(lab) | oof["voice_person"].isin(lab)).to_numpy(),
        "dev": np.ones(len(dev), bool), "devd": ~(dev["face_person"].isin(held) | dev["voice_person"].isin(held)).to_numpy()}
SIDE = {"oof": "o", "oofc": "o", "dev": "d", "devd": "d"}


def col_o(c):
    return (SO[c] if c in SO.columns else EX[c]).to_numpy(float)


def col_d(c):
    return SD[c].to_numpy(float)


# ---------------------------------------------------------------- bộ rút
BOOT, GRP, LAB = {}, {}, {}


def table_boot(tab, sn):
    if (tab, sn) not in BOOT:
        base = oof if SIDE[tab] == "o" else dev
        t = base[MASK[tab]].reset_index(drop=True)
        n, seed = SETS[sn]
        b = FC.Boot(t, "oof" if SIDE[tab] == "o" else "dev", n, seed)
        BOOT[(tab, sn)] = b
        keep = CELLS_O if SIDE[tab] == "o" else CELLS_D
        GRP[tab] = {g: m for g, m in b.groups if g in keep}
        LAB[tab] = t["label"].to_numpy(float)
    return BOOT[(tab, sn)]


def cell_draws(T, cells, seed, n, hit):
    """Bộ rút theo ô của ISPA-FACTOR-01 / NLREG-01 boot_table (người mặt; dyadic mặt × giọng), giữ số đếm, nở theo khối."""
    rng = np.random.default_rng(seed)
    B = {}
    for c, p in cells:
        m = ((T["cell"] == c) & (T["protocol"] == p)).to_numpy()
        fp, vp = T.loc[m, "face_person"].to_numpy(), T.loc[m, "voice_person"].to_numpy()
        P = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(range(len(P)), index=P)
        Fp = np.unique(fp)
        fx = pd.Series(range(len(Fp)), index=Fp)[fp].to_numpy()
        face = rng.multinomial(len(Fp), np.full(len(Fp), 1 / len(Fp)), size=n).astype(np.float32)
        d1 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=n).astype(np.float32)
        d2 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=n).astype(np.float32)
        clean = ~(np.isin(fp, list(hit)) | np.isin(vp, list(hit)))
        B[(c, p)] = dict(m=m, y=T.loc[m, "label"].to_numpy(float), fx=fx, fi=ix[fp].to_numpy(), vi=ix[vp].to_numpy(),
                         face=face, d1=d1, d2=d2, clean=clean)
    return B


HIT = set(REF["hit"])
assert HIT == set(spec["ispa"]["hit"])
CELL_TAB, DRAWS = {}, {}
if "S2" in ONLY:
    IS = pd.read_parquet(P2R / "ispa_systems.parquet")
    assert (IS["key"].to_numpy() == oof["key"].to_numpy()).all()
    for c in EX.columns:
        if c.startswith("na:"):
            IS[c[3:]] = EX[c].to_numpy(float)
    CELL_TAB["ispa"] = (IS, [tuple(c) for c in spec["ispa"]["cells"]])
if "S6" in ONLY or "D" in ONLY:
    SX = pd.read_parquet(SENS / "sf_sys.parquet")
    SFS = pd.read_parquet(SENS / "sf_subsets.parquet").set_index("key")
    sfm = (SX["cell"] == "sf_en").to_numpy()
    sub = SFS.loc[SX.loc[sfm, "key"].to_numpy()]
    assert len(sub) == int(sfm.sum()) and np.isfinite(sub.to_numpy(float)).all()
    extra = {}
    for c in sub.columns:
        v = np.full(len(SX), np.nan)
        v[sfm] = sub[c].to_numpy(float)
        extra["sub:" + c[1:]] = v
    SX = pd.concat([SX, pd.DataFrame(extra)], axis=1)
    # EXTSF-01: IS.CELLS = sorted(6 ô ISPA + 2 ô SF); thứ tự rút đi qua cả 8 ô
    CELL_TAB["sf"] = (SX, sorted(set([tuple(c) for c in spec["ispa"]["cells"]] + [("sf_en", "ng"), ("sf_en", "g")])))
if "S6" in ONLY:
    SOLO = pd.read_parquet(SENS / "solo.parquet")
    CELL_TAB["solo"] = (SOLO, sorted(set(tuple(c) for c in spec["ispa"]["measures"]["M_MAV"])))


def draws(dname, sn):
    if (dname, sn) not in DRAWS:
        n, seed = SETS[sn]
        T, cells = CELL_TAB[dname]
        DRAWS[(dname, sn)] = cell_draws(T, cells, seed, n, HIT)
    return DRAWS[(dname, sn)]


# ---------------------------------------------------------------- việc tính (một cột × bộ rút)
def work(task):
    if task[0] == "T":                                  # ("T", bảng, cột, cài đặt) → {ô: (điểm, vectơ EER)}
        _, tab, c, sn = task
        b = BOOT[(tab, sn)]
        s = (col_o(c) if SIDE[tab] == "o" else col_d(c))[MASK[tab]]
        y = LAB[tab]
        out = {}
        for g, m in GRP[tab].items():
            idx = np.flatnonzero(m)
            pt = float(estim.eer_w(s[idx], y[idx], None, METHOD))
            parts = [np.atleast_1d(estim.eer_w(s[idx], y[idx], b.counts[b0:b0 + BLOCK][:, b.pidx[idx]], METHOD))
                     for b0 in range(0, b.counts.shape[0], BLOCK)]
            out[g] = (pt, np.concatenate(parts))
        return task, out
    _, dname, c, cell, sn, schemes = task                # ("C", bộ, cột, ô, cài đặt, cách rút) → điểm, sạch, face, dyad
    bb = DRAWS[(dname, sn)][cell]
    s = CELL_TAB[dname][0][c].to_numpy(float)[bb["m"]]
    out = {"point": float(estim.eer_w(s, bb["y"], None, METHOD)),
           "clean": float(estim.eer_w(s[bb["clean"]], bb["y"][bb["clean"]], None, METHOD))}
    for sch in schemes:
        parts = []
        for b0 in range(0, bb["face"].shape[0], BLOCK):
            sl = slice(b0, b0 + BLOCK)
            W = bb["face"][sl][:, bb["fx"]] if sch == "face" else bb["d1"][sl][:, bb["fi"]] * bb["d2"][sl][:, bb["vi"]]
            parts.append(np.atleast_1d(estim.eer_w(s, bb["y"], W, METHOD)))
        out[sch] = np.concatenate(parts)
    return task, out


CACHE = {}


def run_tasks(tasks):
    tasks = [t for t in dict.fromkeys(tasks) if t not in CACHE]
    for t in tasks:                                      # dựng bộ rút trước khi chia tiến trình (fork chép sẵn)
        if t[0] == "T":
            table_boot(t[1], t[3])
        else:
            draws(t[1], t[4])
    cost = lambda t: SETS[t[3] if t[0] == "T" else t[4]][0] * (6 if t[0] == "T" and SIDE[t[1]] == "o" else 1)
    tasks.sort(key=cost, reverse=True)
    t0 = time.time()
    print(f"  {len(tasks)} việc, {NPROC} tiến trình", flush=True)
    pool = mp.get_context("fork").Pool(NPROC) if NPROC > 1 else None
    it = pool.imap_unordered(work, tasks) if pool else map(work, tasks)
    for i, (task, out) in enumerate(it):
        CACHE[task] = out
        if (i + 1) % 25 == 0 or i + 1 == len(tasks):
            print(f"  {i + 1}/{len(tasks)} việc [{time.time() - t0:.0f} s]", flush=True)
    if pool:
        pool.close()
        pool.join()


# ---------------------------------------------------------------- thống kê dùng chung
def summ(d_point, d_boot):
    return estim.summarize(d_point, d_boot, MARGIN)


def tm(tab, c, sn, m):
    """Thước đo trên bảng (như estim.boot_eers: trung bình các ô, bỏ NaN như pandas)."""
    x = CACHE[("T", tab, c, sn)]
    cells = MEAS_O[m] if SIDE[tab] == "o" else MEAS_D[m]
    return float(np.mean([x[g][0] for g in cells])), np.nanmean(np.vstack([x[g][1] for g in cells]), axis=0)


def tcon(tab, a, r, sn, m):
    pa, ba = tm(tab, a, sn, m)
    pr, br = tm(tab, r, sn, m)
    return summ(pa - pr, ba - br)


def cm(dname, c, sn, cells, kinds=("point", "clean", "face", "dyad")):
    parts = [find_c(dname, c, cell, sn) for cell in cells]
    return {k: np.mean([p[k] for p in parts], axis=0) for k in kinds if all(k in p for p in parts)}


def find_c(dname, c, cell, sn):
    for sch in (("face", "dyad"), ("face",), ()):
        t = ("C", dname, c, cell, sn, sch)
        if t in CACHE:
            return CACHE[t]
    raise KeyError((dname, c, cell, sn))


def idelta(dname, a, r, sn, cells, mde=False):
    A, R = cm(dname, a, sn, cells), cm(dname, r, sn, cells)
    d = {k: A[k] - R[k] for k in A if k in R}
    x = {"delta": float(d["point"]), "clean": float(d["clean"]),
         "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
         "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
         "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist()}
    if mde:
        x["mde"] = float(2.8 * np.nanstd(d["face"]))
    return x


def iverdict(x, fl):
    lo, hi = x["ci95"]
    dlo, dhi = x["ci95_dyad"]
    big = abs(x["delta"]) >= max(MARGIN, 2 * fl) and (lo > 0 or hi < 0)
    if big and (dlo > 0 or dhi < 0) and np.sign(x["clean"]) == np.sign(x["delta"]):
        return "có tác động"
    if big:
        return "chưa kết luận (nhạy với cách rút / người trùng)"
    if -MARGIN <= x["ci90"][0] and x["ci90"][1] <= MARGIN:
        return "không tác động (tương đương ±0.3)"
    return "chưa kết luận"


def crit(x):
    """Các tiêu chí ngưỡng của một nhãn: > 0 là thoả; |giá trị| là khoảng cách tới ngưỡng."""
    c = {}
    if "ci95" in x:
        c["ci95_excludes_0"] = round(max(x["ci95"][0], -x["ci95"][1]), 3)
    if "ci90" in x:
        c["ci90_inside_margin"] = round(min(MARGIN - x["ci90"][1], x["ci90"][0] + MARGIN), 3)
    if "ci95_dyad" in x:
        c["dyad_ci95_excludes_0"] = round(max(x["ci95_dyad"][0], -x["ci95_dyad"][1]), 3)
    return c


QUANT, WIRING = [], []


def record(analysis, qid, old, big, label_key="verdict", role="sensitivity", extra_crit=None):
    """Một đại lượng: khoảng + nhãn ở 1 000 / seed 0 và ở 10 000 / seed 1; nhãn đổi thì kèm khoảng cách tới ngưỡng ở 1 000."""
    rec = {"analysis": analysis, "id": qid, "role": role, "point": old.get("delta", old.get("point")),
           "k1": {k: old[k] for k in ("ci95", "ci90", "ci95_dyad", "verdict", label_key) if k in old}}
    if big is not None:
        rec["k10"] = {k: big[k] for k in ("ci95", "ci90", "ci95_dyad", "verdict", label_key) if k in big}
        if label_key in old:
            rec["changed"] = old[label_key] != big[label_key]
            if rec["changed"]:
                c1, c10 = crit(old) | (extra_crit(old) if extra_crit else {}), crit(big) | (extra_crit(big) if extra_crit else {})
                flipped = {k: v for k, v in c1.items() if (v > 0) != (c10.get(k, v) > 0)}
                rec["dist_1k"] = flipped or c1
    QUANT.append(rec)
    return rec


def wire(name, mine, src, tol=1e-6):
    """Kiểm nối dây: điểm ≤ tol, đầu mút (đã làm tròn 3 số như nguồn) khớp, nhãn trùng."""
    bad, ncmp = [], 0
    for k, v in src.items():
        if k not in mine:
            continue
        a = mine[k]
        ncmp += 1
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if abs(a - v) > tol:
                bad.append((k, a, v))
        elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
            if max(abs(x - y) for x, y in zip(a, v)) > 1e-9:
                bad.append((k, a, v))
        elif isinstance(v, (str, bool)) and a != v:
            bad.append((k, a, v))
    if not ncmp:
        bad.append(("no key compared", sorted(mine)[:6], sorted(src)[:6]))
    WIRING.append({"name": name, "ncmp": ncmp, "bad": bad})
    return not bad


def settings():
    return [sn for sn in ("old", "big") if sn in SETS]


# ================================================================= S1 VALDUP-01
KEEP = {"K1:" + g: [g] for g in G7_EN} | {"K2:P": ["LPCA", "LPCA norms"], "K2:I": ["ISPA", "XALL", "T3", "CCA"],
                                           "K2:P_age": ["LPCA", "LPCA norms", "age"],
                                           "K2:I_age": ["ISPA", "XALL", "T3", "CCA", "age"], "K3": ["LPCA", "ISPA"]}
ARMS = [f"F{i}" for i in range(1, 8)]
COMPS = [("drop:" + g, "base", "T2") for g in G7_EN] + [(k, "base", "T3") for k in KEEP] \
    + [("K3", "K1:LPCA", "K4"), ("K3", "K1:ISPA", "K4")] + [("fuser:" + k, "base", "T4") for k in ARMS]
cname = lambda k: "C:" + bstr(bits_of(KEEP[k])) if k in KEEP else k
B10K = {"T2": lambda a, r: "T2 drop " + a[5:], "T4": lambda a, r: "T4 " + a[6:],
        "T3": lambda a, r: "T3 " + a.replace(":", " "), "K4": lambda a, r: "T3 K4 pair−" + r[3:]}


def need_S1():
    t = []
    for sn in settings():
        for a, r, _ in COMPS:
            for c in (cname(a), cname(r)):
                t += [("T", tab, c, sn) for tab in ("oof", "oofc", "dev", "devd")]
        for tag, rf in RUNS:
            for c in (f"run:{tag}", f"run:{rf}"):
                t += [("T", "dev", c, sn), ("T", "devd", c, sn)]
    return t


PTO = {}


def point_o(c, m):
    if c not in PTO:
        s, y = col_o(c), oof["label"].to_numpy(float)
        PTO[c] = {g: float(estim.eer_w(s[mm], y[mm], None, METHOD)) for g, mm in dict(table_boot("oof", "old").groups).items()
                  if g in CELLS_O}
    return float(np.mean([PTO[c][g] for g in MEAS_O[m]]))


def S1():
    res = {}
    for sn in settings():
        r = {}
        for part, to, td, mo, md in (("full", "oof", "dev", MO, MD), ("valdup", None, "devd", (), MD),
                                     ("oofclean", "oofc", None, MO, ())):
            comps = {}
            for a, rf, tb in COMPS:
                x = {"table": tb}
                for m in mo:
                    x[m] = tcon(to, cname(a), cname(rf), sn, m)
                for m in md:
                    x[m] = tcon(td, cname(a), cname(rf), sn, m)
                comps[f"{a}|{rf}"] = x
            r[part] = {"comps": comps}
            if part in ("full", "valdup"):
                rr = {}
                for tag, rf in RUNS:
                    v = tcon(td, f"run:{tag}", f"run:{rf}", sn, "VAL4")
                    rr[tag] = {"OOF4": point_o(f"run:{tag}", "OOF4") - point_o(f"run:{rf}", "OOF4"), "VAL4": v["delta"],
                               "VAL4_ci95": v["ci95"]}
                x = np.array([v["OOF4"] for v in rr.values()])
                y = np.array([v["VAL4"] for v in rr.values()])
                r[part]["runs"] = {"n": len(rr), "rho": float(spearmanr(x, y).statistic),
                                   "excl0": [t for t, v in rr.items() if v["VAL4_ci95"][0] > 0 or v["VAL4_ci95"][1] < 0],
                                   "med_width": float(np.median([v["VAL4_ci95"][1] - v["VAL4_ci95"][0] for v in rr.values()])),
                                   "arms": rr}
        flips = {}
        for part, meas in (("valdup", MD), ("oofclean", MO)):
            flips[part] = [(k, m, r["full"]["comps"][k][m]["verdict"], r[part]["comps"][k][m]["verdict"],
                            round(r["full"]["comps"][k][m]["delta"], 3), round(r[part]["comps"][k][m]["delta"], 3))
                           for k in r["full"]["comps"] for m in meas
                           if r["full"]["comps"][k][m]["verdict"] != r[part]["comps"][k][m]["verdict"]]
        r["flips"] = flips
        r["rule"] = "V1" if not flips["valdup"] and not flips["oofclean"] else "V2"
        res[sn] = r
    src = REF["valdup"]
    if WIRE:
        o = res["old"]
        for part, meas in (("full", MO + MD), ("valdup", MD), ("oofclean", MO)):
            for k, x in o[part]["comps"].items():
                for m in meas:
                    wire(f"S1 {part} {k} {m}", x[m], src[part]["comps"][k][m])
        for part in ("full", "valdup"):
            a, b = o[part]["runs"], src[part]["runs"]
            wire(f"S1 runs {part}", {"rho": a["rho"], "med_width": a["med_width"], "excl0": str(sorted(a["excl0"]))},
                 {"rho": b["rho"], "med_width": b["med_width"], "excl0": str(sorted(b["excl0"]))})
        wire("S1 flips", {"flips": json.dumps(o["flips"])}, {"flips": json.dumps(src["flips"])})
    if "big" in res and SETS["big"] == (REF["boot10k"]["N_BIG"], REF["boot10k"]["SEED_BIG"]):
        bk = REF["boot10k"]["face"]
        for a, rf, tb in COMPS:
            nm = B10K[tb](a, rf)
            for m in MO + MD:
                if nm in bk and m in bk[nm]:
                    wire(f"S1 full@10k vs BOOT10K {nm} {m}", res["big"]["full"]["comps"][f"{a}|{rf}"][m], bk[nm][m]["big"])
    for part, meas in (("full", MO + MD), ("valdup", MD), ("oofclean", MO)):
        for k in res["old"][part]["comps"]:
            for m in meas:
                record("S1", f"{part} {k} {m}", res["old"][part]["comps"][k][m],
                       res["big"][part]["comps"][k][m] if "big" in res else None, role="main_ref" if part == "full" else "sensitivity")
    for part in ("full", "valdup"):
        for tag in res["old"][part]["runs"]["arms"]:
            f = lambda r: {"delta": r["VAL4"], "ci95": r["VAL4_ci95"],
                           "excl0": bool(r["VAL4_ci95"][0] > 0 or r["VAL4_ci95"][1] < 0)}
            record("S1", f"runs {part} {tag} VAL4", f(res["old"][part]["runs"]["arms"][tag]),
                   f(res["big"][part]["runs"]["arms"][tag]) if "big" in res else None, label_key="excl0",
                   role="main_ref" if part == "full" else "sensitivity")
    return res


# ================================================================= S2 NESTARM-01
BASES = {"IF0": "21", "IF2": "21", "IF1": "21", "IF4a": "21", "IF4b": "21", "I20": "21", "I33": "21",
         "L0x": "20", "IF3": "20", "L30": "20", "L32": "20"}
QCON = [("IF2", "IF0", "M_MAV", "Q1"), ("IF1", "IF0", "M_MAV", "Q2"), ("IF3", "L0x", "M_MAV", "Q3"),
        ("IF4a", "IF0", "M_HI", "Q4"), ("IF4b", "IF0", "M_HI", "Q4'")]
SCAN = [("L30", "L00", "OOF4"), ("L32", "L00", "OOF4"), ("I20", "I00", "M_MAV"), ("I33", "I00", "M_MAV")]
MEAS_I = {k: [tuple(c) for c in v] for k, v in spec["ispa"]["measures"].items()}
CELLS_I = [tuple(c) for c in spec["ispa"]["cells"]]
QCOLS = sorted({f"{p}:{t}|H7s" for a, r, _, _ in QCON for t in (a, r) for p in ("cross", "nest")}
               | {f"{p}:{t}|noISPA" for t in ("L0x", "IF3") for p in ("cross", "nest")})


def need_S2():
    t = []
    for sn in settings():
        t += [("C", "ispa", c, cell, sn, ("face", "dyad")) for c in QCOLS for cell in CELLS_I]
        t += [("T", "oof", f"na:{p}:{x}|H7s", sn) for a, r, _ in SCAN for x in (a, r) for p in ("cross", "nest")]
    return t


def S2():
    IST = CELL_TAB["ispa"][0]
    y_all = IST["label"].to_numpy(float)

    def pt_meas(c, mname):
        s = IST[c].to_numpy(float)
        out = []
        for cell in MEAS_I[mname]:
            m = draws("ispa", "old")[cell]["m"]
            out.append(estim.eer_w(s[m], y_all[m], None, METHOD))
        return float(np.mean(out))

    def floor(nb, mname):
        a, r = ("I01|H7s", "I00|H7s") if nb == "21" else ("L01|H7s", "L00|H7s")
        return abs(pt_meas(a, mname) - pt_meas(r, mname))

    res = {}
    for sn in settings():
        r = {"Q": {}, "R": {}, "scan": {}}
        for a, rf, main_m, q in QCON:
            row = {"question": q, "main": main_m}
            for mname in MEAS_I:
                fl = floor(BASES[a], mname)
                xc = idelta("ispa", f"cross:{a}|H7s", f"cross:{rf}|H7s", sn, MEAS_I[mname])
                xn = idelta("ispa", f"nest:{a}|H7s", f"nest:{rf}|H7s", sn, MEAS_I[mname])
                xc["verdict"], xn["verdict"] = iverdict(xc, fl), iverdict(xn, fl)
                row[mname] = {"cross": xc, "nested": xn, "floor": fl, "flip": xc["verdict"] != xn["verdict"]}
            r["Q"][f"{a}-{rf}"] = row
        for mname in ("M_MAV", "M_OOF4"):
            r_ = {}
            for part in ("cross", "nest"):
                nl, ni, hl = (cm("ispa", f"{part}:{t}", sn, MEAS_I[mname]) for t in ("L0x|noISPA", "IF3|noISPA", "L0x|H7s"))
                num, den = nl["point"] - ni["point"], nl["point"] - hl["point"]
                r_[part] = {"R": float(num / den), "numerator": float(num), "denominator": float(den),
                            "numerator_ci95": np.nanpercentile(nl["face"] - ni["face"], [2.5, 97.5]).round(3).tolist()}
            r["R"][mname] = r_
        for a, rf, main_m in SCAN:
            row = {"main": main_m}
            for m in MO:
                out = {p: tcon("oof", f"na:{p}:{a}|H7s", f"na:{p}:{rf}|H7s", sn, m) for p in ("cross", "nest")}
                row[m] = out | {"flip": out["cross"]["verdict"] != out["nest"]["verdict"]}
            r["scan"][f"{a}-{rf}"] = row
        fq = [k for k, row in r["Q"].items() if row[row["main"]]["flip"]]
        fs = [k for k, row in r["scan"].items() if row[row["main"]]["flip"]]
        rn = r["R"]["M_MAV"]["nest"]
        r["read"] = {"A1": not fq and not fs, "Q_flips_main": fq,
                     "Q_flips_all": [(k, m) for k, row in r["Q"].items() for m in MEAS_I if row[m]["flip"]],
                     "scan_flips_main": fs,
                     "scan_flips_all": [(k, m) for k, row in r["scan"].items() for m in MO if row[m]["flip"]],
                     "A3_R_holds": rn["R"] >= 0.5 and (rn["numerator_ci95"][0] > 0 or rn["numerator_ci95"][1] < 0)}
        res[sn] = r
    src = REF["nestarm"]
    if WIRE:
        o = res["old"]
        for k, row in o["Q"].items():
            for m in MEAS_I:
                for p in ("cross", "nested"):
                    wire(f"S2 Q {k} {m} {p}", row[m][p], src["Q"][k][m][p])
                wire(f"S2 Q {k} {m} floor", {"floor": row[m]["floor"]}, {"floor": src["Q"][k][m]["floor"]}, 1e-9)
        for m, x in o["R"].items():
            for p in ("cross", "nest"):
                wire(f"S2 R {m} {p}", x[p], src["R"][m][p])
        for k, row in o["scan"].items():
            for m in MO:
                for p in ("cross", "nest"):
                    wire(f"S2 scan {k} {m} {p}", row[m][p], src["scan"][k][m][p])
    if "big" in res and SETS["big"] == (REF["boot10k"]["N_BIG"], REF["boot10k"]["SEED_BIG"]):
        bi = REF["boot10k"]["ispa"]
        for k, row in res["big"]["Q"].items():
            for m in MEAS_I:
                if k in bi and m in bi[k]:
                    wire(f"S2 Q cross@10k vs BOOT10K {k} {m}", row[m]["cross"], bi[k][m]["big"])
        for m in ("M_MAV", "M_OOF4"):
            wire(f"S2 R cross@10k vs BOOT10K {m}", res["big"]["R"][m]["cross"], REF["boot10k"]["ispa_R"][m]["big"])
    big = res.get("big")
    for k, row in res["old"]["Q"].items():
        for m in MEAS_I:
            for p in ("cross", "nested"):
                record("S2", f"Q {row['question']} {k} {m}{'*' if m == row['main'] else ''} {p}", row[m][p],
                       big["Q"][k][m][p] if big else None, role="main_ref" if p == "cross" else "sensitivity")
    for m in ("M_MAV", "M_OOF4"):
        for p in ("cross", "nest"):
            f = lambda x: {"point": x["numerator"], "ci95": x["numerator_ci95"],
                           "excl0": bool(x["numerator_ci95"][0] > 0 or x["numerator_ci95"][1] < 0)}
            record("S2", f"R numerator {m} {p}", f(res["old"]["R"][m][p]), f(big["R"][m][p]) if big else None,
                   label_key="excl0", role="main_ref" if p == "cross" else "sensitivity")
    for k, row in res["old"]["scan"].items():
        for m in MO:
            for p in ("cross", "nest"):
                record("S2", f"scan {k} {m}{'*' if m == row['main'] else ''} {p}", row[m][p], big["scan"][k][m][p] if big else None,
                       role="main_ref" if p == "cross" else "sensitivity")
    return res


# ================================================================= S3 NESTFUSER-01
MO4 = ("OOF4", "M_MAV", "OOF4_ng", "OOF4_g")


def need_S3():
    return [("T", "oof", c, sn) for sn in settings() for c in ["nf:base", "base"] + [f"nf:{k}" for k in ARMS]
            + [f"fuser:{k}" for k in ARMS]]


def S3():
    res = {}
    for sn in settings():
        r = {"variants": {}}
        for k in ARMS:
            row = {"nested": {}, "cross": {}, "nested_minus_cross": {}}
            for m in MO4:
                pn, bn = tm("oof", f"nf:{k}", sn, m)
                pnb, bnb = tm("oof", "nf:base", sn, m)
                px, bx = tm("oof", f"fuser:{k}", sn, m)
                pxb, bxb = tm("oof", "base", sn, m)
                row["nested"][m] = summ(pn - pnb, bn - bnb)
                row["cross"][m] = summ(px - pxb, bx - bxb)
                row["nested_minus_cross"][m] = summ((pn - pnb) - (px - pxb), (bn - bnb) - (bx - bxb))
            r["variants"][k] = row
        ch = [(k, m, x["cross"][m]["verdict"], x["nested"][m]["verdict"]) for k, x in r["variants"].items() for m in MO
              if x["cross"][m]["verdict"] != x["nested"][m]["verdict"]]
        r["read"] = {"changed_labels": ch, "rule": "L1" if not ch else "L2",
                     "L3_F4_harm_nested": "harm" in [r["variants"]["F4"]["nested"][m]["verdict"] for m in MO]}
        res[sn] = r
    if WIRE:
        for k, row in res["old"]["variants"].items():
            for part in ("nested", "cross", "nested_minus_cross"):
                for m in MO4:
                    wire(f"S3 {k} {part} {m}", row[part][m], REF["nestfuser"]["variants"][k][part][m])
        wire("S3 read", {"rule": res["old"]["read"]["rule"]}, {"rule": REF["nestfuser"]["read"]["rule"]})
    big = res.get("big")
    for k, row in res["old"]["variants"].items():
        for part in ("nested", "cross"):
            for m in MO4:
                record("S3", f"{k} {part} {m}", row[part][m], big["variants"][k][part][m] if big else None,
                       role="sensitivity" if part == "nested" and m in MO else "main_ref" if part == "cross" else "descriptive")
    return res


# ================================================================= S4 CONDBASE-01 (trò chơi cũ)
CHANGED = [b for b in ALL_BITS if not any(b[i] for i in P_IDX) or not any(b[i] for i in I_IDX)]
assert len(CHANGED) == 19
oldc = lambda b: ("old:" + bstr(b)) if (b in CHANGED and sum(b)) else "C:" + bstr(b)
MEAS_SH = ("OOF4", "M_MAV", "G2", "NG2")


def need_S4():
    cols = {"base"} | {"C:" + bstr(b) for b in CHANGED} | {oldc(b) for b in CHANGED if sum(b)}
    cols |= {"C:" + bstr(bits_of(v)) for v in KEEP.values()} | {oldc(bits_of(v)) for v in KEEP.values()}
    return [("T", "oof", c, sn) for sn in settings() for c in sorted(cols)]


def S4():
    res = {}
    for sn in settings():
        r = {"old_vs_full": {}, "vs_full": {}, "K4_old": {}, "K4_C": {}}
        for k, gs in KEEP.items():
            b = bits_of(gs)
            r["old_vs_full"][k] = {m: tcon("oof", oldc(b), "base", sn, m) for m in MO}
            r["vs_full"][k] = {m: tcon("oof", "C:" + bstr(b), "base", sn, m) for m in MO}
        for g in ("LPCA", "ISPA"):
            b = bits_of([g])
            r["K4_old"][f"pair_minus_{g}"] = {m: tcon("oof", "C:1100000", oldc(b), sn, m) for m in MO}
            r["K4_C"][f"pair_minus_{g}"] = {m: tcon("oof", "C:1100000", "C:" + bstr(b), sn, m) for m in MO}
        r["labels_same"] = {f"{k} {m}": r["old_vs_full"][k][m]["verdict"] == r["vs_full"][k][m]["verdict"]
                            for k in KEEP for m in MO} | \
                           {f"K4 {k} {m}": r["K4_old"][k][m]["verdict"] == r["K4_C"][k][m]["verdict"]
                            for k in r["K4_old"] for m in MO}
        # φ^C − φ^old = Σ_{S∌g} w(|S|) [e(S∪g) − e(S)], e = v_C − v_old (khác 0 chỉ ở 19 tập con đổi và hằng số)
        nb = min(200, SETS[sn][0]) if sn == "old" else SETS[sn][0]
        sh = {}
        for m in MEAS_SH:
            cells = MEAS_O[m]

            def M(c):
                x = CACHE[("T", "oof", c, sn)]
                return float(np.mean([x[g][0] for g in cells])), np.nanmean(np.vstack([x[g][1][:nb] for g in cells]), axis=0)
            pe, be = M("C:0000000")
            e = {}
            for b in ALL_BITS:
                if sum(b) == 0:
                    e[b] = (0.0, np.zeros(nb))
                elif b in CHANGED:
                    pc, bc = M("C:" + bstr(b))
                    po, bo = M(oldc(b))
                    e[b] = (pe - 50 - pc + po, be - 50 - bc + bo)
                else:
                    e[b] = (pe - 50, be - 50)
            for i, g in enumerate(G7_EN):
                acc_p, acc_b = 0.0, np.zeros(nb)
                for b in ALL_BITS:
                    if b[i]:
                        continue
                    k = sum(b)
                    w = math.factorial(k) * math.factorial(6 - k) / math.factorial(7)
                    bi = tuple(1 if j == i else x for j, x in enumerate(b))
                    acc_p += w * (e[bi][0] - e[b][0])
                    acc_b = acc_b + w * (e[bi][1] - e[b][1])
                sh.setdefault(g, {})[m] = {"diff": acc_p, "diff_ci95": np.nanpercentile(acc_b, [2.5, 97.5]).round(3).tolist(),
                                           "excl0": bool(np.nanpercentile(acc_b, 97.5).round(3) < 0
                                                         or np.nanpercentile(acc_b, 2.5).round(3) > 0)}
        r["shapley_diff"] = sh
        r["shapley_n_draws"] = nb
        r["R5"] = [g for g in G7_EN if sh[g]["OOF4"]["diff"] <= -0.3 and sh[g]["OOF4"]["diff_ci95"][1] < 0]
        r["all_ci95_exclude_0"] = {m: all(sh[g][m]["excl0"] for g in G7_EN) for m in MEAS_SH}
        res[sn] = r
    if WIRE:
        cb, o = REF["condbase"], res["old"]
        for k in KEEP:
            kk, sub = (k.split(":") + [None])[:2] if k != "K3" else ("K3", None)
            s_old = cb[kk][sub]["old_vs_full"] if sub else cb["K3"]["old_vs_full"]
            s_c = cb[kk][sub]["vs_full"] if sub else cb["K3"]["vs_full"]
            for m in MO:
                wire(f"S4 old_vs_full {k} {m}", o["old_vs_full"][k][m], s_old[m])
                wire(f"S4 vs_full {k} {m}", o["vs_full"][k][m], s_c[m])
        for k in o["K4_old"]:
            for m in MO:
                wire(f"S4 K4 old {k} {m}", o["K4_old"][k][m], REF["keeponly_K4"][k][m])
                wire(f"S4 K4 C {k} {m}", o["K4_C"][k][m], cb["K4"][k][m])
        for g in G7_EN:
            for m in MEAS_SH:
                wire(f"S4 shapley diff {g} {m}", o["shapley_diff"][g][m], cb["B4_shapley"][g][m])
    big = res.get("big")
    for k in KEEP:
        for m in MO:
            record("S4", f"old_vs_full {k} {m}", res["old"]["old_vs_full"][k][m], big["old_vs_full"][k][m] if big else None)
            record("S4", f"vs_full (C) {k} {m}", res["old"]["vs_full"][k][m], big["vs_full"][k][m] if big else None,
                   role="main_ref")
    for k in res["old"]["K4_old"]:
        for m in MO:
            record("S4", f"K4 old {k} {m}", res["old"]["K4_old"][k][m], big["K4_old"][k][m] if big else None)
    for g in G7_EN:
        for m in MEAS_SH:
            f = lambda x: {"point": x["diff"], "ci95": x["diff_ci95"], "excl0": x["excl0"]}
            record("S4", f"shapley C−old {g} {m}", f(res["old"]["shapley_diff"][g][m]),
                   f(big["shapley_diff"][g][m]) if big else None, label_key="excl0",
                   role="sensitivity" if m in ("OOF4", "M_MAV") else "descriptive")
    return res


# ================================================================= S5 NESTSUB-01 (che đông cứng lồng)
NEST_FULL = "nest:1111111"
nest_drop = lambda i: "nest:" + bstr(rest_b(i))


def need_S5():
    return [("T", "oof", c, sn) for sn in settings()
            for c in [NEST_FULL] + [nest_drop(i) for i in range(N7)] + [f"frz:{g}" for g in G7_EN]]


def frozen_reading(fr, cp):
    return ("fuser recovers" if cp["delta"] >= MARGIN and cp["ci95"][0] > 0
            else "little use" if -MARGIN <= fr["ci90"][0] and fr["ci90"][1] <= MARGIN else "inconclusive")


def S5():
    res = {}
    for sn in settings():
        r = {}
        for i, g in enumerate(G7_EN):
            x = {}
            for m in MO:
                pf, bf = tm("oof", f"frz:{g}", sn, m)
                pn, bn = tm("oof", NEST_FULL, sn, m)
                pr, br = tm("oof", nest_drop(i), sn, m)
                fr = summ(pf - pn, bf - bn)
                cp = summ((pf - pn) - (pr - pn), (bf - bn) - (br - bn))
                x[m] = {"frozen": fr, "compensation": cp, "reading": frozen_reading(fr, cp)}
            r[g] = x
        res[sn] = r
    if WIRE:
        for g, x in res["old"].items():
            for m in MO:
                src = REF["nestsub"]["frozen"][g][m]
                wire(f"S5 {g} {m} frozen", x[m]["frozen"], src["frozen"])
                wire(f"S5 {g} {m} compensation", x[m]["compensation"], src["compensation"])
                wire(f"S5 {g} {m} reading", {"reading": x[m]["reading"]}, {"reading": src["reading"]})
    big = res.get("big")
    for g in G7_EN:
        for m in MO:
            o = res["old"][g][m]
            b = big[g][m] if big else None
            record("S5", f"frozen {g} {m}", o["frozen"], b["frozen"] if b else None)
            record("S5", f"compensation {g} {m}", o["compensation"], b["compensation"] if b else None)
            rd = lambda z: {"delta": z["compensation"]["delta"], "reading": z["reading"],
                            "ci95": z["compensation"]["ci95"], "ci90": z["frozen"]["ci90"]}
            record("S5", f"reading {g} {m}", rd(o), rd(b) if b else None, label_key="reading",
                   extra_crit=lambda z: {"comp_ci95_lo_above_0": z["ci95"][0]})
    return res


# ================================================================= S6 EXTSF-01 (chấm chính thức, EERPIN-01) + SFSUB-01
SF_CELLS = [("sf_en", "ng"), ("sf_en", "g")]
INDOMAIN = {"E1a": +1, "E1b": +1, "E2": +1, "E3": +1, "E4": -1, "E5": +1, "E6": -1, "E7": +1}
ECOLS = ["base|F1s", "base|H7s", "base|H6s", "base|H7s-lpca", "base|H7s-ca", "IF3|H6s", "L0x|H6s", "L0x|H7s", "IF3|H7s",
         "IF2|H7s", "IF0|H7s"]
DYAD_BITS = [FULL] + [rest_b(i) for i in range(N7)] + [alone_b(i) for i in range(N7)] + \
    [bits_of(g) for g in (["LPCA", "LPCA norms"], ["ISPA", "XALL", "T3", "CCA"], ["LPCA", "ISPA"], ["LPCA", "ISPA", "LPCA norms"],
                          ["LPCA", "ISPA", "T3"])]
RATIO_BITS = [EMPTY, FULL] + [alone_b(i) for i in range(N7)] + [rest_b(i) for i in range(N7)]
MAV_SOLO = sorted(set(tuple(c) for c in spec["ispa"]["measures"]["M_MAV"]))


def need_S6():
    t = []
    for sn in settings():
        t += [("C", "sf", c, cell, sn, ("face", "dyad")) for c in ECOLS for cell in SF_CELLS]
        t += [("C", "sf", "sub:" + bstr(b), cell, sn, ("face", "dyad") if b in DYAD_BITS else ("face",))
              for b in ALL_BITS for cell in SF_CELLS]
        t += [("C", "solo", c, cell, sn, ("face",)) for c in ("IF3|H6s", "L0x|H6s") for cell in MAV_SOLO]
    return t


def S6():
    SXT = CELL_TAB["sf"][0]
    ysf = SXT["label"].to_numpy(float)

    def pt_sf(c):
        s = SXT[c].to_numpy(float)
        return float(np.mean([estim.eer_w(s[draws("sf", "old")[cell]["m"]], ysf[draws("sf", "old")[cell]["m"]], None, METHOD)
                              for cell in SF_CELLS]))
    fl = lambda sys_, side: abs(pt_sf(f"{'L01' if side == 'rfx' else 'I01'}|{sys_}") - pt_sf(f"base|{sys_}"))
    floors = {"H6s": fl("H6s", "rfx"), "F1s": fl("F1s", "ca"), "H7s_rfx": fl("H7s", "rfx"), "H7s_ca": fl("H7s", "ca"),
              "H7s-lpca": fl("H7s-lpca", "rfx")}
    floors["H7s"] = max(floors["H7s_rfx"], floors["H7s_ca"])
    E = {"E1a": ("base|F1s", "base|H7s", max(floors["F1s"], floors["H7s"])),
         "E1b": ("base|H6s", "base|H7s", max(floors["H6s"], floors["H7s"])),
         "E2": ("base|H7s-lpca", "base|H7s", max(floors["H7s-lpca"], floors["H7s_rfx"])),
         "E3": ("base|H7s-ca", "base|H7s", floors["H7s_ca"]),
         "E4": ("IF3|H6s", "L0x|H6s", floors["H6s"]),
         "E5": ("IF3|H6s", "L0x|H7s", max(floors["H6s"], floors["H7s"])),
         "E6": ("IF3|H7s", "L0x|H7s", floors["H7s_rfx"]),
         "E7": ("IF2|H7s", "IF0|H7s", floors["H7s_ca"])}
    res = {"floors": floors}
    for sn in settings():
        r = {"E": {}}
        for k, (a, b, f) in E.items():
            x = idelta("sf", a, b, sn, SF_CELLS, mde=True)
            v = iverdict(x, f)
            label = ("tái lập" if np.sign(x["delta"]) == INDOMAIN[k] else "trái chiều") if v == "có tác động" else \
                "tương đương" if v.startswith("không tác động") else "chưa kết luận"
            x.update(verdict=v, label=label, floor=f)
            r["E"][k] = x
        A, B = cm("sf", "IF3|H6s", sn, SF_CELLS), cm("sf", "L0x|H6s", sn, SF_CELLS)
        a, b = cm("solo", "IF3|H6s", sn, MAV_SOLO), cm("solo", "L0x|H6s", sn, MAV_SOLO)
        d_mav = float(a["point"] - b["point"])
        diff = (A["face"] - B["face"]) - (a["face"] - b["face"])
        ci = np.nanpercentile(diff, [2.5, 97.5]).round(3).tolist()
        e4 = r["E"]["E4"]
        hs = "bị bác" if e4["label"] == "tái lập" else "được ủng hộ" if e4["delta"] >= -0.3 and ci[0] > 0 else "chưa kết luận"
        r["H_src"] = {"d_sf": e4["delta"], "d_mav_solo": d_mav, "diff": e4["delta"] - d_mav, "diff_ci95": ci, "ket_luan": hs}
        r["sfsub"] = sfsub(sn)
        res[sn] = r
    if WIRE:
        src = REF["extsf"]
        wire("S6 floors", floors, src["floors"], 1e-9)
        for k, x in res["old"]["E"].items():
            wire(f"S6 {k}", x, {kk: src["E"][k][kk] for kk in ("delta", "clean", "ci95", "ci90", "ci95_dyad", "mde", "verdict", "label")})
        wire("S6 H_src", res["old"]["H_src"], src["H_src"])
        ss, o = REF["sfsub"], res["old"]["sfsub"]
        for g, x in o["groups"].items():
            for kk in ("alone", "shapley", "loo", "keep"):
                wire(f"S6 SFSUB {g} {kk}", x[kk], ss["groups"][g][kk])
        for kk, x in o["sums"].items():
            wire(f"S6 SFSUB sums {kk}", x, ss["sums"][kk])
        for kk, x in o["keep"].items():
            wire(f"S6 SFSUB keep {kk}", x, ss["keep"][kk])
        for kk, x in o["interactions"].items():
            wire(f"S6 SFSUB interaction {kk}", x, ss["interactions"][kk])
        wire("S6 SFSUB read", {k: str(v) for k, v in o["read"].items()}, {k: str(v) for k, v in ss["read"].items()})
    big = res.get("big")
    for k in E:
        record("S6", f"{k} M_SF", res["old"]["E"][k], big["E"][k] if big else None, label_key="label")
    f = lambda h: {"delta": h["diff"], "ci95": h["diff_ci95"], "ket_luan": h["ket_luan"]}
    record("S6", "H_src", f(res["old"]["H_src"]), f(big["H_src"]) if big else None, label_key="ket_luan")
    o, b = res["old"]["sfsub"], (big["sfsub"] if big else None)
    for g in G7_EN:
        for kk in ("alone", "shapley", "loo", "keep"):
            record("S6", f"SFSUB {g} {kk}", o["groups"][g][kk], b["groups"][g][kk] if b else None)
    for kk in o["keep"]:
        record("S6", f"SFSUB keep {kk}", o["keep"][kk], b["keep"][kk] if b else None)
    for kk in o["interactions"]:
        record("S6", f"SFSUB interaction {kk}", o["interactions"][kk], b["interactions"][kk] if b else None, label_key="label")
    for kk in o["sums"]:
        record("S6", f"SFSUB sum {kk}", o["sums"][kk], b["sums"][kk] if b else None, label_key="none")
    rd = lambda z: {"point": 0, "read": json.dumps(z["read"], ensure_ascii=False)}
    record("S6", "SFSUB read S1–S3", rd(o), rd(b) if b else None, label_key="read")
    return res


def sfsub(sn, dname="sf"):
    """Nguyên phép tính của SFSUB-01 (bộ rút theo ô của EXTSF-01 trên bảng SF)."""
    memo = {}

    def Mv(bits, kind="face"):
        k = (bits, kind)
        if k not in memo:
            x = cm(dname, "sub:" + bstr(bits), sn, SF_CELLS, ("point", kind))
            memo[k] = (float(x["point"]), x[kind])
        return memo[k]

    def contrast(a, r, dyad=False):
        x = summ(Mv(a)[0] - Mv(r)[0], Mv(a)[1] - Mv(r)[1])
        if dyad:
            x["ci95_dyad"] = np.nanpercentile(Mv(a, "dyad")[1] - Mv(r, "dyad")[1], [2.5, 97.5]).round(3).tolist()
        return x

    vpt = {b: Mv(EMPTY)[0] - Mv(b)[0] for b in ALL_BITS}
    vbt = {b: Mv(EMPTY)[1] - Mv(b)[1] for b in ALL_BITS}
    res = {"groups": {}, "keep": {}, "interactions": {}}
    for g in range(N7):
        pt, bt = 0.0, 0.0
        for b in ALL_BITS:
            if b[g]:
                continue
            k = sum(b)
            w = math.factorial(k) * math.factorial(N7 - k - 1) / math.factorial(N7)
            bg = tuple(1 if i == g else b[i] for i in range(N7))
            pt += w * (vpt[bg] - vpt[b])
            bt = bt + w * (vbt[bg] - vbt[b])
        res["groups"][G7_EN[g]] = {"alone": summ(vpt[alone_b(g)], vbt[alone_b(g)]), "shapley": summ(pt, bt),
                                   "loo": contrast(rest_b(g), FULL, dyad=True), "keep": contrast(alone_b(g), FULL, dyad=True)}
    sums = {"alone": (sum(vpt[alone_b(g)] for g in range(N7)), sum(vbt[alone_b(g)] for g in range(N7))),
            "shapley": (vpt[FULL], vbt[FULL]),
            "loo": (sum(vpt[FULL] - vpt[rest_b(g)] for g in range(N7)), sum(vbt[FULL] - vbt[rest_b(g)] for g in range(N7)))}
    res["sums"] = {k: {"point": float(p), "ci95": np.nanpercentile(b, [2.5, 97.5]).round(3).tolist()} for k, (p, b) in sums.items()}
    for k in ("alone", "loo"):
        ratio_b = sums[k][1] / sums["shapley"][1]
        res["sums"][f"ratio_{k}"] = {"point": float(sums[k][0] / sums["shapley"][0]),
                                     "ci95": np.nanpercentile(ratio_b, [2.5, 97.5]).round(3).tolist()}
    K = {"LPCA family": ["LPCA", "LPCA norms"], "identity family": ["ISPA", "XALL", "T3", "CCA"],
         "two cosines": ["LPCA", "ISPA"], "J2 (two cosines + LPCA norms)": ["LPCA", "ISPA", "LPCA norms"]}
    for name, gs in K.items():
        res["keep"][name] = contrast(bits_of(gs), FULL, dyad=True)
    res["keep"]["J1 removal (XALL, CCA, age, norms)"] = contrast(bits_of(["LPCA", "ISPA", "T3"]), FULL, dyad=True)
    res["keep"]["add ISPA to LPCA"] = contrast(bits_of(["LPCA", "ISPA"]), bits_of(["LPCA"]), dyad=True)
    res["keep"]["add LPCA to ISPA"] = contrast(bits_of(["LPCA", "ISPA"]), bits_of(["ISPA"]), dyad=True)
    res["keep"]["conditions-only fuser"] = contrast(EMPTY, FULL)
    lab = {"harm": "complementary", "help": "redundant", "equiv": "equivalent", "inconcl": "inconclusive"}
    for i, j in itertools.combinations(range(N7), 2):
        pt, bt = 0.0, 0.0
        for b in ALL_BITS:
            if b[i] or b[j]:
                continue
            k = sum(b)
            w = math.factorial(k) * math.factorial(N7 - k - 2) / math.factorial(N7 - 1)
            bi = tuple(1 if q == i else b[q] for q in range(N7))
            bj = tuple(1 if q == j else b[q] for q in range(N7))
            bij = tuple(1 if q in (i, j) else b[q] for q in range(N7))
            pt += w * (vpt[bij] - vpt[bi] - vpt[bj] + vpt[b])
            bt = bt + w * (vbt[bij] - vbt[bi] - vbt[bj] + vbt[b])
        x = summ(pt, bt)
        x["label"] = lab[x["verdict"]]
        res["interactions"][f"{G7_EN[i]} x {G7_EN[j]}"] = x
    li = res["interactions"]["LPCA x ISPA"]
    res["read"] = {"S1_pattern_recurs": res["sums"]["ratio_alone"]["point"] > 1 > res["sums"]["ratio_loo"]["point"],
                   "S2_LPCA_ISPA": li["label"], "S3_two_cosines": res["keep"]["two cosines"]["verdict"],
                   "n_redundant": int(sum(v["label"] == "redundant" for v in res["interactions"].values())),
                   "n_complementary": int(sum(v["label"] == "complementary" for v in res["interactions"].values()))}
    return res


# ================================================================= D: hiệu SF − OOF của hai tỉ số (mới, README §2)
def need_D():
    t = [("C", "sf", "sub:" + bstr(b), cell, "sf2", ("face",)) for b in RATIO_BITS for cell in SF_CELLS]
    t += [("T", "oof", "C:" + bstr(b), "big") for b in RATIO_BITS]
    return t


def ratios(M):
    """M(bits) → (điểm, vectơ); trả về {ratio_alone, ratio_loo}: (điểm, vectơ). Tổng Shapley = v(đủ) (hiệu quả)."""
    pe, be = M(EMPTY)
    pf, bf = M(FULL)
    sh = (pe - pf, be - bf)
    al = (sum(pe - M(alone_b(i))[0] for i in range(N7)), sum(be - M(alone_b(i))[1] for i in range(N7)))
    lo = (sum(M(rest_b(i))[0] - pf for i in range(N7)), sum(M(rest_b(i))[1] - bf for i in range(N7)))
    return {"ratio_alone": (al[0] / sh[0], al[1] / sh[1]), "ratio_loo": (lo[0] / sh[0], lo[1] / sh[1])}


def D():
    def Msf(b):
        x = cm("sf", "sub:" + bstr(b), "sf2", SF_CELLS, ("point", "face"))
        return float(x["point"]), x["face"]
    sf = ratios(Msf)
    oo = ratios(lambda b: tm("oof", "C:" + bstr(b), "big", "OOF4"))
    nested = REF["nestsub"]["sums"]["nested"]["OOF4"]
    nk = {"ratio_alone": "ratio_alone_shapley", "ratio_loo": "ratio_loo_shapley"}
    res = {}
    for k in ("ratio_alone", "ratio_loo"):
        d = sf[k][1] - oo[k][1]
        ci = np.nanpercentile(d, [2.5, 97.5]).round(3).tolist()
        pt = sf[k][0] - oo[k][0]
        excl = ci[0] > 0 or ci[1] < 0
        stronger = (pt > 0) if k == "ratio_alone" else (pt < 0)      # xa 1 hơn = bất đồng ba cách nhìn mạnh hơn
        res[k] = {"sf": {"point": sf[k][0], "ci95": np.nanpercentile(sf[k][1], [2.5, 97.5]).round(3).tolist(), "seed": 2},
                  "oof_cross": {"point": oo[k][0], "ci95": np.nanpercentile(oo[k][1], [2.5, 97.5]).round(3).tolist(),
                                "seed": SETS["big"][1]},
                  "diff": pt, "diff_ci95": ci,
                  "reading": ("stronger on SF" if stronger else "weaker on SF") if excl else "not detectably different",
                  "oof_nested_point": nested[nk[k]], "diff_vs_nested_point": sf[k][0] - nested[nk[k]]}
    s_src, c_src = REF["sfsub"]["sums"], REF["condbase"]["B3_sums"]["OOF4"]
    wire("D SF point = SFSUB", {k: res[k]["sf"]["point"] for k in res}, {k: s_src[k]["point"] for k in res}, 1e-9)
    wire("D OOF point = CONDBASE", {k: res[k]["oof_cross"]["point"] for k in res},
         {"ratio_alone": c_src["ratio_alone_shapley"], "ratio_loo": c_src["ratio_loo_shapley"]}, 1e-9)
    return res


# ================================================================= chạy
NEED = {"S1": need_S1, "S2": need_S2, "S3": need_S3, "S4": need_S4, "S5": need_S5, "S6": need_S6, "D": need_D}
FUN = {"S1": S1, "S2": S2, "S3": S3, "S4": S4, "S5": S5, "S6": S6, "D": D}
ORDER = [k for k in ("S1", "S2", "S3", "S4", "S5", "S6", "D") if k in ONLY]
print(f"[cell] cài đặt {SETS}; phân tích {ORDER}; nối dây {'có' if WIRE else 'không'} ({time.time() - T0:.0f} s)", flush=True)
tasks = []
for k in ORDER:
    tasks += NEED[k]()
print("[cell] tính EER theo lần rút", flush=True)
run_tasks(tasks)
RES = {}
for k in ORDER:
    print(f"[cell] đọc {k} ({time.time() - T0:.0f} s)", flush=True)
    RES[k] = FUN[k]()

bad = [w for w in WIRING if w["bad"]]
sens = [q for q in QUANT if q["role"] == "sensitivity" and "changed" in q]
changed = [q for q in sens if q["changed"]]
out = {"settings": SETS, "only": ORDER, "wiring": {"n": len(WIRING), "n_cmp": sum(w["ncmp"] for w in WIRING), "n_bad": len(bad), "bad": bad,
                                                     "groups": [[w["name"], w["ncmp"]] for w in WIRING]},
       "summary": {"n_sensitivity_labels": len(sens), "n_changed": len(changed),
                   "changed": [{"id": f"{q['analysis']} {q['id']}", "k1": q["k1"], "k10": q["k10"], "dist_1k": q.get("dist_1k")}
                               for q in changed],
                   "per_analysis": {a: {"n": sum(q["analysis"] == a for q in sens),
                                        "changed": sum(q["analysis"] == a for q in changed)} for a in ORDER}},
       "results": RES, "quantities": QUANT, "seconds": time.time() - T0}
json.dump(out, open(OUT / "sens10k.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

L = [f"SENS10K-01 ({time.strftime('%d/%m %H:%M')}): cài đặt {SETS}; phân tích {ORDER}",
     f"kiểm nối dây: {len(WIRING)} nhóm so, lệch {len(bad)}"]
for w in bad[:40]:
    L.append(f"   LỆCH {w['name']}: {w['bad'][:3]}")
for a in ORDER:
    ns_ = sum(q["analysis"] == a for q in sens)
    L.append(f"{a}: {ns_} nhãn độ nhạy so được, đổi {sum(q['analysis'] == a for q in changed)}")
for q in changed:
    L.append(f"   ĐỔI {q['analysis']} {q['id']}: {q['k1']} → {q['k10']} | cách ngưỡng ở 1 000: {q.get('dist_1k')}")
for a in ORDER:
    r = RES[a]
    for sn in ("old", "big"):
        if not isinstance(r, dict) or sn not in r:
            continue
        x = r[sn]
        if a == "S1":
            L.append(f"S1 [{sn}] đổi nhãn VAL4-dup {x['flips']['valdup']} | OOF-clean {x['flips']['oofclean']} → luật {x['rule']}")
        elif a == "S2":
            L.append(f"S2 [{sn}] {x['read']}")
        elif a == "S3":
            L.append(f"S3 [{sn}] {x['read']}")
        elif a == "S4":
            L.append(f"S4 [{sn}] nhãn cũ = nhãn C: {all(x['labels_same'].values())} "
                     f"({[k for k, v in x['labels_same'].items() if not v]}); R5 {x['R5']}; mọi CI95 loại 0 {x['all_ci95_exclude_0']}")
        elif a == "S5":
            L.append(f"S5 [{sn}] " + "; ".join(f"{g} {m} {x[g][m]['reading']}" for g in G7_EN for m in MO))
        elif a == "S6":
            L.append(f"S6 [{sn}] " + "; ".join(f"{k} {v['delta']:+.2f} {v['ci95']} {v['label']}" for k, v in x["E"].items())
                     + f" | H_src {x['H_src']['diff']:+.2f} {x['H_src']['diff_ci95']} {x['H_src']['ket_luan']}"
                     + f" | SFSUB {x['sfsub']['read']} tỉ số {x['sfsub']['sums']['ratio_alone']} {x['sfsub']['sums']['ratio_loo']}")
    if a == "D":
        for k, v in r.items():
            L.append(f"D {k}: SF {v['sf']['point']:.3f} {v['sf']['ci95']} − OOF {v['oof_cross']['point']:.3f} "
                     f"{v['oof_cross']['ci95']} = {v['diff']:+.3f} CI95 {v['diff_ci95']} → {v['reading']} "
                     f"(so lồng chính {v['oof_nested_point']:.3f}: {v['diff_vs_nested_point']:+.3f}, chỉ điểm)")
L.append(f"xong ({time.time() - T0:.0f} s)")
txt = "\n".join(L)
(OUT / "report.txt").write_text(txt + "\n", encoding="utf-8")
print(txt, flush=True)
