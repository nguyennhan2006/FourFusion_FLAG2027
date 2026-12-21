"""NESTARM-01: bộ trộn lồng hoàn toàn cho các so sánh công thức then chốt (luật: README.md, ghi 08/12 trước khi chạy).

    python Experiment/NESTARM-01/run.py check   # máy, vài phút: hệ học chéo của 11 nhánh dựng lại trùng số của bài
    python Experiment/NESTARM-01/run.py score   # sau khi tải 55 lượt <gốc>n<k>: hệ lồng, nhãn lồng so với học chéo

Bộ trộn lồng của fold k học trên ô tiếng Anh của bảng OOF trong: họ của nhánh lấy lượt lồng <gốc>n<k>, hai họ kia lấy
NL{k} / NI{k} / NX{k} của NESTSTACK-01; chấm hàng fold k của bảng OOF học chéo của nhánh (điểm luồng giữ nguyên).
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "Experiment"
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

METHOD = "official"
BASES = {"IF0": "21", "IF2": "21", "IF1": "21", "IF4a": "21", "IF4b": "21", "I20": "21", "I33": "21",
         "L0x": "20", "IF3": "20", "L30": "20", "L32": "20"}
HEAD = {"21": "ca", "20": "rfx"}
QCON = [("IF2", "IF0", "M_MAV", "Q1"), ("IF1", "IF0", "M_MAV", "Q2"), ("IF3", "L0x", "M_MAV", "Q3"),
        ("IF4a", "IF0", "M_HI", "Q4"), ("IF4b", "IF0", "M_HI", "Q4'")]
SCAN = [("L30", "L00", "OOF4"), ("L32", "L00", "OOF4"), ("I20", "I00", "M_MAV"), ("I33", "I00", "M_MAV")]


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup():
    S = load_mod("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    S.ensure_root()
    ns = S.load_nb32()
    NS = load_mod("neststack", EXP / "NESTSTACK-01/run.py")
    return S, ns, NS


def arm_folder(S, tag, head):
    """Như S.arm_folder nhưng bỏ các lượt chạy lại của EXTSF-01 (slug `-r01-sf-`, thêm hàng SpeakingFaces, 05/12): số của bài
    dựng trên output gốc (vd IF2: <account>__flag-2027-ifac-if2); `sorted()[-1]` của S.arm_folder chọn nhầm lượt sf."""
    hits = sorted(S.OUTPUTS.glob(f"*/abl_{tag}/streams_{head}_oof.csv"))
    hits = [h for h in hits if (h.parent / f"streams_{head}_dev.csv").exists() and "smoke" not in h.parent.parent.name
            and "-r01-sf-" not in h.parent.parent.name]
    return hits[-1].parent if hits else None


def cross_tables(S, ns, tag):
    nb = BASES.get(tag, "21" if tag.startswith("I") else "20")
    fo = dict(ns["base_folders"])
    if tag not in ("I00", "L00"):
        fo[HEAD[nb]] = arm_folder(S, tag, HEAD[nb])
        assert fo[HEAD[nb]] is not None, f"thiếu output học chéo của {tag}"
    o, d = ns["merged"](fo, "oof"), ns["merged"](fo, "dev")
    assert (o["key"].to_numpy() == ns["oof"]["key"].to_numpy()).all(), tag
    return o, d


def streams(ns):
    H7S = [s for s in ns["ALL_STREAMS"] if s not in ns["GROUPS"]["ImageBind"]]
    return H7S, [s for s in H7S if s != "ca"]


def check():
    t0 = time.time()
    S, ns, NS = setup()
    H7S, NOISPA = streams(ns)
    SI = pd.read_parquet(EXP / "ISPA-FACTOR-01/out/score_systems.parquet")
    RO = pd.read_parquet(ROOT / "docs/he_thong/r01_dev/oof_scores.parquet")
    worst = {}
    for tag, nb in BASES.items():
        o, d = cross_tables(S, ns, tag)
        h = ns["system"](o, d, H7S)["H7"][0]
        ref = SI[f"{tag}|H7s"] if f"{tag}|H7s" in SI.columns else RO[f"{tag}|H7s"]
        worst[tag] = float(np.abs(h - ref.to_numpy(float)).max())
        if nb == "20" and f"{tag}|noISPA" in SI.columns:
            worst[tag + "|noISPA"] = float(np.abs(ns["system"](o, d, NOISPA)["H7"][0] - SI[f"{tag}|noISPA"].to_numpy(float)).max())
        print(f"  {tag}: {worst[tag]:.1e} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(exist_ok=True)
    json.dump(worst, open(OUT / "check.json", "w"), indent=1)
    assert max(worst.values()) <= 1e-9, worst
    print("kiểm học chéo: đạt", flush=True)


def score():
    t0 = time.time()
    S, ns, NS = setup()
    H7S, NOISPA = streams(ns)
    oof = ns["oof"]
    folds = sorted(oof["fold"].unique())

    def inner_folders(tag, k):
        fo = {"rfx": arm_folder(S, f"NL{k}", "rfx"), "ca": arm_folder(S, f"NI{k}", "ca"), "f1": arm_folder(S, f"NX{k}", "f1")}
        if tag not in ("I00", "L00"):
            h = HEAD[BASES[tag]]
            fo[h] = arm_folder(S, f"{tag}n{k}", h)
        miss = [x for x, p in fo.items() if p is None]
        assert not miss, f"{tag} fold {k}: thiếu output lồng {miss}"
        return fo

    NEST, CROSS = {}, {}
    for tag in list(BASES) + ["L00"]:
        o, d = cross_tables(S, ns, tag)
        cols = [("H7s", H7S)] + ([("noISPA", NOISPA)] if tag in ("L0x", "IF3") else [])
        for name, st in cols:
            CROSS[f"{tag}|{name}"] = ns["system"](o, d, st)["H7"][0]
            s = np.full(len(oof), np.nan)
            for k in folds:
                inner = ns["merged"](inner_folders(tag, k), "oof")
                assert set(inner["fold"].unique()) == set(folds) - {k}, (tag, k)
                held = (o["fold"] == k).to_numpy()
                s[held] = NS.fuse(ns, inner, o[held], st)
            NEST[f"{tag}|{name}"] = s
        print(f"  {tag}: lồng xong ({time.time() - t0:.0f} s)", flush=True)
    NN = pd.read_parquet(EXP / "NESTSTACK-01/out/nested_oof.parquet")
    chk_ref = float(np.abs(NEST["L00|H7s"] - NN["S1111111"].to_numpy(float)).max())
    print(f"kiểm: L00 lồng dựng lại so với NESTSTACK-01: {chk_ref:.1e}", flush=True)
    assert chk_ref <= 1e-9, chk_ref
    NEST["I00|H7s"] = NEST["L00|H7s"]          # cùng hệ gốc (NL / NI / NX)
    CROSS["I00|H7s"] = CROSS["L00|H7s"]
    OUT.mkdir(exist_ok=True)
    pd.DataFrame({"key": oof["key"].to_numpy()} | {f"nest:{k}": v for k, v in NEST.items()}
                 | {f"cross:{k}": v for k, v in CROSS.items()}).to_parquet(OUT / "nestarm_oof.parquet", index=False)

    # ---- bảng Q: bộ rút riêng theo ô như EERPIN-01 / ISPA-FACTOR-01 (seed 0, 1 000 lần; dyadic; bỏ người cờ) ----
    SI = pd.read_parquet(EXP / "ISPA-FACTOR-01/out/score_systems.parquet")
    assert (SI["key"].to_numpy() == oof["key"].to_numpy()).all()
    hit = set(json.load(open(EXP / "ISPA-FACTOR-01/out/aux_exclude.json", encoding="utf-8"))["labelled_hit"])
    rng = np.random.default_rng(S.SEED)
    B = {}
    for c, p in S.CELLS:
        m = ((SI["cell"] == c) & (SI["protocol"] == p)).to_numpy()
        fp, vp = SI.loc[m, "face_person"].to_numpy(), SI.loc[m, "voice_person"].to_numpy()
        P = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(range(len(P)), index=P)
        Fp = np.unique(fp)
        fx = pd.Series(range(len(Fp)), index=Fp)[fp].to_numpy()
        face = rng.multinomial(len(Fp), np.full(len(Fp), 1 / len(Fp)), size=S.N_BOOT)[:, fx].astype(float)
        d1 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=S.N_BOOT)
        d2 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=S.N_BOOT)
        clean = ~(np.isin(fp, list(hit)) | np.isin(vp, list(hit)))
        B[(c, p)] = dict(m=m, y=SI.loc[m, "label"].to_numpy(float), face=face,
                         dyad=(d1[:, ix[fp].to_numpy()] * d2[:, ix[vp].to_numpy()]).astype(float), clean=clean)
    COLS = {f"cross:{k}": v for k, v in CROSS.items()} | {f"nest:{k}": v for k, v in NEST.items()}
    for t in ("I01", "I00", "L01", "L00"):
        COLS[f"si:{t}"] = SI[f"{t}|H7s"].to_numpy(float)
    cm = {}

    def cell_eers(cn, c, p):
        k = (cn, c, p)
        if k not in cm:
            bb, s = B[(c, p)], COLS[cn][B[(c, p)]["m"]]
            cm[k] = dict(point=estim.eer_w(s, bb["y"], None, METHOD),
                         clean=estim.eer_w(s[bb["clean"]], bb["y"][bb["clean"]], None, METHOD),
                         face=estim.eer_w(s, bb["y"], bb["face"], METHOD), dyad=estim.eer_w(s, bb["y"], bb["dyad"], METHOD))
        return cm[k]

    def measure(cn, mname):
        parts = [cell_eers(cn, c, p) for c, p in S.MEASURES[mname]]
        return {k: np.mean([x[k] for x in parts], axis=0) for k in ("point", "clean", "face", "dyad")}

    def delta(a, r, mname):
        A, R = measure(a, mname), measure(r, mname)
        d = {k: A[k] - R[k] for k in A}
        return {"delta": float(d["point"]), "clean": float(d["clean"]),
                "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
                "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
                "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist()}

    def floor(nb, mname):
        a, r = ("si:I01", "si:I00") if nb == "21" else ("si:L01", "si:L00")
        return abs(delta(a, r, mname)["delta"])

    def verdict(x, fl):
        lo, hi = x["ci95"]
        dlo, dhi = x["ci95_dyad"]
        big = abs(x["delta"]) >= max(S.MARGIN, 2 * fl) and (lo > 0 or hi < 0)
        if big and (dlo > 0 or dhi < 0) and np.sign(x["clean"]) == np.sign(x["delta"]):
            return "có tác động"
        if big:
            return "chưa kết luận (nhạy với cách rút / người trùng)"
        if -S.MARGIN <= x["ci90"][0] and x["ci90"][1] <= S.MARGIN:
            return "không tác động (tương đương ±0.3)"
        return "chưa kết luận"

    ep = json.load(open(EXP / "EERPIN-01/out/eerpin.json", encoding="utf-8"))
    src = {f"{c['arm']}-{c['ref']}": c for c in ep["ispa_factor"]["official"]["contrasts"]}
    res = {"method": METHOD, "check_ref": chk_ref, "Q": {}, "scan": {}, "wiring_fail": []}
    for a, r, main_m, q in QCON:
        row = {"question": q, "main": main_m}
        for mname in S.MEASURES:
            fl = floor(BASES[a], mname)
            xc, xn = delta(f"cross:{a}|H7s", f"cross:{r}|H7s", mname), delta(f"nest:{a}|H7s", f"nest:{r}|H7s", mname)
            xc["verdict"], xn["verdict"] = verdict(xc, fl), verdict(xn, fl)
            sv = src[f"{a}-{r}"]["H7s"][mname]
            if abs(xc["delta"] - sv["delta"]) > 1e-6 or xc["verdict"] != sv["verdict"]:
                res["wiring_fail"].append((q, mname, xc["delta"], sv["delta"], xc["verdict"], sv["verdict"]))
            row[mname] = {"cross": xc, "nested": xn, "floor": fl, "flip": xc["verdict"] != xn["verdict"]}
        res["Q"][f"{a}-{r}"] = row
    res["R"] = {}
    for mname in ("M_MAV", "M_OOF4"):
        r_ = {}
        for part in ("cross", "nest"):
            nl, ni, hl = (measure(f"{part}:{t}", mname) for t in ("L0x|noISPA", "IF3|noISPA", "L0x|H7s"))
            num, den = nl["point"] - ni["point"], nl["point"] - hl["point"]
            r_[part] = {"R": float(num / den), "numerator": float(num), "denominator": float(den),
                        "numerator_ci95": np.nanpercentile(nl["face"] - ni["face"], [2.5, 97.5]).round(3).tolist()}
        r_["src"] = ep["ispa_factor"]["official"]["checks"].get(f"R_{mname}")
        res["R"][mname] = r_

    # ---- bốn nhánh quét: bộ rút theo người mặt của notebook 32 (như compute.py) ----
    boot = ns["boot_oof"]
    rs = json.load(open(ROOT / "paper/p2_analysis/out/results.json", encoding="utf-8"))
    memo = {}

    def st(cn):
        if cn not in memo:
            memo[cn] = (estim.boot_eers(boot, COLS[cn], METHOD, unit=True).iloc[0], estim.boot_eers(boot, COLS[cn], METHOD))
        return memo[cn]

    for a, r, main_m in SCAN:
        row = {"main": main_m}
        for m in ("OOF4", "M_MAV"):
            out = {}
            for part in ("cross", "nest"):
                A, R = st(f"{part}:{a}|H7s"), st(f"{part}:{r}|H7s")
                out[part] = estim.summarize(A[0][m] - R[0][m], (A[1][m] - R[1][m]).to_numpy())
            sv = rs["arms"][a][m]
            if abs(out["cross"]["delta"] - sv["delta"]) > 1e-6 or out["cross"]["verdict"] != sv["verdict"]:
                res["wiring_fail"].append((a, m, out["cross"]["delta"], sv["delta"], out["cross"]["verdict"], sv["verdict"]))
            row[m] = out | {"flip": out["cross"]["verdict"] != out["nest"]["verdict"]}
        res["scan"][f"{a}-{r}"] = row
    # mô tả: tỉ số r_a lồng (Δ_str không đổi)
    hl = pd.read_csv(EXP / "ABL-01/head_level.csv")
    main_stream = {"L": "logit", "I": "ca"}
    res["ratio"] = {}
    for a, r, main_m in SCAN:
        x = hl[(hl["tag"] == a) & (hl["stream"] == main_stream[a[0]])]
        if len(x) and np.isfinite(x["dOOF4"].iloc[0]):
            dstr = float(x["dOOF4"].iloc[0])
            res["ratio"][a] = {"d_str": dstr, "cross": res["scan"][f"{a}-{r}"]["OOF4"]["cross"]["delta"] / dstr,
                               "nest": res["scan"][f"{a}-{r}"]["OOF4"]["nest"]["delta"] / dstr}

    flipsQ = [(k, m) for k, row in res["Q"].items() for m in S.MEASURES if row[m]["flip"]]
    flipsQmain = [k for k, row in res["Q"].items() if row[row["main"]]["flip"]]
    flipsS = [(k, m) for k, row in res["scan"].items() for m in ("OOF4", "M_MAV") if row[m]["flip"]]
    flipsSmain = [k for k, row in res["scan"].items() if row[row["main"]]["flip"]]
    rn = res["R"]["M_MAV"]["nest"]
    res["read"] = {"A1": not flipsQmain and not flipsSmain, "Q_flips_main": flipsQmain, "Q_flips_all": flipsQ,
                   "scan_flips_main": flipsSmain, "scan_flips_all": flipsS,
                   "A3_R_holds": rn["R"] >= 0.5 and (rn["numerator_ci95"][0] > 0 or rn["numerator_ci95"][1] < 0)}
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    L = [f"NESTARM-01 ({time.strftime('%d/%m %H:%M')}), ước lượng {METHOD}; kiểm L00 lồng {chk_ref:.1e}; nối dây trượt {res['wiring_fail']}"]
    for k, row in res["Q"].items():
        for m in S.MEASURES:
            x = row[m]
            L.append(f"{row['question']:4s} {k:10s} {m:6s}{'*' if m == row['main'] else ' '} chéo {x['cross']['delta']:+.2f} "
                     f"{x['cross']['ci95']} dy {x['cross']['ci95_dyad']} {x['cross']['verdict']} | lồng {x['nested']['delta']:+.2f} "
                     f"{x['nested']['ci95']} dy {x['nested']['ci95_dyad']} {x['nested']['verdict']}")
    for m, r_ in res["R"].items():
        L.append(f"R {m}: chéo {r_['cross']['R']:.2f} (tử {r_['cross']['numerator']:+.2f} {r_['cross']['numerator_ci95']}) | lồng "
                 f"{r_['nest']['R']:.2f} (tử {r_['nest']['numerator']:+.2f} {r_['nest']['numerator_ci95']})")
    for k, row in res["scan"].items():
        for m in ("OOF4", "M_MAV"):
            x = row[m]
            L.append(f"quét {k:9s} {m:5s}{'*' if m == row['main'] else ' '} chéo {x['cross']['delta']:+.2f} {x['cross']['ci95']} "
                     f"{x['cross']['verdict']} | lồng {x['nest']['delta']:+.2f} {x['nest']['ci95']} {x['nest']['verdict']}")
    L.append(f"r_a: {res['ratio']}")
    L.append(f"đọc: A1 {res['read']['A1']}; Q đổi (chính) {flipsQmain}; quét đổi (chính) {flipsSmain}; A3 {res['read']['A3_R_holds']}")
    (OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    {"check": check, "score": score}[sys.argv[1]]()
