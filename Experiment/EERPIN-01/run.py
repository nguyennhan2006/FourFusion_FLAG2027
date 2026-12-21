"""EERPIN-01: so ước lượng EER chính thức với ước lượng bước trên mọi phép so của bài P2 (luật: README.md, ghi 01/12).

    python Experiment/EERPIN-01/run.py      # máy, vài phút; cần Experiment/SUBSET-01/out/subsets_*.parquet
    python Experiment/EERPIN-01/run.py ispa # chỉ chấm lại phần ISPA-FACTOR-01 (01/12: thêm Q4 = IF4a, IF4cU)

Ra out/eerpin.json, out/report.txt. Phần ISPA-FACTOR-01 (dựng lại đúng bộ rút của score.py) ra định dạng của score.json
để compute.py dùng thay score.json khi ước lượng chính là ước lượng chính thức.
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("subset01", ROOT / "Experiment/SUBSET-01/run.py")
subset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(subset)

DEVD = ROOT / "docs/he_thong/r01_dev"
IFD = ROOT / "Experiment/ISPA-FACTOR-01"
MEAS = ("OOF4", "M_MAV", "VAL4")


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    ns = subset.load_ns()
    oof, dev, boot_oof, boot_dev = ns["oof"], ns["dev"], ns["boot_oof"], ns["boot_dev"]
    O = pd.read_parquet(DEVD / "oof_scores.parquet")
    D = pd.read_parquet(DEVD / "dev_scores.parquet")
    SO = pd.read_parquet(ROOT / "Experiment/SUBSET-01/out/subsets_oof.parquet")
    SD = pd.read_parquet(ROOT / "Experiment/SUBSET-01/out/subsets_dev.parquet")
    for a, b in ((O, oof), (SO, oof), (D, dev), (SD, dev)):
        assert (a["key"].to_numpy() == b["key"].to_numpy()).all()
    cols_o, cols_d = {}, {}
    full = subset.col((1,) * 7)
    cols_o["base"], cols_d["base"] = SO[full].to_numpy(float), SD[full].to_numpy(float)
    for i, g in enumerate(subset.G7_EN):
        c = subset.col(tuple(0 if j == i else 1 for j in range(7)))
        cols_o[f"drop:{g}"], cols_d[f"drop:{g}"] = SO[c].to_numpy(float), SD[c].to_numpy(float)
    meta = {a["tag"]: a for a in json.load(open(DEVD / "dev_all.json", encoding="utf-8"))["arms"]}
    comps = [(f"drop:{g}", "base") for g in subset.G7_EN]
    for tag, m in meta.items():
        if m.get("ref") and f"{m['ref']}|H7s" in O.columns:
            for t in (tag, m["ref"]):
                cols_o[t], cols_d[t] = O[f"{t}|H7s"].to_numpy(float), D[f"{t}|H7s"].to_numpy(float)
            comps.append((tag, m["ref"]))
    memo = {}

    def stats(name, method):
        k = (name, method)
        if k not in memo:
            memo[k] = dict(po=estim.boot_eers(boot_oof, cols_o[name], method, unit=True).iloc[0],
                           bo=estim.boot_eers(boot_oof, cols_o[name], method),
                           pd=estim.boot_eers(boot_dev, cols_d[name], method, unit=True).iloc[0],
                           bd=estim.boot_eers(boot_dev, cols_d[name], method))
        return memo[k]

    diffs = {}   # hiệu bootstrap của ước lượng chính thức, cho MULTI-01

    def contrast(a, r, method):
        A, R = stats(a, method), stats(r, method)
        out = {}
        for m in MEAS + ("En", "Ur"):
            part = "d" if m in ("VAL4", "En", "Ur") else "o"
            db = (A[f"b{part}"][m] - R[f"b{part}"][m]).to_numpy()
            out[m] = estim.summarize(A[f"p{part}"][m] - R[f"p{part}"][m], db)
            if method == "official" and m in MEAS:
                diffs[f"{a}|{m}".replace(":", "~")] = db.astype(np.float64)
        return out

    res = {"script": "SwapnilKhandoker101/FLAG_2027 challenge/eval_submission.py @ 4871141c383ad8d3709493c1df134cb4793fa584",
           "comparisons": {}, "changed": {m: [] for m in MEAS}}
    # kiểm: bản bước tái tạo results.json cũ của compute.py (cùng bộ rút Boot, cùng EER cumsum)
    old = json.load(open(ROOT / "paper/p2_analysis/out/results.json", encoding="utf-8"))
    worst_old = 0.0
    for a, r in comps:
        x = {meth: contrast(a, r, meth) for meth in estim.METHODS}
        key = a if not a.startswith("drop:") else a
        res["comparisons"][key] = {"ref": r, **x}
        prev = old["arms"].get(a) or old["drop_one"].get(a.replace("drop:", ""))
        if prev:
            for m in MEAS:
                worst_old = max(worst_old, abs(prev[m]["delta"] - x["step"][m]["delta"]),
                                *[abs(p - q) for p, q in zip(prev[m]["ci95"], x["step"][m]["ci95"])])
        for m in MEAS:
            if x["official"][m]["verdict"] != x["step"][m]["verdict"]:
                res["changed"][m].append({"comparison": key, "step": x["step"][m], "official": x["official"][m]})
    res["check_step_vs_old_results"] = worst_old
    np.savez_compressed(OUT / "boot_diffs_official.npz", **diffs)
    say(f"kiểm bản bước so với results.json cũ: sai khác lớn nhất {worst_old:.2e}")
    n = len(comps)
    for m in MEAS:
        say(f"{m}: {len(res['changed'][m])}/{n} phép so đổi nhãn: "
            + "; ".join(f"{c['comparison']} {c['step']['verdict']}→{c['official']['verdict']} "
                        f"(Δ {c['step']['delta']:+.2f}→{c['official']['delta']:+.2f})" for c in res["changed"][m]))
    b = {meth: {m: float(stats("base", meth)["po" if m != "VAL4" else "pd"][m]) for m in MEAS} for meth in estim.METHODS}
    res["base"] = b
    say(f"H7s: bước {b['step']}; chính thức {b['official']}")
    mean_abs = {m: float(np.mean([abs(res["comparisons"][k]["official"][m]["delta"] - res["comparisons"][k]["step"][m]["delta"])
                                  for k in res["comparisons"]])) for m in MEAS}
    res["mean_abs_delta_shift"] = mean_abs
    say(f"chênh trung bình |Δ_chính thức − Δ_bước|: {mean_abs}")
    say(f"({time.time() - t0:.0f} s)")

    ispa_part(res, say)
    say(f"xong ({time.time() - t0:.0f} s)")
    json.dump(res, open(OUT / "eerpin.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ispa_part(res, say):
    # ---- ISPA-FACTOR-01: dựng lại bộ rút của score.py, tính cả hai ước lượng ----
    sys.path.insert(0, str(IFD))
    import importlib.util
    spec = importlib.util.spec_from_file_location("ispa_score", IFD / "score.py")
    SC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SC)
    S = pd.read_parquet(IFD / "out/score_systems.parquet")
    hit = set(json.load(open(IFD / "out/aux_exclude.json", encoding="utf-8"))["labelled_hit"])
    rng = np.random.default_rng(SC.SEED)
    B = {}
    for c, p in SC.CELLS:
        m = ((S["cell"] == c) & (S["protocol"] == p)).to_numpy()
        fp, vp = S.loc[m, "face_person"].to_numpy(), S.loc[m, "voice_person"].to_numpy()
        P = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(range(len(P)), index=P)
        fi, vi = ix[fp].to_numpy(), ix[vp].to_numpy()
        Fp = np.unique(fp)
        fx = pd.Series(range(len(Fp)), index=Fp)[fp].to_numpy()
        face = rng.multinomial(len(Fp), np.full(len(Fp), 1 / len(Fp)), size=SC.N_BOOT)[:, fx].astype(float)
        d1 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=SC.N_BOOT)
        d2 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=SC.N_BOOT)
        clean = ~(np.isin(fp, list(hit)) | np.isin(vp, list(hit)))
        B[(c, p)] = dict(m=m, y=S.loc[m, "label"].to_numpy(float), face=face, dyad=(d1[:, fi] * d2[:, vi]).astype(float), clean=clean)
    found = {t for t in SC.ARMS if f"{t}|H7s" in S.columns}
    cm = {}

    def cell_eers(colname, c, p, meth):
        k = (colname, c, p, meth)
        if k not in cm:
            bb, s = B[(c, p)], S[colname].to_numpy(float)[B[(c, p)]["m"]]
            cm[k] = dict(point=estim.eer_w(s, bb["y"], None, meth),
                         clean=estim.eer_w(s[bb["clean"]], bb["y"][bb["clean"]], None, meth),
                         face=estim.eer_w(s, bb["y"], bb["face"], meth), dyad=estim.eer_w(s, bb["y"], bb["dyad"], meth))
        return cm[k]

    def measure(colname, mname, meth):
        parts = [cell_eers(colname, c, p, meth) for c, p in SC.MEASURES[mname]]
        return {k: np.mean([x[k] for x in parts], axis=0) for k in ("point", "clean", "face", "dyad")}

    def delta(a, r, mname, meth, sysname="H7s"):
        A, R = measure(f"{a}|{sysname}", mname, meth), measure(f"{r}|{sysname}", mname, meth)
        d = {k: A[k] - R[k] for k in A}
        return {"delta": float(d["point"]), "clean": float(d["clean"]),
                "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
                "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
                "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist(),
                "mde": float(2.8 * np.nanstd(d["face"]))}

    def floor(nb, mname, meth):
        a, r = ("I01", "I00") if nb == "21" else ("L01", "L00")
        return abs(delta(a, r, mname, meth)["delta"]) if {a, r} <= found else 0.142

    def verdict(x, fl):
        lo, hi = x["ci95"]
        dlo, dhi = x["ci95_dyad"]
        big = abs(x["delta"]) >= max(SC.MARGIN, 2 * fl) and (lo > 0 or hi < 0)
        if big and (dlo > 0 or dhi < 0) and np.sign(x["clean"]) == np.sign(x["delta"]):
            return "có tác động"
        if big:
            return "chưa kết luận (nhạy với cách rút / người trùng)"
        if -SC.MARGIN <= x["ci90"][0] and x["ci90"][1] <= SC.MARGIN:
            return "không tác động (tương đương ±0.3)"
        return "chưa kết luận"

    old_sf = {f"{c['arm']}-{c['ref']}": c for c in json.load(open(IFD / "out/score.json", encoding="utf-8"))["contrasts"]}
    worst_sf = 0.0
    ispa = {meth: {"contrasts": [], "checks": {}} for meth in estim.METHODS}
    say("ISPA-FACTOR-01 (thước đo chính của từng câu):")
    for a, r, main_m, q in SC.CONTRASTS:
        if not {a, r} <= found:
            continue
        for meth in estim.METHODS:
            row = {"arm": a, "ref": r, "question": q, "main": main_m, "H7s": {}}
            for mname in SC.MEASURES:
                x = delta(a, r, mname, meth)
                x["floor"] = floor(SC.ARMS[a], mname, meth)
                x["verdict"] = verdict(x, x["floor"])
                row["H7s"][mname] = x
            ispa[meth]["contrasts"].append(row)
        st_, of_ = ispa["step"]["contrasts"][-1]["H7s"], ispa["official"]["contrasts"][-1]["H7s"]
        prev = old_sf.get(f"{a}-{r}")
        if prev:
            for mname in SC.MEASURES:
                for f in ("delta", "clean", "mde"):
                    worst_sf = max(worst_sf, abs(prev["H7s"][mname][f] - st_[mname][f]))
                for f in ("ci95", "ci90", "ci95_dyad"):
                    worst_sf = max(worst_sf, *[abs(u - v) for u, v in zip(prev["H7s"][mname][f], st_[mname][f])])
        say(f"  {a} − {r} [{q}] {main_m}: bước Δ {st_[main_m]['delta']:+.2f} {st_[main_m]['verdict']} | "
            f"chính thức Δ {of_[main_m]['delta']:+.2f} CI95 {of_[main_m]['ci95']} dyad {of_[main_m]['ci95_dyad']} {of_[main_m]['verdict']}")
    for meth in estim.METHODS:
        for mname in ("M_MAV", "M_OOF4"):
            nl, ni, hl = (measure(f"{t}|{s}", mname, meth) for t, s in (("L0x", "noISPA"), ("IF3", "noISPA"), ("L0x", "H7s")))
            num, den = nl["point"] - ni["point"], nl["point"] - hl["point"]
            ispa[meth]["checks"][f"R_{mname}"] = {"R": float(num / den) if den else None, "numerator": float(num),
                                                  "denominator": float(den),
                                                  "numerator_ci95": np.nanpercentile(nl["face"] - ni["face"], [2.5, 97.5]).round(3).tolist()}
    sf_checks = json.load(open(IFD / "out/score.json", encoding="utf-8"))["checks"]
    for k, v in sf_checks.items():           # các kiểm thao tác không phụ thuộc ước lượng EER
        for meth in estim.METHODS:
            ispa[meth]["checks"].setdefault(k, v)
    for mname in ("M_MAV", "M_OOF4"):
        worst_sf = max(worst_sf, abs(sf_checks[f"R_{mname}"]["numerator"] - ispa["step"]["checks"][f"R_{mname}"]["numerator"]))
    say(f"kiểm bản bước so với score.json: sai khác lớn nhất {worst_sf:.2e}")
    say(f"R chính thức: " + ", ".join(f"{k} {v['R']:.2f} (tử {v['numerator']:+.2f} {v['numerator_ci95']})"
                                   for k, v in ispa["official"]["checks"].items() if k.startswith("R_")))
    res["ispa_factor"] = ispa
    res["check_step_vs_score_json"] = worst_sf
    n_if_changed = sum(s["H7s"][s["main"]]["verdict"] != o["H7s"][o["main"]]["verdict"]
                       for s, o in zip(ispa["step"]["contrasts"], ispa["official"]["contrasts"]))
    res["ispa_changed_main"] = n_if_changed
    say(f"ISPA-FACTOR-01: {n_if_changed}/{len(ispa['step']['contrasts'])} phép so đổi nhãn ở thước đo chính")


def ispa_only():
    """Chỉ chấm lại phần ISPA-FACTOR-01 (khi score.py có thêm nhánh), giữ nguyên phần 48 nhánh của eerpin.json.
    Bộ rút chỉ phụ thuộc hàng của score_systems.parquet, nên phép so cũ phải trùng tới từng số (assert)."""
    t0 = time.time()
    res = json.load(open(OUT / "eerpin.json", encoding="utf-8"))
    old_rep = (OUT / "report.txt").read_text(encoding="utf-8").splitlines()
    lines = old_rep[:next(i for i, s in enumerate(old_rep) if s.startswith("ISPA-FACTOR-01 (thước đo chính"))]
    say = lambda s="": (print(s, flush=True), lines.append(s))
    old = {meth: {f"{c['arm']}-{c['ref']}": c for c in v["contrasts"]} for meth, v in res["ispa_factor"].items()}
    ispa_part(res, say)
    worst = 0.0
    for meth, v in res["ispa_factor"].items():
        for c in v["contrasts"]:
            p = old[meth].get(f"{c['arm']}-{c['ref']}")
            if p is None:
                continue
            for mname, x in c["H7s"].items():
                y = p["H7s"][mname]
                worst = max(worst, abs(x["delta"] - y["delta"]), *[abs(u - w) for u, w in zip(x["ci95"] + x["ci90"], y["ci95"] + y["ci90"])])
                assert x["verdict"] == y["verdict"], (meth, c["arm"], c["ref"], mname)
    assert worst < 1e-9, worst
    new = sorted({f"{c['arm']}-{c['ref']}" for c in res["ispa_factor"]["official"]["contrasts"]} - set(old["official"]))
    say(f"kiểm phép so cũ không đổi: sai khác lớn nhất {worst:.1e}; phép so mới: {', '.join(new)}")
    say(f"xong phần ISPA ({time.time() - t0:.0f} s)")
    json.dump(res, open(OUT / "eerpin.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ispa_only() if sys.argv[1:] == ["ispa"] else main()
