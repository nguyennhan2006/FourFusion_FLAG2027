"""Số liệu cho bài phân tích P2 (viết 29/11). Mọi con số trong main.tex lấy từ out/results.json qua out/macros.tex.

    python paper/p2_analysis/compute.py      # máy, khoảng 2 phút (dùng bộ đệm của scripts/r01/dev_all_arms.py)

Đọc:
  docs/he_thong/r01_dev/{oof,dev}_scores.parquet, dev_all.json   (scripts/r01/dev_all_arms.py: H7s của 62 nhánh)
  Experiment/ISPA-FACTOR-01/out/score.json                        (luật ghi trước của ISPA-FACTOR-01)
  E:/FLAG2027_r01_outputs/<account>__flag-2027-r01-40-bang/summary_table.csv (bảng hệ đầy đủ trên dev REPRO)
Tính mới (mô tả, không phải luật ghi trước): bỏ từng nhóm luồng khỏi H7s; hiệu OOF4 / M_MAV có CI cho mọi nhánh trên H7s.
Bootstrap: lớp Boot của notebook 32 (theo người mặt, 1000 lần, seed 0).
Từ 01/12 (EERPIN-01): EER theo ước lượng của script chấm chính thức (estim.py, method="official") cho cả ước lượng điểm
lẫn CI, ở mọi bảng. Đọc thêm đầu ra của các phân tích phản biện (docs/PLAN_PHANBIEN_P2_2026-12-01.md):
  Experiment/SUBSET-01/out/{subsets_oof,subsets_dev}.parquet, report.json   (H7s bỏ nhóm; J1 / J2; Shapley)
  Experiment/EERPIN-01/out/eerpin.json, extsf_official/score.json         (đổi nhãn; ISPA-FACTOR-01, EXTSF-01 chính thức)
  Experiment/{ACTORBOOT,MULTI,FROZEN}-01/out/*.json
Thứ tự chạy: README.md §1.
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
DEVD = ROOT / "docs/he_thong/r01_dev"
EXP = ROOT / "Experiment"
MARGIN = 0.3
METHOD = "official"
sys.path.insert(0, str(HERE))
import estim  # noqa: E402
MAV = ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"]
OOF4 = ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"]
CATEGORY = {
    "data": ["L30", "L31", "L32", "L33", "L34", "I20", "I21", "I22", "I23", "X20", "I40", "IF2"],
    "objective": ["I10", "I11", "I12", "I14", "I15", "I16", "L40", "L43", "A10", "A11", "C10", "C11", "C12"],
    "encoder": ["L10", "L11", "L12", "L20", "L21", "L22", "L23", "L24", "L25", "L26", "L27", "I30", "I31", "I32", "I33",
                "X21", "X22", "X23", "IF1"],
    "batching": ["I13", "L41", "L42", "I41"],
}
GROUP_EN = {"ISPA": "ISPA", "LPCA": "LPCA", "LPCA-độ dài": "LPCA norms", "XALL sâu": "XALL", "T3 sâu": "T3",
            "CCA": "CCA", "Tuổi": "age"}


def atten_block(res):
    """Hấp thụ: hiệu mức luồng so với mức hệ (12/12, ATTENFIX-01).

    Δ_str đo trên cosine của đầu học (LPCA `t3`, ISPA `ca`, T3 `t3_deep`) bằng ước lượng chính thức, cùng đối chứng với
    Δ_sys; tỉ số và ρ chỉ tính trên 48 nhánh quét, đối chứng chỉ đổi seed chỉ vẽ trên hình. Trước 12/12 khối này đọc
    `ABL-01/head_level.csv` (LPCA trên logit đã trộn, EER bậc thang, tập tỉ số gồm cả đối chứng).
    """
    SEED_CONTROLS = ("L01", "I01")   # chỉ đổi seed; các lượt thêm khác (IF0, IF0f, L0f, L0x, IF4*, A12) không vẽ
    sl = pd.read_csv(ROOT / "Experiment/ATTENFIX-01/out/stream_level.csv")
    scan = {t for v in CATEGORY.values() for t in v}
    pts = []
    for r in sl.itertuples(index=False):
        if r.tag in res["arms"] and np.isfinite(r.stream) and (r.tag in scan or r.tag in SEED_CONTROLS):
            pts.append({"tag": r.tag, "family": r.family, "category": res["arms"][r.tag]["category"],
                        "stream": float(r.stream), "system": res["arms"][r.tag]["OOF4"]["delta"]})
    P = pd.DataFrame(pts)
    A = P[P["tag"].isin(scan)]
    sel = A[A["stream"].abs() >= MARGIN]
    return {"points": pts, "n": len(P), "n_scan": len(A), "rho": float(A["stream"].rank().corr(A["system"].rank())),
            "n_ratio": len(sel), "median_ratio": float((sel["system"] / sel["stream"]).median()),
            "median_ratio_family": {f: float((g["system"] / g["stream"]).median()) for f, g in sel.groupby("family")},
            "n_family": {f: int(len(g)) for f, g in sel.groupby("family")},
            # phản biện 01/12: tỉ số theo độ lớn và số nhánh đổi dấu sau khi trộn
            "median_abs_ratio": float((sel["system"].abs() / sel["stream"].abs()).median()),
            "n_flip": int((np.sign(sel["system"]) * np.sign(sel["stream"]) < 0).sum()),
            # 12/12: độ nhạy theo ngưỡng mẫu số (thành phần tập đổi theo ngưỡng) và Δ_str của đối chứng chỉ đổi seed
            "median_ratio_cut": {str(c): float((A[A["stream"].abs() >= c]["system"] / A[A["stream"].abs() >= c]["stream"]).median())
                                 for c in (0.2, 0.5, 1.0)},
            "n_ratio_cut": {str(c): int((A["stream"].abs() >= c).sum()) for c in (0.2, 0.5, 1.0)},
            "seed_controls": {q["tag"]: q["stream"] for q in pts if q["tag"] in SEED_CONTROLS}}


def load_ns():
    spec = importlib.util.spec_from_file_location("ispa_score", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    S.ensure_root()
    return S.load_nb32()


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ns = load_ns()
    GROUPS = ns["GROUPS"]
    oof, dev, boot_oof, boot_dev = ns["oof"], ns["dev"], ns["boot_oof"], ns["boot_dev"]
    SO = pd.read_parquet(EXP / "SUBSET-01/out/subsets_oof.parquet")
    SD = pd.read_parquet(EXP / "SUBSET-01/out/subsets_dev.parquet")
    assert (SO["key"].to_numpy() == oof["key"].to_numpy()).all() and (SD["key"].to_numpy() == dev["key"].to_numpy()).all()
    G7 = ["LPCA", "ISPA", "LPCA-độ dài", "XALL sâu", "T3 sâu", "CCA", "Tuổi"]     # thứ tự bit của SUBSET-01
    bits = lambda drop=None: "S" + "".join("0" if g == drop else "1" for g in G7)

    def add(df):
        df = df.copy()
        if all(c in df for c in MAV):
            df["M_MAV"] = df[MAV].mean(axis=1)
        if all(c in df for c in OOF4):      # tách ô khác giới / cùng giới (phản biện 01/12, Bậc 2)
            df["OOF_ng"] = df[["ng/v4_en", "ng/en_ext"]].mean(axis=1)
            df["OOF_g"] = df[["g/v4_en", "g/en_ext"]].mean(axis=1)
        if "VAL4" in df:
            df["En"] = df[["ng/En", "g/En"]].mean(axis=1)
            df["Ur"] = df[["ng/Ur", "g/Ur"]].mean(axis=1) if "ng/Ur" in df else np.nan
        return df

    cache = {}

    def stats(key, s_oof, s_dev):
        if key not in cache:
            cache[key] = dict(po=add(estim.boot_eers(boot_oof, s_oof, METHOD, unit=True)).iloc[0],
                              bo=add(estim.boot_eers(boot_oof, s_oof, METHOD)),
                              pd=add(estim.boot_eers(boot_dev, s_dev, METHOD, unit=True)).iloc[0],
                              bd=add(estim.boot_eers(boot_dev, s_dev, METHOD)))
        return cache[key]

    def contrast(a, r):
        out = {}
        for part, meas in (("o", ("OOF4", "M_MAV", "OOF_ng", "OOF_g")), ("d", ("VAL4", "En", "Ur"))):
            for m in meas:
                d = float(a[f"p{part}"][m] - r[f"p{part}"][m])
                diff = (a[f"b{part}"][m] - r[f"b{part}"][m]).to_numpy()
                ci95 = np.nanpercentile(diff, [2.5, 97.5]).round(3).tolist()
                ci90 = np.nanpercentile(diff, [5, 95]).round(3).tolist()
                if abs(d) >= MARGIN and (ci95[0] > 0 or ci95[1] < 0):
                    v = "harm" if d > 0 else "help"
                elif -MARGIN <= ci90[0] and ci90[1] <= MARGIN:
                    v = "equiv"
                else:
                    v = "inconcl"
                out[m] = {"delta": d, "ci95": ci95, "ci90": ci90, "verdict": v}
        return out

    # 1) H7s gốc và bỏ từng nhóm luồng (mô tả); điểm dựng sẵn ở SUBSET-01 (đã kiểm trùng system())
    base = stats("base", SO[bits()].to_numpy(float), SD[bits()].to_numpy(float))
    res = {"base": {k: float(base["po"][k]) for k in ("OOF4", "M_MAV")} | {k: float(base["pd"][k]) for k in ("VAL4", "En", "Ur")},
           "base_cells": {k: float(base["pd"][k]) for k in ("ng/En", "g/En", "ng/Ur", "g/Ur", "VAL4")},
           "base_ci": {"VAL4": np.nanpercentile(base["bd"]["VAL4"], [2.5, 97.5]).round(2).tolist(),
                       "OOF4": np.nanpercentile(base["bo"]["OOF4"], [2.5, 97.5]).round(2).tolist()},
           "drop_one": {}, "arms": {}}
    for g, members in GROUPS.items():
        if g == "ImageBind":
            continue
        res["drop_one"][GROUP_EN.get(g, g)] = contrast(
            stats(f"drop:{g}", SO[bits(g)].to_numpy(float), SD[bits(g)].to_numpy(float)), base)
        print(f"  bỏ {g}: OOF4 {res['drop_one'][GROUP_EN.get(g, g)]['OOF4']['delta']:+.2f} ({time.time() - t0:.0f} s)", flush=True)

    # 2) mọi nhánh trên H7s (điểm từng cặp từ bộ đệm của dev_all_arms.py)
    O = pd.read_parquet(DEVD / "oof_scores.parquet")
    D = pd.read_parquet(DEVD / "dev_scores.parquet")
    assert (O["key"].to_numpy() == oof["key"].to_numpy()).all() and (D["key"].to_numpy() == dev["key"].to_numpy()).all()
    meta = {a["tag"]: a for a in json.load(open(DEVD / "dev_all.json", encoding="utf-8"))["arms"]}
    cat_of = {t: c for c, ts in CATEGORY.items() for t in ts}
    for tag, m in meta.items():
        if not m.get("ref") or f"{m['ref']}|H7s" not in O.columns:
            continue
        st = stats(tag, O[f"{tag}|H7s"].to_numpy(float), D[f"{tag}|H7s"].to_numpy(float))
        sr = stats(m["ref"], O[f"{m['ref']}|H7s"].to_numpy(float), D[f"{m['ref']}|H7s"].to_numpy(float))
        res["arms"][tag] = {"ref": m["ref"], "desc": m["desc"], "line": m["line"], "category": cat_of.get(tag, "control"),
                            **contrast(st, sr)}
    print(f"  {len(res['arms'])} nhánh ({time.time() - t0:.0f} s)", flush=True)

    # 3) ISPA-FACTOR-01 (luật ghi trước) và bảng hệ đầy đủ notebook 40
    # luật và bộ rút của ISPA-FACTOR-01, chấm lại bằng ước lượng chính thức ở EERPIN-01
    ep = json.load(open(EXP / "EERPIN-01/out/eerpin.json", encoding="utf-8"))
    sf = ep["ispa_factor"][METHOD]
    res["ispa_factor"] = {f"{c['arm']}-{c['ref']}": {"question": c["question"], "main": c["main"], **c["H7s"]} for c in sf["contrasts"]}
    res["ispa_factor_checks"] = sf["checks"]
    res["eerpin"] = {"changed": {m: [c["comparison"] for c in v] for m, v in ep["changed"].items()},
                     "n": len(ep["comparisons"]), "ispa_changed_main": ep["ispa_changed_main"],
                     "base_step": ep["base"]["step"], "base_official": ep["base"]["official"],
                     "mean_abs_shift": ep["mean_abs_delta_shift"]}
    for name, f in (("actorboot", "ACTORBOOT-01/out/actorboot.json"), ("multi", "MULTI-01/out/multi.json"),
                    ("subset", "SUBSET-01/out/report.json"), ("frozen", "FROZEN-01/out/frozen.json"),
                    ("extsf", "EERPIN-01/out/extsf_official/score.json"), ("keeponly", "KEEPONLY-01/out/report.json"),
                    ("fuserabl", "FUSERABL-01/out/report.json")):
        res[name] = json.load(open(EXP / f, encoding="utf-8"))
    res["subset"].pop("subsets", None)
    res["keeponly"].pop("lattice", None)
    s40 = pd.read_csv("E:/FLAG2027_r01_outputs/<account>__flag-2027-r01-40-bang/summary_table.csv")
    res["summary40"] = s40.rename(columns={s40.columns[0]: "system"}).to_dict(orient="records")
    res["dev_n"] = {"pairs": int(len(dev)), "face_persons": int(dev["face_person"].nunique())}
    res["oof_n"] = {"pairs": int(len(oof[oof["cell"] != "en_v2"])), "face_persons": int(oof["face_person"].nunique())}
    # đồng thuận tập giữ ra / OOF, tính lại từ chính các nhánh trên (cùng ước lượng; thay agreement.json cũ)
    A = pd.DataFrame([{"tag": t, "o": a["OOF4"]["delta"], "m": a["M_MAV"]["delta"], "v": a["VAL4"]["delta"],
                       "en": a["En"]["delta"]} for t, a in res["arms"].items()])
    big = A[A["o"].abs() >= MARGIN]
    res["dev_agreement"] = {"n": len(A), "rho_val4_oof4": float(A["v"].rank().corr(A["o"].rank())),
                            "rho_val4_mav": float(A["v"].rank().corr(A["m"].rank())), "n_big": len(big),
                            "same_sign": int((np.sign(big["en"]) == np.sign(big["o"])).sum())}
    res["atten"] = atten_block(res)

    # độ nhạy theo lề tương đương (phản biện 01/12): cùng quy tắc như contrast(), lề 0.2 / 0.3 / 0.5
    def verdict_at(x, m):
        d, c95, c90 = x["delta"], x["ci95"], x["ci90"]
        if abs(d) >= m and (c95[0] > 0 or c95[1] < 0):
            return "harm" if d > 0 else "help"
        return "equiv" if -m <= c90[0] and c90[1] <= m else "inconcl"

    arms48 = [a for a in res["arms"].values() if a["category"] != "control"]
    res["margin_sens"] = {"n_arms": len(arms48)}
    for m in (0.2, 0.3, 0.5):
        res["margin_sens"][f"{m}"] = {
            meas: {v: sum(verdict_at(a[meas], m) == v for a in arms48) for v in ("harm", "help", "equiv", "inconcl")}
            for meas in ("OOF4", "M_MAV")} | {"drop_one_OOF4": {g: verdict_at(x["OOF4"], m) for g, x in res["drop_one"].items()}}
    json.dump(res, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    write_macros(res)
    print(f"xong {time.time() - t0:.0f} s", flush=True)


def write_macros(res):
    L = {}      # tên → giá trị; định nghĩa sau thay định nghĩa trước (luật R1 / R4 của REVSTAT-01 ghi đè ở cuối)

    def mac(name, val):
        L[name] = val

    VSYM = {"harm": r"\vW", "help": r"\vB", "equiv": r"\vE", "inconcl": r"\vI"}
    f = lambda x: f"{round(x, 2) + 0.0:+.2f}".replace("-", "$-$")
    p = lambda x: f"{x:.2f}"
    ci = lambda v: "[{}, {}]".format(*(f"{b:+.2f}".replace("-", "$-$") for b in v))
    b = res["base"]
    mac("baseOOFfour", p(b["OOF4"])); mac("baseMAV", p(b["M_MAV"])); mac("baseVALfour", p(b["VAL4"]))
    mac("baseVALfourCI", f"{res['base_ci']['VAL4'][0]:.2f}--{res['base_ci']['VAL4'][1]:.2f}")
    mac("devPairs", f"{res['dev_n']['pairs']:,}".replace(",", "{,}")); mac("devPersons", res["dev_n"]["face_persons"])
    mac("oofPairs", f"{res['oof_n']['pairs']:,}".replace(",", "{,}"))
    for g, key in (("ISPA", "dropISPA"), ("LPCA", "dropLPCA"), ("T3", "dropTthree"), ("XALL", "dropXALL"),
                   ("CCA", "dropCCA"), ("age", "dropAge"), ("LPCA norms", "dropNorms")):
        x = res["drop_one"][g]
        mac(key + "OOF", f(x["OOF4"]["delta"])); mac(key + "OOFci", ci(x["OOF4"]["ci95"]))
        mac(key + "MAV", f(x["M_MAV"]["delta"])); mac(key + "MAVci", ci(x["M_MAV"]["ci95"]))
        mac(key + "VAL", f(x["VAL4"]["delta"])); mac(key + "VALci", ci(x["VAL4"]["ci95"]))
        for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL")):
            mac(key + mm + "v", VSYM[x[m]["verdict"]])
    for tag, a in res["arms"].items():
        k = "arm" + tag.replace("IF", "Fac").translate(str.maketrans("0123456789", "ZOTHFVXSEN"))
        mac(k + "OOF", f(a["OOF4"]["delta"])); mac(k + "OOFci", ci(a["OOF4"]["ci95"]))
        mac(k + "MAV", f(a["M_MAV"]["delta"])); mac(k + "MAVci", ci(a["M_MAV"]["ci95"]))
        mac(k + "VAL", f(a["VAL4"]["delta"])); mac(k + "VALci", ci(a["VAL4"]["ci95"]))
    for cat, tags in CATEGORY.items():
        rows = [res["arms"][t] for t in tags if t in res["arms"]]
        cnt = {v: sum(r["OOF4"]["verdict"] == v for r in rows) for v in ("help", "harm", "equiv", "inconcl")}
        mac(f"cat{cat.capitalize()}N", len(rows))
        for v, n in cnt.items():
            mac(f"cat{cat.capitalize()}{v.capitalize()}", n)
    fx = res["ispa_factor"]
    for key, name in (("IF2-IF0", "qOne"), ("IF1-IF0", "qTwo"), ("IF4a-IF0", "qFourA"), ("IF4a-IF4cU", "qFourAc"),
                      ("IF4b-IF0", "qFourB"), ("IF4b-IF4cH", "qFourBc"),
                      ("IF0-IF0f", "qOverlapI"), ("L0x-L00", "qOverlapL"), ("IF3-L0x", "qThree")):
        if key not in fx:
            continue
        for m, mm in (("M_MAV", "MAV"), ("M_OOF4", "OOF"), ("M_HI", "HI")):
            x = fx[key][m]
            mac(f"{name}{mm}", f(x["delta"])); mac(f"{name}{mm}ci", ci(x["ci95"]))
            mac(f"{name}{mm}dyad", ci(x["ci95_dyad"])); mac(f"{name}{mm}ciNinety", ci(x["ci90"]))
    ch = res["ispa_factor_checks"]
    for m, mm in (("R_M_MAV", "MAV"), ("R_M_OOF4", "OOF")):
        mac(f"R{mm}", p(ch[m]["R"])); mac(f"R{mm}num", f(ch[m]["numerator"])); mac(f"R{mm}numci", ci(ch[m]["numerator_ci95"]))
        mac(f"R{mm}den", f(ch[m]["denominator"]))
    mac("shareIFZ", f"{100 * ch['manip_IF2']['share_main_IF0']:.0f}"); mac("shareIFT", f"{100 * ch['manip_IF2']['share_main_IF2']:.1f}")
    mac("shareIFH", f"{100 * ch['manip_IF3']['share_lab']:.0f}")
    ag = res["dev_agreement"]
    if ag:
        mac("rhoDevOOF", p(ag["rho_val4_oof4"])); mac("rhoDevMAV", p(ag["rho_val4_mav"])); mac("nAgreeArms", ag["n"])
        mac("nBigArms", ag["n_big"]); mac("nSameSign", ag["same_sign"])
    # Bảng 1: mọi dòng chấm bằng ước lượng chính thức và 10 000 lần rút theo người mặt, seed 1
    # (Experiment/REVSTAT-01/table1.py; notebook 40 dùng EER bậc thang và 1 000 lần rút).
    # Dòng nhiều seed: điểm thô trung bình ba seed; cột Seed = trung bình ± SD của VAL4 từng seed.
    t1 = json.load(open(ROOT / "Experiment/REVSTAT-01/out/table1.json", encoding="utf-8"))["rows"]
    for key, r in t1.items():
        for c, cc in (("ng/En", "ngEn"), ("g/En", "gEn"), ("ng/Ur", "ngUr"), ("g/Ur", "gUr"), ("VAL4", "VAL")):
            mac(key + cc, p(r["cells"][c]))
        mac(key + "CI", f"{r['ci95'][0]:.2f}--{r['ci95'][1]:.2f}")
        mac(key + "Seed", f"{r['seed_mean']:.2f} $\\pm$ {r['seed_sd']:.2f}" if r["seed_sd"] is not None else "--")
    mac("sGapLoRA", p(t1["sLoRA"]["cells"]["VAL4"] - t1["sHseven"]["cells"]["VAL4"]))   # H7s so với dòng mạnh nhất
    for key, name in (("IF2-IF0", "qOne"), ("IF1-IF0", "qTwo"), ("IF4b-IF4cH", "qFourBc"), ("IF3-L0x", "qThree")):
        if key in fx:
            mac(f"{name}{'HI' if name == 'qFourBc' else 'MAV'}mde", p(fx[key]["M_HI" if name == "qFourBc" else "M_MAV"]["mde"]))
    # mức đầu học (luồng đứng riêng) của ABL-01, sinh bởi Experiment/ABL-01/head_level.py
    hl = pd.read_csv(ROOT / "Experiment/ABL-01/head_level.csv")
    for tag, stream in (("X20", "t3_deep"), ("I20", "ca"), ("L30", "logit"), ("I21", "ca"), ("I31", "ca"), ("I33", "ca")):
        r = hl[(hl["tag"] == tag) & (hl["stream"] == stream)].iloc[0]
        k = "head" + tag.translate(str.maketrans("0123456789", "ZOTHFVXSEN"))
        mac(k, f(r["dOOF4"])); mac(k + "ci", ci([r["dOOF4_lo"], r["dOOF4_hi"]]))
    # Bảng 1, dòng H7s: chính vectơ điểm của mọi phép so, ước lượng chính thức (EERPIN-01). Mốc cũ
    # dev_all.json["anchor_I00_H7s_roc"] (VAL4 20.26) có cột Urdu lệch một bậc 1/560 so với vectơ này, không dùng nữa.
    for c, cc in (("ng/En", "ngEn"), ("g/En", "gEn"), ("ng/Ur", "ngUr"), ("g/Ur", "gUr"), ("VAL4", "VAL")):
        mac("sHsevensRoc" + cc, p(res["base_cells"][c]))
    write_macros_review(res, mac, f, p, ci)
    write_macros_keep(res, mac, f, p, ci)
    write_macros_fuser(res, mac, f, p, ci)
    write_macros_revstat(dict(L), mac, f, p, ci)
    (OUT / "macros.tex").write_text("\n".join(["% sinh bởi compute.py; không sửa tay"]
                                              + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in L.items()]) + "\n", encoding="utf-8")


def write_macros_revstat(old, mac, f, p, ci):
    """11/12, luật R1–R5 của Experiment/REVSTAT-01 (README §3, §7). Ghi đè:
    R1: mọi khoảng / nhãn bằng 10 000 lần rút theo người mặt, seed 1 (BOOT10K-01, REVSTAT-01, cross_extra.json);
        trừ SpeakingFaces (EXTSF-01, vẫn 1 000 lần, bài ghi rõ).
    R4: mức thành phần (Bảng 2–3 cột ngoài fold, Shapley, tổng, tỉ số, lưới, tập tốt nhất) bằng bộ trộn lồng
        (revstat.json game N, nested_extra.json); cột VAL4, bộ trộn, công thức, đông cứng: học chéo.
    Kiểm nối dây: điểm học chéo trong REVSTAT phải trùng số cũ (macro trước khi ghi đè) ở từng khoá dùng tới."""
    VSYM = {"harm": r"\vW", "help": r"\vB", "equiv": r"\vE", "inconcl": r"\vI"}
    rv = json.load(open(EXP / "REVSTAT-01/out/revstat.json", encoding="utf-8"))
    b10 = json.load(open(EXP / "BOOT10K-01/out/boot10k.json", encoding="utf-8"))
    nx = json.load(open(EXP / "REVSTAT-01/out/nested_extra.json", encoding="utf-8"))
    cx = json.load(open(EXP / "REVSTAT-01/out/cross_extra.json", encoding="utf-8"))
    assert rv["N"] == b10["N_BIG"] == nx["N"] == cx["N"] == 10000 and rv["SEED"] == nx["SEED"] == cx["SEED"] == 1
    FA, GC, GN = rv["face"], rv["game"]["C"], rv["game"]["N"]
    q = lambda x: f"{x:.2f}".replace("-", "$-$")

    def same(name, val, tol=0.0051):        # số cũ in 2 chữ số
        o = float(old[name].replace("$-$", "-"))
        assert (np.isnan(o) and np.isnan(val)) or abs(o - val) <= tol, (name, old[name], val)

    def put(prefix, x, keys=("", "ci", "ciNinety", "v")):
        vals = {"": lambda: f(x["delta"]), "ci": lambda: ci(x["ci95"]), "ciNinety": lambda: ci(x["ci90"]),
                "v": lambda: VSYM[x["verdict"]]}
        for k in keys:
            mac(prefix + k, vals[k]())

    MM = (("OOF4", "OOF"), ("M_MAV", "MAV"))
    GK = {"LPCA": "LPCA", "ISPA": "ISPA", "LPCA norms": "Norms", "XALL": "XALL", "T3": "Tthree", "CCA": "CCA", "age": "Age"}
    DK = {"LPCA": "dropLPCA", "ISPA": "dropISPA", "LPCA norms": "dropNorms", "XALL": "dropXALL", "T3": "dropTthree",
          "CCA": "dropCCA", "age": "dropAge"}
    # ---- Bảng 2 (bỏ một nhóm): ngoài fold lồng, VAL4 học chéo 10 000 lần ----
    for g, key in DK.items():
        for m, mm in MM:
            same(key + mm, FA[f"T2 drop {g}"][m]["delta"])
            put(key + mm, FA[f"nest drop {g}"][m], ("", "ci", "v"))
        same(key + "VAL", FA[f"T2 drop {g}"]["VAL4"]["delta"])
        put(key + "VAL", FA[f"T2 drop {g}"]["VAL4"], ("", "ci", "v"))
    x = FA["nest drop ISPA"]["OOF4"]
    mac("dropISPAOOFlo", f"{x['ci95'][0]:.3f}")
    mac("dropISPAOOFciThree", ci(x["ci95"]))
    for g, key in (("ISPA", "dropISPA"), ("LPCA", "dropLPCA")):
        for m, mm in (("OOF_ng", "OOFng"), ("OOF_g", "OOFg")):
            put(key + mm, nx["split"][g][m], ("", "ci"))
    # ---- Bảng 3 (giữ riêng) + J1 / J2: ngoài fold lồng, VAL4 học chéo ----
    KK = {**{f"kp{kk}": (f"K1 {g}", f"T3 K1 {g}") for g, kk in GK.items()},
          "kpFamP": ("K2 P", "T3 K2 P"), "kpFamI": ("K2 I", "T3 K2 I"), "kpFamPage": ("K2 P_age", "T3 K2 P_age"),
          "kpFamIage": ("K2 I_age", "T3 K2 I_age"), "kpPair": ("K3 pair", "T3 K3")}
    for prefix, (gk, fk) in KK.items():
        for m, mm in MM:
            same(prefix + mm, GC[m]["keep"][gk]["delta"])
            x = GN[m]["keep"][gk]
            put(prefix + mm, x)
            mac(f"{prefix}{mm}eer", p(GN[m]["M_full"] + x["delta"]))
            mac(f"{prefix}{mm}abs", p(abs(x["delta"])))
        same(prefix + "VAL", FA[fk]["VAL4"]["delta"])
        put(prefix + "VAL", FA[fk]["VAL4"])
        mac(f"{prefix}VALabs", p(abs(FA[fk]["VAL4"]["delta"])))
    for prefix, gk, fk in (("kpAddISPA", "pair-LPCA", "T3 K4 pair−LPCA"), ("kpAddLPCA", "pair-ISPA", "T3 K4 pair−ISPA")):
        for m, mm in MM:
            same(prefix + mm, GC[m]["keep_add"][gk]["delta"])
            put(prefix + mm, GN[m]["keep_add"][gk], ("", "ci", "v"))
        put(prefix + "VAL", FA[fk]["VAL4"], ("", "ci", "v"))
    for jj, gk, ck in (("jOne", "J1 keep LPCA ISPA T3", "J1"), ("jTwo", "J2 pair+norms", "J2")):
        for m, mm in MM:
            same(jj + mm, GC[m]["keep"][gk]["delta"])
            put(jj + mm, GN[m]["keep"][gk])
        same(jj + "VAL", cx["J"][ck]["VAL4"]["delta"])
        put(jj + "VAL", cx["J"][ck]["VAL4"])
    # ---- bộ trộn chỉ điều kiện, ba cách nhìn, Shapley, tổng, tỉ số (bản lồng) ----
    for m, mm in MM:
        e, full = GN[m]["M_empty"], GN[m]["M_full"]
        assert abs(nx["levels"]["empty"][m]["eer"] - e) < 1e-6 and abs(nx["levels"]["full"][m]["eer"] - full) < 1e-6
        mac(f"cbEmpty{mm}", p(e)); mac(f"cbEmpty{mm}ci", f"[{p(nx['levels']['empty'][m]['ci95'][0])}, "
                                                          f"{p(nx['levels']['empty'][m]['ci95'][1])}]")
        mac(f"cbEmpty{mm}d", f(e - full))
        mac(f"nestFull{mm}", p(full))
        sfx = "" if m == "OOF4" else "MAV"
        for g, kk in GK.items():
            v = GN[m]["views"][g]
            same(f"kv{kk}Alone{sfx}", GC[m]["views"][g]["alone"]["point"])
            same(f"sh{kk}{mm}", GC[m]["views"][g]["shapley"]["point"])
            mac(f"kv{kk}Alone{sfx}", q(v["alone"]["point"]))
            mac(f"sh{kk}{mm}", q(v["shapley"]["point"])); mac(f"sh{kk}{mm}ci", ci(v["shapley"]["ci95"]))
        same(f"kvSumAlone{sfx}", GC[m]["sum_alone"]["point"])
        mac(f"kvSumAlone{sfx}", p(GN[m]["sum_alone"]["point"]))
        mac(f"kvSumLoo{sfx}", p(GN[m]["sum_loo"]["point"]))
        mac(f"kvFullValue{sfx}", p(GN[m]["vN"]["point"])); mac(f"kvFullValue{sfx}ci", ci(GN[m]["vN"]["ci95"]).replace("+", ""))
        mac(f"shSum{mm}", p(GN[m]["vN"]["point"]))
        mac(f"shSum{mm}Cross", p(GC[m]["vN"]["point"]))       # đoạn độ nhạy "trò chơi cũ" là bản học chéo
        mac(f"kvRatioAlone{sfx}", p(GN[m]["ratio_alone"]["point"]))
        mac(f"kvRatioAlone{sfx}ci", ci(GN[m]["ratio_alone"]["ci95"]).replace("+", ""))
        mac(f"kvRatioLoo{sfx}", p(GN[m]["ratio_loo"]["point"]))
        mac(f"kvRatioLoo{sfx}ci", ci(GN[m]["ratio_loo"]["ci95"]).replace("+", ""))
        mac(f"kvRatioCross{sfx}", f"{GC[m]['ratio_alone']['point']:.2f} and {GC[m]['ratio_loo']['point']:.2f}")
    eg = cx["nested_empty_cells"]
    mac("cbEmptyG", p((eg["g/v4_en"] + eg["g/en_ext"]) / 2)); mac("cbEmptyNG", p((eg["ng/v4_en"] + eg["ng/en_ext"]) / 2))
    # ---- lưới 128 tập con và tập tốt nhất mỗi cỡ (bản lồng, điểm) ----
    lat = [r for r in nx["lattice"] if r["k"] >= 1]
    full = GN["OOF4"]["M_full"]
    both = [r for r in lat if {"LPCA", "ISPA"} <= set(r["groups"])]
    near = [r for r in lat if r["OOF4"] - full < 0.3]
    mac("kpNsub", len(lat)); mac("kpNboth", len(both)); mac("kpNnear", len(near))
    mac("kpNbothNear", sum(r["OOF4"] - full < 0.3 for r in both))
    mac("kpNearOnlyBoth", "yes" if all({"LPCA", "ISPA"} <= set(r["groups"]) for r in near) else "no")
    mac("kpSupGain", f(min(r["OOF4"] for r in both) - nx["levels"]["pair"]["OOF4"]["eer"]))
    mac("kpBestNoLPCA", f(min(r["OOF4"] for r in lat if "LPCA" not in r["groups"]) - full))
    mac("kpBestNoISPA", f(min(r["OOF4"] for r in lat if "ISPA" not in r["groups"]) - full))
    for k in range(1, 7):
        bst = GN["OOF4"]["best"][str(k)]
        w = "One Two Three Four Five Six".split()[k - 1]
        mac(f"kfr{w}", ", ".join(bst["groups"]))
        mac(f"kfr{w}OOF", f(bst["keep"]["delta"]))
        mac(f"kfr{w}VAL", f(cx["dev_subset_val4"][bst["bits"]]))
    # ---- R3: chỉ số tương tác cặp (bản lồng) ----
    lab = {"redundancy": "R", "complementary": "C", "equiv": "E", "inconcl": "I"}
    for m, mm in MM:
        it = GN[m]["interactions"]
        cnt = {k: sum(x["label"] == k for x in it.values()) for k in lab}
        for k, kk in lab.items():
            mac(f"ix{kk}{mm}", cnt[k])
        mac(f"ixRedBH{mm}", sum(x["label"] == "redundancy" and x["p_bh"] < 0.05 for x in it.values()))
        for pair, kk in (("LPCA|ISPA", "LI"), ("LPCA|T3", "LT"), ("ISPA|T3", "IT")):
            mac(f"ix{kk}{mm}", f(it[pair]["delta"])); mac(f"ix{kk}{mm}ci", ci(it[pair]["ci95"]))
    # ---- phần bù của bộ trộn đông cứng (học chéo, 10 000 lần) ----
    for g, kk in GK.items():
        for m, mm in MM:
            same(f"fz{kk}{mm}Fr", FA[f"frozen {g}"][m]["delta"])
            mac(f"fz{kk}{mm}Frci", ci(FA[f"frozen {g}"][m]["ci95"]))
            x = cx["comp"][g][m]
            same(f"fz{kk}{mm}Cp", x["delta"])
            mac(f"fz{kk}{mm}Cpci", ci(x["ci95"])); mac(f"fz{kk}{mm}Cpv", VSYM[x["verdict"]])
    # ---- 48 nhánh và phép so công thức (học chéo, 10 000 lần) ----
    arms10 = {}
    for t, a in old_arms().items():
        k = "arm" + t.replace("IF", "Fac").translate(str.maketrans("0123456789", "ZOTHFVXSEN"))
        src = FA[f"arm {t}"]
        arms10[t] = src
        for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL")):
            same(k + mm, src[m]["delta"])
            mac(k + mm + "ci", ci(src[m]["ci95"]))
    for cat, tags in CATEGORY.items():
        rows = [arms10[t] for t in tags if t in arms10]
        for v in ("help", "harm", "equiv", "inconcl"):
            mac(f"cat{cat.capitalize()}{v.capitalize()}", sum(r["OOF4"]["verdict"] == v for r in rows))
    mt = b10["multi"]["OOF4"]["big"]["counts"]
    mac("mtDataHarmBH", mt["data"]["harm_bh"]); mac("mtDataHarmMaxT", mt["data"]["harm_maxT"])
    mac("mtNharmBH", sum(x["harm_bh"] for x in mt.values())); mac("mtNharmMaxT", sum(x["harm_maxT"] for x in mt.values()))
    # ISPA Q1–Q4′ và R của Q3
    names = (("IF2-IF0", "qOne"), ("IF1-IF0", "qTwo"), ("IF4a-IF0", "qFourA"), ("IF4a-IF4cU", "qFourAc"),
             ("IF4b-IF0", "qFourB"), ("IF4b-IF4cH", "qFourBc"), ("IF0-IF0f", "qOverlapI"), ("L0x-L00", "qOverlapL"),
             ("IF3-L0x", "qThree"))
    for key, name in names:
        if key not in b10["ispa"]:
            continue
        for m, mm in (("M_MAV", "MAV"), ("M_OOF4", "OOF"), ("M_HI", "HI")):
            if f"{name}{mm}" not in old:
                continue
            x = b10["ispa"][key][m]["big"]
            same(f"{name}{mm}", x["delta"])
            mac(f"{name}{mm}ci", ci(x["ci95"])); mac(f"{name}{mm}ciNinety", ci(x["ci90"]))
            if "ci95_dyad" in x:
                mac(f"{name}{mm}dyad", ci(x["ci95_dyad"]))
    for m, mm in (("M_MAV", "MAV"), ("M_OOF4", "OOF")):
        x = b10["ispa_R"][m]["big"]
        mac(f"R{mm}numci", ci(x["numerator_ci95"]))
    # khoảng của H7s trên VAL4 (Bảng 1, table1.py: 10 000 lần, seed 1)
    t1 = json.load(open(ROOT / "Experiment/REVSTAT-01/out/table1.json", encoding="utf-8"))["rows"]["sHseven"]
    mac("baseVALfourCI", f"{t1['ci95'][0]:.2f}--{t1['ci95'][1]:.2f}")
    # bộ trộn (Bảng 4): F1–F7 và độ nhạy w / C / giới thật
    fnames = {"F1": "ProdI", "F2": "CondI", "F3": "CondP", "F4": "CondAll", "F5": "Pooled", "F6": "GenderI", "F7": "AgeI",
              "w0.3": "Wthree", "w0.4": "Wfour", "w0.6": "Wsix", "w0.7": "Wseven", "C0.1": "Csmall", "C10.0": "Clarge",
              "oracle": "Oracle"}
    for k, nn in fnames.items():
        src = FA[f"T4 {k}"] if k.startswith("F") else rv["fuser_sens"][k]
        for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL")):
            same(f"fa{nn}{mm}", src[m]["delta"])
            put(f"fa{nn}{mm}", src[m], ("ci", "ciNinety", "v"))
    # nested − học chéo của H7s (§4.3)
    for m, mm in MM:
        x = FA["nest − cross"][m]
        mac(f"nest{mm}", f(x["delta"])); mac(f"nest{mm}ci", ci(x["ci90"]))
    # ---- R2: độ lệch bootstrap và BCa ----
    sm = rv["summary"]
    vb = sm["val4_bias"]
    mac("bcaValBias", f"{vb['median']:.2f}".replace("-", "$-$")); mac("bcaValBiasAbs", f"{vb['median_abs']:.2f}")
    mac("bcaValNeg", round(vb["share_negative"] * vb["n"])); mac("bcaValN", vb["n"])
    fl = sm["bca_flips"]
    for m, mm in (("VAL4", "Val"), ("OOF4", "Oof"), ("M_MAV", "Mav")):
        mac(f"bcaFlip{mm}", sum(x[1] == m for x in fl))
        mac(f"bcaN{mm}", vb["n"] if m == "VAL4" else sm["oof_bias"]["n"] // 2)
    mac("bcaFlipNested", len(sm["bca_flips_nested"]))
    # ---- R5: thước đo vận hành (phụ lục) ----
    op = rv["oper"]
    ON = {"H7s": "H", "no LPCA cos": "NoL", "no ISPA cos": "NoI", "pair only": "Pair", "LPCA family only": "FamP",
          "conditions only": "Cond"}
    for m, mm in (("OOF4", "Oof"), ("OOF4_NG", "OofNg"), ("OOF4_G", "OofG"), ("VAL4", "Val")):
        for s, ss in ON.items():
            x = op[m][s]
            for k, kk in (("fnmr1", "Fone"), ("fnmr5", "Ffive"), ("mindcf", "Dcf")):
                mac(f"op{ss}{mm}{kk}", f"{x[k]['point']:.3f}" if k == "mindcf" else f"{x[k]['point']:.1f}")
                if s != "H7s":
                    g3 = lambda v: f"{v:+.3f}".replace("-", "$-$")
                    mac(f"op{ss}{mm}{kk}d", f(x[k]["delta"]) if k != "mindcf" else g3(x[k]["delta"]))
                    mac(f"op{ss}{mm}{kk}ci", ci(x[k]["delta_ci95"]) if k != "mindcf" else
                        "[" + ", ".join(g3(v) for v in x[k]["delta_ci95"]) + "]")


def old_arms():
    r = json.load(open(OUT / "results.json", encoding="utf-8"))
    return r["arms"]


def write_macros_review(res, mac, f, p, ci):
    # Macro của các phân tích phản biện 01/12 (EERPIN / MULTI / SUBSET / FROZEN / ATTENFIG / EXTSF chính thức).
    VSYM = {"harm": r"\vW", "help": r"\vB", "equiv": r"\vE", "inconcl": r"\vI"}
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 0: "none"}
    ep = res["eerpin"]
    mac("scorerCommit", "4871141")
    mac("epN", ep["n"])
    for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL")):
        mac(f"epChanged{mm}", len(ep["changed"][m]))
        mac(f"epShift{mm}", f"{ep['mean_abs_shift'][m]:.2f}")
    mac("epIspaChanged", ep["ispa_changed_main"])
    # bỏ ISPA trên OOF4: nhãn đổi theo ước lượng (EERPIN-01), cận dưới cần ba chữ số mới thấy không chứa 0
    mac("dropISPAOOFlo", f"{res['drop_one']['ISPA']['OOF4']['ci95'][0]:.3f}")
    lo_i, hi_i = res["drop_one"]["ISPA"]["OOF4"]["ci95"]
    mac("dropISPAOOFciThree", "[" + f"{lo_i:+.3f}".replace("-", "$-$") + ", " + f(hi_i) + "]")  # phản biện 02/12: hiện thẳng trong Bảng 2
    mt = res["multi"]["measures"]["OOF4"]
    for cat, x in mt["counts"].items():
        for k in ("harm_raw", "harm_bh", "harm_maxT"):
            mac(f"mt{cat.capitalize()}{k.replace('_', '').replace('harm', 'Harm').replace('raw', 'Raw').replace('bh', 'BH').replace('maxT', 'MaxT')}", x[k])
    beyond = [t for x in mt["counts"].values() for t in x["beyond_margin"]]
    mac("mtBeyondN", len(beyond))
    mac("mtBeyondWord", words.get(len(beyond), len(beyond)))
    mac("mtNharmBH", sum(x["harm_bh"] for x in mt["counts"].values()))
    mac("mtNharmMaxT", sum(x["harm_maxT"] for x in mt["counts"].values()))
    mac("mtNharmRaw", sum(x["harm_raw"] for x in mt["counts"].values()))
    sb = res["subset"]
    for j, jj in (("J1", "jOne"), ("J2", "jTwo")):
        for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL")):
            x = sb[j][m]
            mac(f"{jj}{mm}", f(x["delta"])); mac(f"{jj}{mm}ci", ci(x["ci95"])); mac(f"{jj}{mm}ciNinety", ci(x["ci90"]))
            mac(f"{jj}{mm}v", VSYM[x["verdict"]])
    mins = sb["minimal_equiv_OOF4"]
    mac("minK", len(mins[0]["groups"]) if mins else "--")
    mac("minN", len(mins))
    if mins:
        mac("minGroups", ", ".join(mins[0]["groups"]))
        mac("minVAL", f(mins[0]["d_VAL4"]["delta"])); mac("minVALci", ci(mins[0]["d_VAL4"]["ci90"]))
    keymap = {"LPCA": "LPCA", "ISPA": "ISPA", "LPCA norms": "Norms", "XALL": "XALL", "T3": "Tthree", "CCA": "CCA", "age": "Age"}
    # 08/12: Shapley chính = CONDBASE-01 (liên minh gốc là bộ trộn chỉ biến điều kiện); bản cũ (SUBSET-01) ở ...Old
    cb = json.load(open(EXP / "CONDBASE-01/out/report.json", encoding="utf-8"))
    q = lambda x: f"{x:.2f}".replace("-", "$-$")
    for g, kk in keymap.items():
        for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV")):
            mac(f"sh{kk}{mm}", q(cb["B4_shapley"][g][m]["C"]))
            mac(f"sh{kk}{mm}ci", ci(cb["B4_shapley"][g][m]["C_ci95"]))
            mac(f"sh{kk}{mm}Old", q(sb["shapley"][g][m]["value"]))
        x = res["frozen"]["groups"][g]
        for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL")):
            mac(f"fz{kk}{mm}Fr", f(x[m]["frozen"]["delta"])); mac(f"fz{kk}{mm}Frci", ci(x[m]["frozen"]["ci95"]))
            mac(f"fz{kk}{mm}Re", f(x[m]["refit"]["delta"]))
            mac(f"fz{kk}{mm}Cp", f(x[m]["compensation"]["delta"])); mac(f"fz{kk}{mm}Cpci", ci(x[m]["compensation"]["ci95"]))
    for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV")):
        mac(f"shSum{mm}", f"{cb['B3_sums'][m]['shapley']:.2f}")
        mac(f"shSum{mm}Old", f"{res['subset']['shapley_sum'][m]:.2f}")
    at = res["atten"]
    mac("atN", at["n"]); mac("atRho", p(at["rho"])); mac("atNratio", at["n_ratio"]); mac("atMedRatio", p(at["median_ratio"]))
    # phản biện 02/12: Hình 1a gồm nhánh có luồng chấm lại + đối chứng chỉ đổi seed; nói rõ số của từng loại
    arms48 = {t for v in CATEGORY.values() for t in v}
    n_ctrl = sum(q["category"] == "control" for q in at["points"])
    n_arm = sum(q["tag"] in arms48 for q in at["points"])
    assert n_ctrl + n_arm == at["n"]
    mac("atNctrl", n_ctrl); mac("atNarms", n_arm); mac("atNmiss", len(arms48) - n_arm)
    for fam, ff in (("LPCA", "LPCA"), ("ISPA", "ISPA"), ("T3", "Tthree")):
        if fam in at["median_ratio_family"]:
            mac(f"atMedRatio{ff}", p(at["median_ratio_family"][fam])); mac(f"atN{ff}", at["n_family"][fam])
    # phản biện 01/12 (Bậc 2): tỉ số theo độ lớn, độ nhạy theo lề, tách ô khác giới / cùng giới khi bỏ một họ
    if "median_abs_ratio" in at:
        mac("atMedAbsRatio", p(at["median_abs_ratio"])); mac("atNflip", at["n_flip"])
    if "median_ratio_cut" in at:
        for c, cc in (("0.2", "A"), ("0.5", "B"), ("1.0", "C")):
            mac(f"atMedRatioCut{cc}", p(at["median_ratio_cut"][c])); mac(f"atNratioCut{cc}", at["n_ratio_cut"][c])
        mac("atSeedLPCA", f(at["seed_controls"]["L01"])); mac("atSeedISPA", f(at["seed_controls"]["I01"]))
    if "margin_sens" in res:
        ms = res["margin_sens"]
        for m, mm in (("0.2", "Two"), ("0.3", "Three"), ("0.5", "Five")):
            for v, vv in (("harm", "Harm"), ("help", "Help"), ("equiv", "Equiv"), ("inconcl", "Incon")):
                mac(f"ms{vv}{mm}", ms[m]["OOF4"][v])
    for g, key in (("ISPA", "dropISPA"), ("LPCA", "dropLPCA")):
        x = res["drop_one"][g]
        if "OOF_ng" in x:
            for m, mm in (("OOF_ng", "OOFng"), ("OOF_g", "OOFg")):
                mac(key + mm, f(x[m]["delta"])); mac(key + mm + "ci", ci(x[m]["ci95"]))
    sf = res["extsf"]
    lv = sf["levels"]["base|H7s"]
    mac("sfMSF", p(lv["M_SF"])); mac("sfNg", p(lv["sf/ng"])); mac("sfG", p(lv["sf/g"]))
    for k, kk in (("E1a", "EOa"), ("E1b", "EOb"), ("E2", "ET"), ("E3", "EH"), ("E4", "EF"), ("E7", "ES")):
        x = sf["E"][k]
        mac(f"sf{kk}", f(x["delta"])); mac(f"sf{kk}ci", ci(x["ci95"])); mac(f"sf{kk}dyad", ci(x["ci95_dyad"]))
    hs = sf["H_src"]
    mac("sfHsrc", f(hs["diff"])); mac("sfHsrcci", ci(hs["diff_ci95"])); mac("sfHsrcMAV", f(hs["d_mav_solo"]))
    mac("sfSpearman", f"{min(v['min_spearman'] for v in sf['checks']['K1']['streams'].values()):.4f}")
    # phản biện 02/12: (H7s − ISPA) − H6s = E3 − E1b, chỉ điểm ước lượng (không có CI, không ghi luật trước)
    mac("sfAddIdNoIspa", f(sf["E"]["E3"]["delta"] - sf["E"]["E1b"]["delta"]))
    mac("sfEObOOF", f(sf["E"]["E1b"]["oof4"])); mac("sfEObMAV", f(sf["E"]["E1b"]["mav"]))  # cùng phép so trong miền, chỉ điểm
    # phản biện 02/12: kho người phụ không lọc Hindi; tỉ lệ clip VoxCeleb2 có Hindi hạng nhất (VoxLingua107, mẫu feats_vox2lid)
    lid = EXP / "T3ENC-01/feats_vox2lid"
    if (lid / "voice_lid_probs.npy").exists():
        labels = json.load(open(lid / "lid_labels.json", encoding="utf-8"))
        top = np.load(lid / "voice_lid_probs.npy").argmax(1)
        meta = pd.read_csv(lid / "voice_meta.csv")
        hi = [i for i, x in enumerate(labels) if x.startswith("hi:")][0]
        mac("auxHiPct", f"{100 * (top == hi).mean():.1f}")
        mac("auxLidClips", f"{len(top) / 1000:.0f}k"); mac("auxLidIds", f"{meta['spk'].nunique() / 1000:.1f}k")
    # bậc 3 (01/12): NESTSTACK-01 (bộ trộn lồng hoàn toàn) và SEEDREP-01 (lặp seed học); đọc thẳng score.json của thí nghiệm
    ns_path = EXP / "NESTSTACK-01/out/score.json"
    if ns_path.exists():
        n = json.load(open(ns_path, encoding="utf-8"))
        d = n["nest_minus_cross"]
        mac("nestOOF", f(d["OOF4"]["delta"])); mac("nestOOFci", ci(d["OOF4"]["ci90"]))
        mac("nestMAV", f(d["M_MAV"]["delta"])); mac("nestMAVci", ci(d["M_MAV"]["ci90"]))
        mac("nestFlips", len(n["drop_one_flips_OOF4"]))
        for g, key in (("ISPA", "nestDropISPA"), ("LPCA", "nestDropLPCA")):
            x = n["drop_one"][g]["nested"]["OOF4"]
            mac(key, f(x["delta"])); mac(key + "ci", ci(x["ci95"]))
    sr_path = EXP / "SEEDREP-01/out/score.json"
    if sr_path.exists():
        s = json.load(open(sr_path, encoding="utf-8"))
        mac("seedMaxSD", f"{s['max_sd']:.2f}")
        for c, key in (("L30", "seedLthree"), ("L23", "seedLtwo"), ("C11", "seedC"), ("Q1", "seedQ")):
            if c in s["contrasts"]:
                x = s["contrasts"][c]
                mac(key + "SD", f"{x['sd']:.2f}"); mac(key + "mean", f(x["mean"])); mac(key + "pool", ci(x["pooled_ci95"]))
                mac(key + "seeds", ", ".join(f(q["delta"]) for q in x["per_seed"]))


def write_macros_keep(res, mac, f, p, ci):
    # 02/12: KEEPONLY-01, ablation "chỉ giữ riêng một tổ hợp nhóm luồng" (bộ trộn học lại trên tổ hợp đó).
    # 08/12: số chính lấy từ CONDBASE-01 (logit mất hết luồng giữ lại biến điều kiện; liên minh gốc = bộ trộn chỉ
    # biến điều kiện); trò chơi cũ (KEEPONLY-01 / SUBSET-01) giữ ở các macro ...Old cho câu độ nhạy.
    VSYM = {"harm": r"\vW", "help": r"\vB", "equiv": r"\vE", "inconcl": r"\vI"}
    kp = json.load(open(EXP / "CONDBASE-01/out/report.json", encoding="utf-8"))
    cx = json.load(open(EXP / "CONDBASE-01/out/extra.json", encoding="utf-8"))
    q = lambda x: f"{x:.2f}".replace("-", "$-$")
    keymap = {"LPCA": "LPCA", "ISPA": "ISPA", "LPCA norms": "Norms", "XALL": "XALL", "T3": "Tthree", "CCA": "CCA", "age": "Age"}
    MM = (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL"))

    def put(prefix, x):
        for m, mm in MM:
            d = x["vs_full"][m]
            mac(f"{prefix}{mm}", f(d["delta"])); mac(f"{prefix}{mm}ci", ci(d["ci95"]))
            mac(f"{prefix}{mm}ciNinety", ci(d["ci90"])); mac(f"{prefix}{mm}v", VSYM[d["verdict"]])
            mac(f"{prefix}{mm}eer", p(x["level"][m]["eer"]))
            mac(f"{prefix}{mm}abs", p(abs(d["delta"])))
    for g, kk in keymap.items():
        put(f"kp{kk}", kp["K1"][g])
    for n, nn in (("P", "FamP"), ("I", "FamI"), ("P_age", "FamPage"), ("I_age", "FamIage")):
        put(f"kp{nn}", kp["K2"][n])
    put("kpPair", kp["K3"])
    for n, nn in (("pair_minus_LPCA", "AddISPA"), ("pair_minus_ISPA", "AddLPCA")):
        for m, mm in MM:
            d = kp["K4"][n][m]
            mac(f"kp{nn}{mm}", f(d["delta"])); mac(f"kp{nn}{mm}ci", ci(d["ci95"])); mac(f"kp{nn}{mm}v", VSYM[d["verdict"]])
    # liên minh gốc: bộ trộn chỉ biến điều kiện
    e = kp["B1_empty"]
    full = kp["full"]["OOF4"]["eer"]
    for m, mm in MM:
        mac(f"cbEmpty{mm}", p(e[m]["eer"])); mac(f"cbEmpty{mm}ci", f"[{p(e[m]['ci95'][0])}, {p(e[m]['ci95'][1])}]")
        mac(f"cbEmpty{mm}d", f(e[m]["eer"] - kp["full"][m]["eer"]))
    mac("cbEmptyG", p(e["g_mean"])); mac("cbEmptyNG", p(e["ng_mean"]))
    # ba cách nhìn mỗi nhóm: một mình (so với liên minh gốc), Shapley, bỏ nhóm; tổng và tỉ số
    for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV")):
        v, s = kp["B3_views"][m], kp["B3_sums"][m]
        sfx = "" if m == "OOF4" else "MAV"
        for g, kk in keymap.items():
            mac(f"kv{kk}Alone{sfx}", q(v[g]["alone"])); mac(f"kv{kk}Alone{sfx}Old", q(v[g]["alone_old"]))
        mac(f"kvSumAlone{sfx}", p(s["alone"])); mac(f"kvSumAlone{sfx}Old", p(s["alone_old"]))
        mac(f"kvSumLoo{sfx}", p(s["loo"]))
        mac(f"kvFullValue{sfx}", p(s["shapley"])); mac(f"kvFullValue{sfx}Old", p(s["shapley_old"]))
        mac(f"kvRatioAlone{sfx}", p(s["ratio_alone_shapley"])); mac(f"kvRatioAlone{sfx}Old", p(s["ratio_alone_shapley_old"]))
        mac(f"kvRatioLoo{sfx}", p(s["ratio_loo_shapley"])); mac(f"kvRatioLoo{sfx}Old", f"{s['ratio_loo_shapley_old']:.3f}")
        mac(f"kvRatioAloneLoo{sfx}", f"{s['alone'] / s['loo']:.0f}")
        assert s["order_holds"] and s["top2_C"] == s["top2_old"]
    # φC − φ: phần công Shapley cũ thuộc về biến điều kiện (khoảng nhỏ nhất / lớn nhất trên các nhóm)
    dd = [kp["B4_shapley"][g]["OOF4"]["diff"] for g in keymap]
    mac("shDiffMin", q(min(dd))); mac("shDiffMax", q(max(dd)))
    mac("shDiffAbsLo", p(-max(dd))); mac("shDiffAbsHi", p(-min(dd)))
    mac("shDiffNorms", q(kp["B4_shapley"]["LPCA norms"]["OOF4"]["diff"]))
    mac("shDiffTotal", p(kp["B3_sums"]["OOF4"]["shapley_old"] - kp["B3_sums"]["OOF4"]["shapley"]))
    mac("shTau", f"{kp['B3_sums']['OOF4']['kendall_tau']:.2f}")
    # biên tốt nhất theo cỡ (mô tả) và tập con chứa cả hai cosine (trò chơi mới, CONDBASE-01 extra.json)
    for r in cx["frontier"]:
        k = "One Two Three Four Five Six".split()[r["k"] - 1]
        mac(f"kfr{k}", ", ".join(r["groups"]))
        for m, mm in MM:
            mac(f"kfr{k}{mm}", f(r[f"d_{m}"]))
    assert abs(cx["full"]["OOF4"] - full) < 1e-9
    subs = cx["lattice"]
    both = [r for r in subs if "LPCA" in r["groups"] and "ISPA" in r["groups"]]
    near = [r for r in subs if r["OOF4"] - full < 0.3]
    assert all("LPCA" in r["groups"] and "ISPA" in r["groups"] for r in near)
    mac("kpNsub", len(subs)); mac("kpNboth", len(both)); mac("kpNnear", len(near))
    mac("kpNbothNear", sum(r["OOF4"] - full < 0.3 for r in both))
    pair = kp["K3"]["level"]["OOF4"]["eer"]
    mac("kpSupGain", f(min(r["OOF4"] for r in both) - pair))
    lackL = min(r["OOF4"] for r in subs if "LPCA" not in r["groups"]) - full
    lackI = min(r["OOF4"] for r in subs if "ISPA" not in r["groups"]) - full
    mac("kpBestNoLPCA", f(lackL)); mac("kpBestNoISPA", f(lackI))


def write_macros_fuser(res, mac, f, p, ci):
    # 02/12: FUSERABL-01, ablation thiết kế bộ trộn (mười luồng giữ nguyên, chỉ học lại bộ trộn).
    VSYM = {"harm": r"\vW", "help": r"\vB", "equiv": r"\vE", "inconcl": r"\vI"}
    fa = res["fuserabl"]
    names = {"F1": "ProdI", "F2": "CondI", "F3": "CondP", "F4": "CondAll", "F5": "Pooled", "F6": "GenderI",
             "F7": "AgeI", "w0.3": "Wthree", "w0.4": "Wfour", "w0.6": "Wsix", "w0.7": "Wseven",
             "C0.1": "Csmall", "C10.0": "Clarge", "oracle": "Oracle"}
    MM = (("OOF4", "OOF"), ("M_MAV", "MAV"), ("VAL4", "VAL"), ("OOF4_ng", "Ng"), ("OOF4_g", "G"))
    for part in ("arms", "desc"):
        for k, x in fa[part].items():
            nn = names[k]
            for m, mm in MM:
                d = x[m]
                mac(f"fa{nn}{mm}", f(d["delta"])); mac(f"fa{nn}{mm}ci", ci(d["ci95"]))
                mac(f"fa{nn}{mm}ciNinety", ci(d["ci90"])); mac(f"fa{nn}{mm}v", VSYM[d["verdict"]])
    for m, mm in MM:
        mac(f"faBase{mm}", p(fa["base"][m]))
    # 12/12: ablation bộ trộn dưới thủ tục lồng (NESTFUSER-01; 1 000 lần rút, seed 0)
    nfp = EXP / "NESTFUSER-01/out/report.json"
    if nfp.exists():
        nf = json.load(open(nfp, encoding="utf-8"))
        vv = {"harm": "loss", "help": "gain", "equiv": "equivalent", "inconcl": "inconclusive"}
        for k, kk in (("F3", "Three"), ("F4", "Four"), ("oracle", "Oracle")):
            for m, mm in (("OOF4", "OOF"), ("M_MAV", "MAV")):
                x = nf["variants"][k]
                mac(f"nf{kk}{mm}", f(x["nested"][m]["delta"])); mac(f"nf{kk}{mm}ci", ci(x["nested"][m]["ci95"]))
                mac(f"nf{kk}{mm}x", f(x["cross"][m]["delta"])); mac(f"nf{kk}{mm}v", vv[x["nested"][m]["verdict"]])
        mac("nfMaxDiff", p(nf["read"]["max_abs_nested_minus_cross"]))
        mac("nfNchanged", len(nf["read"]["changed_labels"]))
    # 12/12: trò chơi 128 tập con trên SpeakingFaces (SFSUB-01; 1 000 lần rút theo người mặt + dyadic cho phép so chính)
    ssp = EXP / "SFSUB-01/out/report.json"
    if ssp.exists():
        ss = json.load(open(ssp, encoding="utf-8"))
        vv = {"harm": "loss", "help": "gain", "equiv": "equivalent", "inconcl": "inconclusive"}
        mac("ssFull", p(ss["M_SF"]["full"])); mac("ssEmpty", p(ss["M_SF"]["empty"]))
        mac("ssSumAlone", p(ss["sums"]["alone"]["point"])); mac("ssSumShap", p(ss["sums"]["shapley"]["point"]))
        mac("ssSumLoo", p(ss["sums"]["loo"]["point"]))
        mac("ssRatioAlone", p(ss["sums"]["ratio_alone"]["point"])); mac("ssRatioAloneci", "[{:.2f}, {:.2f}]".format(*ss["sums"]["ratio_alone"]["ci95"]))
        mac("ssRatioLoo", p(ss["sums"]["ratio_loo"]["point"])); mac("ssRatioLooci", "[{:.2f}, {:.2f}]".format(*ss["sums"]["ratio_loo"]["ci95"]))
        tau = ss.get("kendall_tau_shapley_sf_vs_oof4_nested")
        mac("ssTau", p(tau) if tau is not None else "n/a")
        li = ss["interactions"]["LPCA x ISPA"]
        mac("ssIxLI", f(li["delta"])); mac("ssIxLIci", ci(li["ci95"]))
        mac("ssNred", ss["read"]["n_redundant"]); mac("ssNcomp", ss["read"]["n_complementary"])
        G = {"LPCA": "LPCA", "ISPA": "ISPA", "LPCA norms": "Norms", "XALL": "XALL", "T3": "Tthree", "CCA": "CCA", "age": "Age"}
        for g, gg in G.items():
            x = ss["groups"][g]
            mac(f"ss{gg}Alone", f(x["alone"]["delta"])); mac(f"ss{gg}Shap", f(x["shapley"]["delta"]))
            mac(f"ss{gg}Loo", f(x["loo"]["delta"])); mac(f"ss{gg}Looci", ci(x["loo"]["ci95"]))
            mac(f"ss{gg}Loodyad", ci(x["loo"]["ci95_dyad"])); mac(f"ss{gg}Loov", vv[x["loo"]["verdict"]])
            mac(f"ss{gg}Keep", f(x["keep"]["delta"])); mac(f"ss{gg}Keepci", ci(x["keep"]["ci95"]))
            mac(f"ss{gg}Keepv", vv[x["keep"]["verdict"]])
        K = {"LPCA family": "LfamKeep", "identity family": "IfamKeep", "two cosines": "PairKeep",
             "J2 (two cosines + LPCA norms)": "JtwoKeep", "J1 removal (XALL, CCA, age, norms)": "JoneDrop",
             "add ISPA to LPCA": "AddIspa", "add LPCA to ISPA": "AddLpca"}
        for k, kk in K.items():
            x = ss["keep"][k]
            mac(f"ss{kk}", f(x["delta"])); mac(f"ss{kk}ci", ci(x["ci95"])); mac(f"ss{kk}v", vv[x["verdict"]])
            mac(f"ss{kk}dyad", ci(x["ci95_dyad"]))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["macros"]:      # chỉ ghi lại macro từ out/results.json, không tính lại
        r = json.load(open(OUT / "results.json", encoding="utf-8"))
        # phần ISPA-FACTOR-01 đọc lại từ eerpin.json (rẻ; 01/12 thêm Q4 = IF4a qua `EERPIN-01/run.py ispa`)
        ep = json.load(open(EXP / "EERPIN-01/out/eerpin.json", encoding="utf-8"))
        sf = ep["ispa_factor"][METHOD]
        r["ispa_factor"] = {f"{c['arm']}-{c['ref']}": {"question": c["question"], "main": c["main"], **c["H7s"]}
                            for c in sf["contrasts"]}
        r["ispa_factor_checks"] = sf["checks"]
        r["eerpin"]["ispa_changed_main"] = ep["ispa_changed_main"]
        # 02/12: ablation "chỉ giữ một tổ hợp" (KEEPONLY-01), đọc thẳng report.json (rẻ)
        r["keeponly"] = json.load(open(EXP / "KEEPONLY-01/out/report.json", encoding="utf-8"))
        r["keeponly"].pop("lattice", None)
        r["fuserabl"] = json.load(open(EXP / "FUSERABL-01/out/report.json", encoding="utf-8"))
        r["atten"] = atten_block(r)      # 12/12: ATTENFIX-01 (rẻ, đọc out/stream_level.csv)
        json.dump(r, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        write_macros(r)
    else:
        main()
