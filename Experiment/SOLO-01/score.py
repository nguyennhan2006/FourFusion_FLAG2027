"""SOLO-01: chấm theo luật README §4–§6 (viết 29/11, trước khi có kết quả).

    python Experiment/SOLO-01/score.py        # máy; output L0x / IF3 / L01 đã có ở E:/FLAG2027_r01_outputs

H6s = họ RFX một mình (lpca, độ dài z mặt / giọng, tuổi; không ImageBind), H7s = hệ ghép hai họ bỏ ImageBind.
Dùng cell 1–2 notebook 32 và bootstrap / verdict của NLREG-01/score.py.
"""
import importlib.util, json, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
_spec = importlib.util.spec_from_file_location("nlreg_score", ROOT / "Experiment/NLREG-01/score.py")
NL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NL)
NL.OUT = OUT
NL.IS.OUT = OUT
H6S = ["lpca", "rfx_nf", "rfx_nv", "rfx_age"]
MAIN = ("M_MAV", "M_OOF4")
G_CELLS = {"g/v4_en": [("v4_en", "g")], "g/en_ext": [("en_ext", "g")], "g/hi_ext": [("hi_ext", "g")]}


def dcols(measure, a, b, mname):
    """Δ = cột a − cột b (tên cột đầy đủ), cùng định dạng NL.delta."""
    A, R = measure(a, mname), measure(b, mname)
    d = {k: A[k] - R[k] for k in A}
    return {"delta": float(d["point"]), "clean": float(d["clean"]),
            "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
            "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
            "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist(),
            "mde": float(2.8 * np.nanstd(d["face"]))}


def main():
    t0 = time.time()
    ns, H7S, hit = NL.setup()
    system, merged, base = ns["system"], ns["merged"], ns["oof"]
    F1S = [s for s in ns["Z_F1"] if s not in ns["GROUPS"]["ImageBind"]]
    folders = {"L00": ns["base_folders"]["rfx"]}
    for tag in ("L01", "L0x", "IF3"):
        folders[tag] = NL.IS.arm_folder(tag, "rfx")
        assert folders[tag] is not None, f"chưa có output {tag}"
    S = base[["key", "cell", "protocol", "label", "face_person", "voice_person"]].copy()
    dev = {}
    d00 = None
    for tag, folder in folders.items():
        fo = dict(ns["base_folders"])
        fo["rfx"] = folder
        o, d = merged(fo, "oof"), merged(fo, "dev")
        assert (o["key"].to_numpy() == base["key"].to_numpy()).all(), f"{tag}: thứ tự cặp thử khác gốc"   # K2
        d00 = d if d00 is None else d00
        assert (d["key"].to_numpy() == d00["key"].to_numpy()).all(), f"{tag}: thứ tự cặp dev khác"
        h7, h6 = system(o, d, H7S)["H7"], system(o, d, H6S)["H6"]
        S[f"{tag}|H7s"], S[f"{tag}|H6s"], S[f"{tag}|t3"] = h7[0], h6[0], o["lpca"].to_numpy()
        dev[f"H7s({tag})"], dev[f"H6s({tag})"] = h7[1], h6[1]
        if tag == "L00":
            f1 = system(o, d, F1S)["F1"]
            S["F1s|F1s"], dev["F1s"] = f1[0], f1[1]
        print(f"  {tag}: xong ({time.time() - t0:.0f} s)", flush=True)
    S.to_parquet(OUT / "score_systems.parquet", index=False)

    # K1: nối dây với ISPA-FACTOR-01
    ref = pd.read_parquet(ROOT / "Experiment/ISPA-FACTOR-01/out/score_systems.parquet")
    assert (ref["key"].to_numpy() == S["key"].to_numpy()).all()
    k1 = {t: float(np.abs(S[f"{t}|H7s"].to_numpy() - ref[f"{t}|H7s"].to_numpy()).max()) for t in ("L0x", "IF3")}

    NL.IS.MEASURES.update(G_CELLS)
    measure = NL.make_measure(S, NL.boot_table(S, hit))
    res, lines = {"checks": {"K1_max_abs": k1, "K1_pass": max(k1.values()) < 1e-6}}, []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    fmt = lambda x: (f"Δ {x['delta']:+.2f} CI95 [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] dyad [{x['ci95_dyad'][0]:+.2f}, "
                     f"{x['ci95_dyad'][1]:+.2f}] CI90 [{x['ci90'][0]:+.2f}, {x['ci90'][1]:+.2f}] sạch {x['clean']:+.2f} MDE {x['mde']:.2f}")
    say(f"K1 nối dây H7s so với ISPA-FACTOR-01: {k1} → {'ĐẠT' if res['checks']['K1_pass'] else 'TRƯỢT'}")

    # mức tuyệt đối (mô tả)
    res["levels"] = {}
    cols = [f"{t}|{h}" for t in folders for h in ("H7s", "H6s", "t3")] + ["F1s|F1s"]
    for c in cols:
        res["levels"][c] = {}
        for mname in list(MAIN) + ["M_HI"] + list(G_CELLS):
            m = measure(c, mname)
            res["levels"][c][mname] = [float(m["point"])] + np.percentile(m["face"], [2.5, 97.5]).round(3).tolist()
        say(f"mức {c}: " + " | ".join(f"{k} {v[0]:.2f}" for k, v in res["levels"][c].items()))

    # sàn seed theo hệ
    floor = {(h, m): abs(dcols(measure, f"L01|{h}", f"L00|{h}", m)["delta"]) for h in ("H6s", "H7s") for m in MAIN}
    res["floor"] = {f"{h}|{m}": v for (h, m), v in floor.items()}
    say(f"sàn seed: {res['floor']}")

    # S1 chính
    res["S1"] = {}
    for m in MAIN:
        x = dcols(measure, "IF3|H6s", "L0x|H7s", m)
        x["verdict"] = NL.verdict(x, max(floor[("H6s", m)], floor[("H7s", m)]))
        x["noninferior"] = x["ci95"][1] < NL.IS.MARGIN and x["ci95_dyad"][1] < NL.IS.MARGIN
        res["S1"][m] = x
        say(f"S1 H6s(IF3) − H7s(L0x) {m}: {fmt(x)} → {x['verdict']}; không kém hơn (lề 0.3): {x['noninferior']}")
    s1 = res["S1"]
    if all(s1[m]["noninferior"] for m in MAIN):
        res["S1_ket_luan"] = "thay được"
    elif any(s1[m]["verdict"] == "có tác động" and s1[m]["delta"] > 0 for m in MAIN):
        res["S1_ket_luan"] = "kém hơn"
    else:
        res["S1_ket_luan"] = "chưa kết luận"
    say(f"S1 kết luận: {res['S1_ket_luan']}")
    for g in G_CELLS:
        x = dcols(measure, "IF3|H6s", "L0x|H7s", g)
        res["S1"][g] = x
        say(f"  mô tả S1 {g}: {fmt(x)}")

    # S2
    res["S2"] = {}
    for m in list(MAIN) + list(G_CELLS):
        x = dcols(measure, "IF3|H6s", "L0x|H6s", m)
        if m in MAIN:
            x["verdict"] = NL.verdict(x, floor[("H6s", m)])
        res["S2"][m] = x
        say(f"S2 H6s(IF3) − H6s(L0x) {m}: {fmt(x)}" + (f" → {x['verdict']}" if m in MAIN else " (mô tả)"))

    # S3 tỉ lệ khép khoảng cách
    res["S3"] = {}
    for m in MAIN:
        a, b, c = measure("L0x|H6s", m), measure("IF3|H6s", m), measure("L0x|H7s", m)
        den, num = a["face"] - c["face"], a["face"] - b["face"]
        ok = den > 0
        r = num[ok] / den[ok]
        point = (a["point"] - b["point"]) / (a["point"] - c["point"]) if a["point"] > c["point"] else float("nan")
        res["S3"][m] = {"R_solo": float(point), "median": float(np.median(r)) if ok.any() else float("nan"),
                        "ci95": np.percentile(r, [2.5, 97.5]).round(3).tolist() if ok.any() else [np.nan, np.nan],
                        "share_den_pos": float(ok.mean())}
        say(f"S3 R_solo {m}: {point:.2f} (trung vị {res['S3'][m]['median']:.2f}, CI95 {res['S3'][m]['ci95']}, "
            f"mẫu số > 0 ở {ok.mean():.0%} lần rút)")

    # mô tả kèm: Q3 ở mức H7s và bảng dev
    x = dcols(measure, "IF3|H7s", "L0x|H7s", "M_MAV")
    res["Q3_H7s_M_MAV"] = x
    say(f"mô tả H7s(IF3) − H7s(L0x) M_MAV: {fmt(x)} (ISPA-FACTOR-01 Q3: −0.50)")
    res["dev"] = {k: {kk: float(vv) for kk, vv in ns["dev_table"](d00, v).items()} for k, v in dev.items()}
    for k, v in res["dev"].items():
        say(f"dev {k}: " + " · ".join(f"{kk} {vv:.2f}" for kk, vv in v.items()))
    say(f"({time.time() - t0:.0f} s)")
    (OUT / "score_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
