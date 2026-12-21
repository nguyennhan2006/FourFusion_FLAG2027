"""ISPA-FACTOR-01: chấm các nhánh ở mức hệ theo luật README §4–§5 (viết 29/11, trước khi có kết quả).

    python Experiment/ISPA-FACTOR-01/score.py            # máy; nhánh chưa có output thì bỏ qua

Dựng lại H7 / H7s bằng cell 1–2 của notebook 32 (như TRANSPORT-01/dump_h7.py): bảng luồng gốc là đối chứng ABL-01 (I00, L00,
X00, relay abl); nhánh thay đúng bảng của đầu học đó (21 → `ca`, 20 → `rfx`). Output nhánh tìm ở
E:/FLAG2027_r01_outputs/*/abl_<TAG>/. Ra out/score.json, out/score_report.txt, out/score_systems.parquet (điểm từng cặp).
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
OUTPUTS = Path("E:/FLAG2027_r01_outputs")
DATA_ROOT = Path("E:/FLAG2027_r01_score_root")
LINKS = {"feats": "E:/FLAG2027_r01_relay/feats/merged", "streams": "E:/FLAG2027_r01_relay/streams/merged",
         "abl": "E:/FLAG2027_r01_relay/abl/merged", "hindi": "E:/FLAG2027_r01_hindi"}
N_BOOT, SEED, MARGIN = 1000, 0, 0.3
MAV4 = [("en_ext", "ng"), ("en_ext", "g"), ("hi_ext", "ng"), ("hi_ext", "g")]
HI = [("hi_ext", "ng"), ("hi_ext", "g")]
OOF4 = [("v4_en", "ng"), ("v4_en", "g"), ("en_ext", "ng"), ("en_ext", "g")]
MEASURES = {"M_MAV": MAV4, "M_HI": HI, "M_OOF4": OOF4}
CELLS = sorted(set(MAV4 + HI + OOF4))
HEAD = {"21": "ca", "20": "rfx"}
ARMS = {  # tag -> notebook (ABL-01 controls + ISPA-FACTOR-01 arms)
    "I00": "21", "I01": "21", "L00": "20", "L01": "20",
    "IF0f": "21", "IF0": "21", "IF1": "21", "IF2": "21", "IF4a": "21", "IF4cU": "21", "IF4b": "21", "IF4cH": "21",
    "L0f": "20", "L0x": "20", "IF3": "20"}
# (nhánh, tham chiếu, thước đo chính, câu hỏi)
CONTRASTS = [
    ("IF0f", "I00", "M_OOF4", "kiểm nối dây 21"), ("L0f", "L00", "M_OOF4", "kiểm nối dây 20"),
    ("IF0", "IF0f", "M_MAV", "mô tả: bỏ người phụ trùng (21)"), ("L0x", "L00", "M_MAV", "mô tả: bỏ người phụ trùng (20)"),
    ("IF2", "IF0", "M_MAV", "Q1 tỉ trọng người có nhãn"), ("IF1", "IF0", "M_MAV", "Q2 khối encoder"),
    ("IF3", "L0x", "M_MAV", "Q3 LPCA có lô người có nhãn"),
    ("IF4a", "IF0", "M_HI", "Q4 Urdu → Hindi chưa nghe"), ("IF0", "IF4cU", "M_MAV", "Q4 phân rã: file tiếng Anh v1 khác nhau"),
    ("IF4a", "IF4cU", "M_HI", "Q4 phân rã: file Urdu so với lặp"),
    ("IF4b", "IF0", "M_HI", "Q4' Hindi đã nghe"), ("IF4b", "IF4cH", "M_HI", "Q4' so với lặp tiếng Anh v2"),
    ("IF0", "IF4cH", "M_MAV", "Q4' phân rã: file tiếng Anh v2 khác nhau"),
    ("I01", "I00", "M_MAV", "sàn seed 21"), ("L01", "L00", "M_MAV", "sàn seed 20"),
]


def ensure_root():
    DATA_ROOT.mkdir(exist_ok=True)
    for name, target in LINKS.items():
        link = DATA_ROOT / name
        if not link.exists():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(Path(target))], check=True, capture_output=True)


def load_nb32():
    os.environ["DATA_ROOT"] = str(DATA_ROOT)
    src_path = ROOT / "kaggle/clean_nb/src/32_aninfo.py"
    src = src_path.read_text(encoding="utf-8")
    code = src[:src.index("# ## Cell 3.")]
    code = code.replace('OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_32")',
                        f'OUT = Path(r"{OUT / "nb32"}")')
    ns = {"__name__": "nb32"}
    exec(compile(code, str(src_path), "exec"), ns)
    return ns


def arm_folder(tag, head):
    hits = sorted(OUTPUTS.glob(f"*/abl_{tag}/streams_{head}_oof.csv"))
    # bỏ thư mục smoke (5 bước học, cùng tên nhánh); trước 29/11 17:30 thiếu dòng này, không ảnh hưởng các nhánh ISPA-FACTOR-01
    # 13/12: bỏ cả lượt chạy lại SpeakingFaces (slug `-r01-sf-`, từ 05/12): tên xếp sau nên sorted()[-1] chọn nhầm
    # (IF2: <account>__flag-2027-r01-sf-if2-r2 thay <account>__flag-2027-ifac-if2); số trong bài (eerpin.json 01/12) không bị
    hits = [h for h in hits if (h.parent / f"streams_{head}_dev.csv").exists() and "smoke" not in h.parent.parent.name
            and "-r01-sf-" not in h.parent.parent.name]
    return hits[-1].parent if hits else None


def eer_w(s, y, w):
    o = np.argsort(-s, kind="stable")
    y, w = y[o], w[o]
    pos, neg = (w * y).sum(), (w * (1 - y)).sum()
    if pos <= 0 or neg <= 0:
        return np.nan
    tp, fp = np.cumsum(w * y) / pos, np.cumsum(w * (1 - y)) / neg
    i = np.argmin(np.abs((1 - tp) - fp))
    return 100 * ((1 - tp[i]) + fp[i]) / 2


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ensure_root()
    ns = load_nb32()
    system, merged, base_folders, ALL, GROUPS = ns["system"], ns["merged"], ns["base_folders"], ns["ALL_STREAMS"], ns["GROUPS"]
    assert ns["use_arm_controls"], "relay abl phải có I00 / L00 / X00"
    base = ns["oof"]
    H7S = [s for s in ALL if s not in GROUPS["ImageBind"]]
    NOISPA = [s for s in H7S if s != "ca"]
    print(f"cell 1–2 notebook 32 xong ({time.time() - t0:.0f} s); H7s = {H7S}", flush=True)

    hit = set(json.load(open(OUT / "aux_exclude.json", encoding="utf-8"))["labelled_hit"])
    cache = OUT / "score_systems.parquet"
    S = pd.read_parquet(cache) if cache.exists() else base[["key", "cell", "protocol", "label", "face_person", "voice_person"]].copy()
    assert (S["key"].to_numpy() == base["key"].to_numpy()).all()
    found = {}
    for tag, nb in ARMS.items():
        head = HEAD[nb]
        folder = base_folders[head] if tag in ("I00", "L00") else arm_folder(tag, head)
        if folder is None:
            print(f"  {tag}: chưa có output", flush=True)
            continue
        found[tag] = str(folder)
        need = [f"{tag}|H7", f"{tag}|H7s"] + ([f"{tag}|noISPA", f"{tag}|H7s_ref"] if nb == "20" else [])
        if all(c in S.columns for c in need):
            continue
        fo = dict(base_folders)
        fo[head] = folder
        o, d = merged(fo, "oof"), merged(fo, "dev")
        assert (o["key"].to_numpy() == base["key"].to_numpy()).all(), f"{tag}: thứ tự cặp thử khác gốc"
        S[f"{tag}|H7"] = system(o, d, ALL)["H7"][0]
        S[f"{tag}|H7s"] = system(o, d, H7S)["H7"][0]
        if nb == "20":
            S[f"{tag}|noISPA"] = system(o, d, NOISPA)["H7"][0]
            S[f"{tag}|H7s_ref"] = S[f"{tag}|H7s"]
        S.to_parquet(cache, index=False)
        print(f"  {tag}: dựng H7 / H7s ({time.time() - t0:.0f} s)", flush=True)

    # Bộ mẫu bootstrap dùng chung: theo người mặt (chính) và dyadic (mặt × giọng độc lập), theo từng ô.
    rng = np.random.default_rng(SEED)
    B = {}
    for c, p in CELLS:
        m = ((S["cell"] == c) & (S["protocol"] == p)).to_numpy()
        fp, vp = S.loc[m, "face_person"].to_numpy(), S.loc[m, "voice_person"].to_numpy()
        P = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(range(len(P)), index=P)
        fi, vi = ix[fp].to_numpy(), ix[vp].to_numpy()
        Fp = np.unique(fp)
        fx = pd.Series(range(len(Fp)), index=Fp)[fp].to_numpy()
        face_draw = rng.multinomial(len(Fp), np.full(len(Fp), 1 / len(Fp)), size=N_BOOT)[:, fx].astype(float)
        d1 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=N_BOOT)
        d2 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=N_BOOT)
        dyad = (d1[:, fi] * d2[:, vi]).astype(float)
        clean = ~(np.isin(fp, list(hit)) | np.isin(vp, list(hit)))
        B[(c, p)] = dict(m=m, y=S.loc[m, "label"].to_numpy(float), face=face_draw, dyad=dyad, clean=clean)

    memo = {}

    def cell_eers(col, c, p):
        k = (col, c, p)
        if k not in memo:
            b, s = B[(c, p)], S[col].to_numpy(float)[B[(c, p)]["m"]]
            memo[k] = dict(point=eer_w(s, b["y"], np.ones(len(s))),
                           clean=eer_w(s[b["clean"]], b["y"][b["clean"]], np.ones(int(b["clean"].sum()))),
                           face=np.array([eer_w(s, b["y"], w) for w in b["face"]]),
                           dyad=np.array([eer_w(s, b["y"], w) for w in b["dyad"]]))
        return memo[k]

    def measure(col, mname):
        parts = [cell_eers(col, c, p) for c, p in MEASURES[mname]]
        return {k: np.mean([x[k] for x in parts], axis=0) for k in ("point", "clean", "face", "dyad")}

    def delta(a, r, mname, system_name="H7s"):
        A, R = measure(f"{a}|{system_name}", mname), measure(f"{r}|{system_name}", mname)
        d = {k: A[k] - R[k] for k in A}
        return {"delta": float(d["point"]), "clean": float(d["clean"]),
                "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
                "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
                "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist(),
                "mde": float(2.8 * np.nanstd(d["face"]))}

    def floor(nb, mname):
        a, r = ("I01", "I00") if nb == "21" else ("L01", "L00")
        return abs(delta(a, r, mname)["delta"]) if {a, r} <= set(found) else 0.142

    def verdict(x, fl):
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

    res = {"found": found, "contrasts": [], "checks": {}}
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    say(f"Nhánh có output: {', '.join(found)}")
    for a, r, main_m, q in CONTRASTS:
        if not {a, r} <= set(found):
            continue
        nb = ARMS[a]
        row = {"arm": a, "ref": r, "question": q, "main": main_m, "H7s": {}, "H7": {}}
        for mname in MEASURES:
            fl = floor(nb, mname)
            x = delta(a, r, mname)
            x["floor"], x["verdict"] = fl, verdict(x, fl)
            row["H7s"][mname] = x
            row["H7"][mname] = delta(a, r, mname, "H7")
        res["contrasts"].append(row)
        x = row["H7s"][main_m]
        say(f"{a} − {r} [{q}] {main_m} (H7s): Δ {x['delta']:+.2f} CI95 [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] "
            f"dyad [{x['ci95_dyad'][0]:+.2f}, {x['ci95_dyad'][1]:+.2f}] CI90 [{x['ci90'][0]:+.2f}, {x['ci90'][1]:+.2f}] "
            f"sạch {x['clean']:+.2f} MDE {x['mde']:.2f} sàn {x['floor']:.3f} → {x['verdict']}")
        for mname in MEASURES:
            if mname != main_m:
                y = row["H7s"][mname]
                say(f"      {mname}: Δ {y['delta']:+.2f} [{y['ci95'][0]:+.2f}, {y['ci95'][1]:+.2f}] → {y['verdict']}")
        h = row["H7"]["M_OOF4"]
        say(f"      H7 đầy đủ OOF4: Δ {h['delta']:+.2f} [{h['ci95'][0]:+.2f}, {h['ci95'][1]:+.2f}]")

    # Kiểm trước khi đọc (§5)
    chk = res["checks"]
    for a, r in (("IF0f", "I00"), ("L0f", "L00")):
        if {a, r} <= set(found):
            d = delta(a, r, "M_OOF4", "H7")["delta"]
            chk[f"wiring_{a}"] = {"delta_oof4_H7": d, "pass": abs(d) <= 0.3}
    def diag(tag, name):
        f = Path(found.get(tag, "")) / name
        return pd.read_csv(f) if tag in found and f.exists() else None
    d0, d2 = diag("IF0", "diag_ca.csv"), diag("IF2", "diag_ca.csv")
    if d0 is not None and d2 is not None:
        s0, s2 = d0["share_main"].median(), d2["share_main"].median()
        chk["manip_IF2"] = {"share_main_IF0": s0, "share_main_IF2": s2, "pass": s2 <= 0.5 * s0}
    d3 = diag("IF3", "diag_rfx.csv")
    if d3 is not None:
        chk["manip_IF3"] = {"share_lab": d3["share_lab"].median(), "pass": d3["share_lab"].median() >= 0.10}
    for a, b in (("IF4a", "IF4cU"), ("IF4b", "IF4cH")):
        ra, rb = diag(a, "swap_rows.csv"), diag(b, "swap_rows.csv")
        if ra is not None and rb is not None:
            chk[f"swap_{a}_{b}"] = {"rows_a": len(ra), "rows_b": len(rb),
                                    "pass": len(ra) == len(rb) and (np.sort(ra["row"]) == np.sort(rb["row"])).all()}
    # Q3: tỉ lệ phục hồi R
    if {"IF3", "L0x"} <= set(found):
        for mname in ("M_MAV", "M_OOF4"):
            nl, ni, hl = (measure(f"{t}|{s}", mname) for t, s in (("L0x", "noISPA"), ("IF3", "noISPA"), ("L0x", "H7s")))
            num, den = nl["point"] - ni["point"], nl["point"] - hl["point"]
            nb_ = nl["face"] - ni["face"]
            chk[f"R_{mname}"] = {"R": float(num / den) if den else None, "numerator": float(num), "denominator": float(den),
                                 "numerator_ci95": np.nanpercentile(nb_, [2.5, 97.5]).round(3).tolist()}
    for k, v in chk.items():
        say(f"kiểm {k}: {v}")
    say(f"({time.time() - t0:.0f} s)")
    (OUT / "score_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
