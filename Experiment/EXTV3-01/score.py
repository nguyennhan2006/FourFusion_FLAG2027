"""EXTV3-01: chấm theo luật README §6–§8 (viết 12/12, trước khi có đặc trưng hay điểm v3 nào).

    python Experiment/EXTV3-01/score.py          # v3: EER chính thức, 10 000 lần rút seed 1 (README §6)
    python Experiment/EXTV3-01/score.py --sf     # kiểm nối dây: SpeakingFaces, 1 000 lần seed 0, phải trùng
                                                 # Experiment/EERPIN-01/out/extsf_official/score.json

Khuôn Experiment/EXTSF-01/score.py (hệ dựng bằng cell 1–2 notebook 32, sàn, bảng E, H_src), ước lượng EER chính thức
như EERPIN-01/extsf_official.py. Khác: (1) bộ rút giữ vectơ đếm theo người và dựng trọng số từng khúc (cùng thứ tự gọi
rng như NLREG-01 boot_table, nên cùng bộ rút), vì ma trận trọng số đủ 10 000 × số cặp quá lớn; (2) chỉ tính khoảng
bootstrap ở thước đo được đọc (M_V3 và các thước đo con); M_MAV / M_OOF4 "cùng lượt" chỉ in điểm; (3) K2 so hai video
khác nhau của cùng người (v3 không có phiên), ngưỡng 15 %; K3 ≥ 25 người.
Đầu vào v3: output 9 nhánh ở E:/FLAG2027_r01_v3/outputs/<owner>__flag-2027-r01-v3-<tag>*/ (tách khỏi E:/FLAG2027_r01_outputs
để arm_folder() không lấy nhầm), relay đặc trưng E:/FLAG2027_r01_relay/v3feats/merged/v3feats (có oof_trials_v3.csv).
"""
import argparse, importlib.util, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

_spec = importlib.util.spec_from_file_location("extsf_score", ROOT / "Experiment/EXTSF-01/score.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)
NL, IS = X.NL, X.IS
HEAD, INDOMAIN, SOLO_E4_MAV = X.HEAD, X.INDOMAIN, X.SOLO_E4_MAV
BASE_CELLS = sorted(set(IS.CELLS) - set(X.SF_CELLS))
CH = 500                     # số lần rút mỗi khúc khi dựng trọng số

V3_FEATS = Path("E:/FLAG2027_r01_relay/v3feats/merged/v3feats")
CFG = {
    "v3": dict(split="v3", out=HERE / "out", n=10000, seed=1, prefix="flag-2027-r01-v3-", outputs=Path("E:/FLAG2027_r01_v3/outputs"),
               trials=V3_FEATS / "oof_trials_v3.csv", feats=V3_FEATS, k2_thr=15.0, k3_persons=25,
               measures={"M_V3": [("v3_en", "ng"), ("v3_en", "g"), ("v3_de", "ng"), ("v3_de", "g")],
                         "M_V3-En": [("v3_en", "ng"), ("v3_en", "g")], "M_V3-De": [("v3_de", "ng"), ("v3_de", "g")],
                         "v3_en/ng": [("v3_en", "ng")], "v3_en/g": [("v3_en", "g")],
                         "v3_de/ng": [("v3_de", "ng")], "v3_de/g": [("v3_de", "g")]},
               main="M_V3", cells_report=("v3_en/ng", "v3_en/g", "v3_de/ng", "v3_de/g"), boot=("M_V3", "M_V3-En", "M_V3-De")),
    "sf": dict(split="sf", out=ROOT / "Experiment/EXTV3-01/out/wiring_sf", n=1000, seed=0, prefix="flag-2027-r01-sf-",
               outputs=X.SF_OUT, trials=X.SF_DIR / "oof_trials_sf.csv", feats=X.SF_FEATS, k2_thr=10.0, k3_persons=120,
               measures={"M_SF": [("sf_en", "ng"), ("sf_en", "g")], "sf/ng": [("sf_en", "ng")], "sf/g": [("sf_en", "g")]},
               main="M_SF", cells_report=("sf/ng", "sf/g"), boot=("M_SF",)),
}
ALL_V3 = {"M_V3all": [("v3all_en", "ng"), ("v3all_en", "g"), ("v3all_de", "ng"), ("v3all_de", "g")]}   # độ nhạy mọi người (§3)

if os.environ.get("EXTV3_KAGGLE") == "1":
    # Notebook 57 (Kaggle CPU): mã + đầu vào máy nằm trong bộ chấm (ROOT.parent: repo/, outputs/, sf/, sf_outputs/, dựng bằng
    # make_kit.py); relay và output nhánh v3 gắn vào /kaggle/input. Cùng phép tính như ở máy.
    IN, KIT, WORK = Path("/kaggle/input"), ROOT.parent, Path("/kaggle/working")

    def ds(name):
        hits = [p for d in (1, 2, 3, 4) for p in IN.glob("/".join(["*"] * d)) if p.is_dir() and p.name == name]
        assert hits, f"chưa gắn {name}"
        return hits[0]
    score_root = Path("/tmp/score_root")      # ngoài output; như E:/FLAG2027_r01_score_root: chỉ bốn relay, không thấy output nhánh v3
    score_root.mkdir(exist_ok=True)
    for _n in ("flag2027-r01-feats-p", "flag2027-r01-streams-p", "flag2027-r01-abl-p", "flag2027-r01-hindi-p"):
        if not (score_root / _n).exists():
            (score_root / _n).symlink_to(ds(_n))
    IS.DATA_ROOT, IS.OUTPUTS = score_root, KIT / "outputs"
    IS.ensure_root = lambda: None

    def _load_nb32():
        os.environ["DATA_ROOT"] = str(IS.DATA_ROOT)
        src_path = ROOT / "kaggle/clean_nb/src/32_aninfo.py"
        code = src_path.read_text(encoding="utf-8")
        code = code[:code.index("# ## Cell 3.")]
        code = code.replace('OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_32")',
                            f'OUT = Path(r"{IS.OUT / "nb32"}")')
        old = 'os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]'
        assert code.count(old) == 1
        code = code.replace(old, 'os.environ.get("FEATURE_ROOT", "")) if r]')   # như ở máy: chỉ DATA_ROOT
        ns = {"__name__": "nb32"}
        exec(compile(code, str(src_path), "exec"), ns)
        return ns
    IS.load_nb32 = _load_nb32
    X.SF_DIR, X.SF_OUT = KIT / "sf", KIT / "sf_outputs"
    CFG["sf"].update(out=WORK / "out/wiring_sf", outputs=X.SF_OUT, trials=X.SF_DIR / "oof_trials_sf.csv")
    CFG["v3"].update(out=WORK / "out/v3", outputs=IN)
    try:
        X.SF_FEATS = CFG["sf"]["feats"] = ds("flag2027-r01-sffeats-p")
    except AssertionError:
        pass
    try:
        V3_FEATS = ds("flag2027-r01-v3feats-p")
        CFG["v3"].update(feats=V3_FEATS, trials=next(V3_FEATS.rglob("oof_trials_v3.csv")))
    except (AssertionError, StopIteration):
        pass
# Kiểm nối dây: 1e-9 khi cùng máy với EERPIN-01 / SFSUB-01. Trên Kaggle (numpy khác, BLAS khác) bộ trộn F1s của một fold
# chọn khác ở một điểm gần hoà (README §5), nên notebook 57 đặt dung sai theo EER.
WIRE_TOL = float(os.environ.get("EXTV3_WIRE_TOL", "1e-9"))
if os.environ.get("EXTV3_NBOOT"):                 # chỉ cho smoke: ít lần rút, bỏ kiểm nối dây
    for _c in CFG.values():
        _c["n"] = int(os.environ["EXTV3_NBOOT"])


def boot_table(S, hit):
    """Như NLREG-01 boot_table (cùng rng, cùng thứ tự gọi), nhưng giữ vectơ đếm; trọng số dựng khi cần."""
    rng = np.random.default_rng(IS.SEED)
    B = {}
    for c, p in IS.CELLS:
        m = ((S["cell"] == c) & (S["protocol"] == p)).to_numpy()
        fp, vp = S.loc[m, "face_person"].to_numpy(), S.loc[m, "voice_person"].to_numpy()
        P = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(range(len(P)), index=P)
        fi, vi = ix[fp].to_numpy(), ix[vp].to_numpy()
        Fp = np.unique(fp)
        fx = pd.Series(range(len(Fp)), index=Fp)[fp].to_numpy()
        face = rng.multinomial(len(Fp), np.full(len(Fp), 1 / len(Fp)), size=IS.N_BOOT)
        d1 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=IS.N_BOOT)
        d2 = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=IS.N_BOOT)
        clean = ~(np.isin(fp, list(hit)) | np.isin(vp, list(hit)))
        B[(c, p)] = dict(m=m, y=S.loc[m, "label"].to_numpy(float), face=(face, fx), dyad=(d1, fi, d2, vi), clean=clean)
    return B


def eer_boot(s, y, draws, kind):
    out = []
    for a in range(0, IS.N_BOOT, CH):
        if kind == "face":
            cnt, fx = draws
            W = cnt[a:a + CH][:, fx].astype(float)
        else:
            d1, fi, d2, vi = draws
            W = (d1[a:a + CH][:, fi] * d2[a:a + CH][:, vi]).astype(float)
        out.append(estim.eer_w(s, y, W, "official"))
    return np.concatenate(out)


def make_measure(S, B):
    memo = {}

    def cell(col, c, p, key):
        k = (col, c, p, key)
        if k not in memo:
            b = B[(c, p)]
            s = S[col].to_numpy(float)[b["m"]]
            if key == "point":
                memo[k] = estim.eer_w(s, b["y"], None, "official")
            elif key == "clean":
                memo[k] = estim.eer_w(s[b["clean"]], b["y"][b["clean"]], None, "official")
            else:
                memo[k] = eer_boot(s, b["y"], b[key], key)
        return memo[k]

    def measure(col, mname, keys=("point", "clean", "face", "dyad")):
        return {k: np.mean([cell(col, c, p, k) for c, p in IS.MEASURES[mname]], axis=0) for k in keys}
    return measure


def dcols(measure, a, b, mname, boot=True):
    keys = ("point", "clean", "face", "dyad") if boot else ("point",)
    A, R = measure(a, mname, keys), measure(b, mname, keys)
    d = {k: A[k] - R[k] for k in keys}
    if not boot:
        return {"delta": float(d["point"])}
    return {"delta": float(d["point"]), "clean": float(d["clean"]),
            "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
            "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
            "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist(),
            "mde": float(2.8 * np.nanstd(d["face"]))}


def label_of(k, x, v):
    if v == "có tác động":
        return "tái lập" if np.sign(x["delta"]) == INDOMAIN[k] else "trái chiều"
    return "tương đương" if v.startswith("không tác động") else "chưa kết luận"


def eer_single(s, y, w):
    return float(estim.eer_w(s, y, np.atleast_2d(np.asarray(w, float)), "official")[0])


def arm_folder(cfg, tag, head):
    # máy: <outputs>/<owner>__<slug>/abl_<TAG>/; Kaggle: dataset flag2027-r01-v3abl-p giữ <owner>__<slug>/abl_<TAG>/
    pat = f"abl_{tag}/streams_{head}_oof.csv"
    hits = sorted(p for d in range(1, 7) for p in cfg["outputs"].glob("/".join(["*"] * d) + "/" + pat)   # Kaggle: dataset v3abl-p sâu tới 5
                  if f"{cfg['prefix']}{tag.lower()}" in str(p).replace("\\", "/") and "smoke" not in str(p)
                  and (p.parent / f"streams_{head}_dev.csv").exists())
    return hits[-1].parent if hits else None


def load_feat(cfg, kind, name):
    hits = sorted(cfg["feats"].rglob(f"{kind}_{name}/{kind}_{name}.npy"))
    if not hits:
        raise FileNotFoundError(name)
    X_ = np.load(hits[0])
    idx = pd.read_csv(hits[0].parent / ("faces_index.csv" if kind == "face" else "voices_index.csv"))
    keep = (idx["split"] == cfg["split"]).to_numpy()
    return X_[keep], idx[keep].reset_index(drop=True)


def k2_video(cfg, kind, name, trials, rng):
    """v3: EER cùng người khác video (dương, 50 cặp mỗi người) so với khác người cùng giới (âm, từ các cặp g nhãn 0)."""
    X_, idx = load_feat(cfg, kind, name)
    X_ = X_ / np.linalg.norm(X_, axis=1, keepdims=True)
    idx["video"] = idx["relpath"].str.split("/").str[5]
    rows_of = {p: g for p, g in idx.groupby("person")}
    pos, neg = [], []
    for p, g in rows_of.items():
        vids = g["video"].unique()
        if len(vids) < 2:
            continue
        for _ in range(50):
            va, vb = rng.choice(vids, 2, replace=False)
            pos.append((rng.choice(g.index[g["video"] == va]), rng.choice(g.index[g["video"] == vb])))
    g0 = trials[(trials["protocol"] == "g") & (trials["label"] == 0)][["face_person", "voice_person"]].drop_duplicates()
    for fp, vp in g0.itertuples(index=False):
        if fp in rows_of and vp in rows_of:
            neg.append((rng.choice(rows_of[fp].index), rng.choice(rows_of[vp].index)))
    pr = np.array(pos + neg)
    s = np.einsum("ij,ij->i", X_[pr[:, 0]], X_[pr[:, 1]])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    ok = np.isfinite(s)
    return float(estim.eer_w(s[ok], y[ok], None, "official")), len(pos), len(neg)


def main(mode):
    cfg = CFG[mode]
    t0 = time.time()
    OUT = cfg["out"]
    OUT.mkdir(parents=True, exist_ok=True)
    NL.OUT = IS.OUT = X.OUT = OUT
    IS.N_BOOT, IS.SEED = cfg["n"], cfg["seed"]
    IS.eer_w = eer_single                         # K1 M_OOF4 và mọi điểm còn lại: EER chính thức (như EERPIN-01)
    trials = pd.read_csv(cfg["trials"])
    measures = dict(cfg["measures"])
    has_all = mode == "v3" and trials["cell"].str.startswith("v3all").any()
    if has_all:
        measures.update(ALL_V3)
    test_cells = sorted({c for v in measures.values() for c in v})
    IS.CELLS = sorted(set(BASE_CELLS + test_cells))
    IS.MEASURES.update(measures)
    ns, H7S, hit = NL.setup()
    ns["oof_trials"] = pd.concat([ns["oof_trials"], trials], ignore_index=True)   # merged() đọc biến toàn cục này
    system, merged = ns["system"], ns["merged"]
    test_names = sorted({c for c, _ in test_cells})
    res, lines = {"mode": mode, "n_boot": IS.N_BOOT, "seed": IS.SEED, "estimator": "official", "checks": {}}, []
    say = lambda s="": (print(s, flush=True), lines.append(s))

    F = {t: arm_folder(cfg, t, h) for t, h in HEAD.items()}
    miss = [t for t, f in F.items() if f is None]
    assert not miss, f"chưa có output của {miss}"
    base_t = {"rfx": F["L00"], "ca": F["I00"], "f1": F["X00"]}
    base_or = dict(ns["base_folders"])
    orig = lambda tag, head: X.orig_folder(ns, tag, head)

    # ---- K1: thêm dữ liệu chấm không đổi phần học ----
    k1 = {}
    for tag, head in HEAD.items():
        fn = f"streams_{head}_oof.csv"
        a, b = pd.read_csv(orig(tag, head) / fn), pd.read_csv(F[tag] / fn)
        m = a.merge(b, on="key", suffixes=("_o", "_s"))
        cols = [c[:-2] for c in m.columns if c.endswith("_o") and c[:-2] + "_s" in m.columns
                and m[c].dtype.kind == "f" and c[:-2] not in ("label", "fold", "same_gender")]
        rho = {c: float(spearmanr(m[c + "_o"], m[c + "_s"], nan_policy="omit")[0]) for c in cols}
        k1[tag] = {"rows_orig": len(a), "rows_matched": len(m), "min_spearman": min(rho.values()) if rho else float("nan"),
                   "worst": min(rho, key=rho.get) if rho else None}
    sets = {"base": {}, "L01": {"rfx": F["L01"]}, "L0x": {"rfx": F["L0x"]}, "IF3": {"rfx": F["IF3"]},
            "I01": {"ca": F["I01"]}, "IF0": {"ca": F["IF0"]}, "IF2": {"ca": F["IF2"]}}
    sets_or = {"base": {}, **{t: {HEAD[t]: orig(t, HEAD[t])} for t in ("L01", "L0x", "IF3", "I01", "IF0", "IF2")}}
    tables, k1h = {}, {}
    for name in sets:
        o, d = merged({**base_t, **sets[name]}, "oof"), merged({**base_t, **sets[name]}, "dev")
        oo, do = merged({**base_or, **sets_or[name]}, "oof"), merged({**base_or, **sets_or[name]}, "dev")
        tables[name] = (o, d)
        old = ~o["cell"].isin(test_names).to_numpy()
        h_t, h_or = system(o, d, H7S)["H7"][0], system(oo, do, H7S)["H7"][0]
        k1h[name] = X.oof4_point(o[old].reset_index(drop=True), h_t[old]) - X.oof4_point(oo, h_or)
        print(f"  K1 {name}: ΔH7s M_OOF4 {k1h[name]:+.3f} ({time.time() - t0:.0f} s)", flush=True)
    k1_pass = all(v["min_spearman"] >= 0.99 for v in k1.values()) and all(abs(v) <= 0.3 for v in k1h.values())
    res["checks"]["K1"] = {"streams": k1, "dH7s_OOF4": k1h, "pass": bool(k1_pass)}
    say("K1 Spearman nhỏ nhất theo nhánh: " + ", ".join(f"{t} {v['min_spearman']:.4f} ({v['worst']})" for t, v in k1.items()))
    say(f"K1 ΔH7s M_OOF4 ({mode} − gốc): " + ", ".join(f"{k} {v:+.3f}" for k, v in k1h.items()) + f" → {'ĐẠT' if k1_pass else 'TRƯỢT'}")

    # ---- K2, K3 ----
    rng = np.random.default_rng(0)
    k2 = X.k2_eer if mode == "sf" else (lambda kind, name, tr, r: k2_video(cfg, kind, name, tr, r))
    k2v, npv, nnv = k2("voice", "ecapa_btc", trials, rng)
    k2f, npf, nnf = k2("face", "vggface", trials, rng)
    k2_pass = k2v <= cfg["k2_thr"] and k2f <= cfg["k2_thr"]
    res["checks"]["K2"] = {"voice_ecapa_btc": k2v, "face_vggface": k2f, "pairs_voice": [npv, nnv], "pairs_face": [npf, nnf],
                           "threshold": cfg["k2_thr"], "pass": bool(k2_pass)}
    say(f"K2 EER khác {'phiên' if mode == 'sf' else 'video'}: giọng ecapa_btc {k2v:.2f} % ({npv} dương / {nnv} âm), "
        f"mặt vggface {k2f:.2f} % → {'ĐẠT' if k2_pass else 'TRƯỢT'}")
    o0 = tables["base"][0]
    tm = o0["cell"].isin(test_names).to_numpy()
    streams = [s for s in ns["ALL_STREAMS"] if s in o0.columns]
    finite = {n: float(np.isfinite(t[0].loc[t[0]["cell"].isin(test_names).to_numpy(), streams].to_numpy(float)).all(axis=1).mean())
              for n, t in tables.items()}
    main_cells = sorted({c for c, _ in measures[cfg["main"]]})
    persons = trials.loc[trials["cell"].isin(main_cells), "face_person"].nunique()
    cover = {}
    for kind, name in [("face", n) for n in ("vggface", "imagebind", "clip", "farl16", "age", "clipc5s")] + \
                      [("voice", n) for n in ("ecapa_btc", "imagebind", "imagebind_full", "age_gender", "whisper", "sam", "sam100p",
                                              "sam100f", "r221", "rn293", "ecapa1024", "imagebind_c1")]:
        try:
            F_, _ = (X.load_feat(kind, name) if mode == "sf" else load_feat(cfg, kind, name))
            cover[f"{kind}_{name}"] = float(np.isfinite(F_).all(axis=1).mean())
        except FileNotFoundError:
            cover[f"{kind}_{name}"] = 0.0
    k3_pass = persons >= cfg["k3_persons"] and min(cover.values()) >= 0.98 and min(finite.values()) == 1.0 and int(tm.sum()) == len(trials)
    res["checks"]["K3"] = {"persons": persons, "rows_test": int(tm.sum()), "coverage": cover, "finite_share": finite, "pass": bool(k3_pass)}
    say(f"K3 người {persons}, hàng chấm {int(tm.sum())}/{len(trials)}, phủ thấp nhất {min(cover, key=cover.get)} "
        f"{min(cover.values()):.4f}, tỉ lệ điểm hữu hạn thấp nhất {min(finite.values()):.4f} → {'ĐẠT' if k3_pass else 'TRƯỢT'}")
    res["checks"]["K4"] = "đọc code: kho học của 20 / 21 / 22 lọc split train; ô chấm không thuộc EN_CELLS / FUSER_CELLS"

    # ---- hệ ----
    S = o0[["key", "cell", "protocol", "label", "face_person", "voice_person"]].copy()
    for name, (o, d) in tables.items():
        assert (o["key"].to_numpy() == S["key"].to_numpy()).all(), f"{name}: thứ tự cặp khác"
        r = system(o, d, H7S)
        S[f"{name}|H7s"], S[f"{name}|H6s"], S[f"{name}|F1s"] = r["H7"][0], r["H6"][0], r["F1"][0]
        if name in ("base", "L01"):
            S[f"{name}|H7s-lpca"] = system(o, d, [s for s in H7S if s != "lpca"])["H7"][0]
        if name in ("base", "I01"):
            S[f"{name}|H7s-ca"] = system(o, d, [s for s in H7S if s != "ca"])["H7"][0]
        print(f"  hệ {name}: xong ({time.time() - t0:.0f} s)", flush=True)
    S.to_parquet(OUT / "score_systems.parquet", index=False)
    measure = make_measure(S, boot_table(S, hit))
    fmt = lambda x: (f"Δ {x['delta']:+.2f} CI95 [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] dyad [{x['ci95_dyad'][0]:+.2f}, "
                     f"{x['ci95_dyad'][1]:+.2f}] CI90 [{x['ci90'][0]:+.2f}, {x['ci90'][1]:+.2f}] MDE {x['mde']:.2f}")
    M = cfg["main"]
    dc = lambda a, b, m=M, boot=True: dcols(measure, a, b, m, boot)

    res["levels"] = {}
    lev_names = [M, *[m for m in cfg["boot"] if m != M], *cfg["cells_report"], "M_MAV", "M_OOF4"] + (["M_V3all"] if has_all else [])
    for c in [c for c in S.columns if "|" in c]:
        res["levels"][c] = {m: float(measure(c, m, ("point",))["point"]) for m in lev_names}
        say(f"mức {c}: " + " | ".join(f"{k} {v:.2f}" for k, v in res["levels"][c].items()))
    if mode == "v3":
        res["levels_ci95"] = {m: np.nanpercentile(measure("base|H7s", m, ("face",))["face"], [2.5, 97.5]).round(3).tolist()
                              for m in (*cfg["boot"], *(["M_V3all"] if has_all else []))}
        say("H7s CI95 (rút người mặt): " + ", ".join(f"{k} {v}" for k, v in res["levels_ci95"].items()))

    fl = lambda sys_, side, m=M: abs(dc(f"{'L01' if side == 'rfx' else 'I01'}|{sys_}", f"base|{sys_}", m)["delta"])

    def floors_of(m):
        f = {"H6s": fl("H6s", "rfx", m), "F1s": fl("F1s", "ca", m), "H7s_rfx": fl("H7s", "rfx", m), "H7s_ca": fl("H7s", "ca", m),
             "H7s-lpca": fl("H7s-lpca", "rfx", m)}
        f["H7s"] = max(f["H7s_rfx"], f["H7s_ca"])
        return f
    floors = floors_of(M)
    res["floors"] = floors
    say(f"sàn {M}: " + ", ".join(f"{k} {v:.2f}" for k, v in floors.items()))

    def table_E(fl_):
        return {"E1a": ("base|F1s", "base|H7s", max(fl_["F1s"], fl_["H7s"])),
                "E1b": ("base|H6s", "base|H7s", max(fl_["H6s"], fl_["H7s"])),
                "E2": ("base|H7s-lpca", "base|H7s", max(fl_["H7s-lpca"], fl_["H7s_rfx"])),
                "E3": ("base|H7s-ca", "base|H7s", fl_["H7s_ca"]),
                "E4": ("IF3|H6s", "L0x|H6s", fl_["H6s"]),
                "E5": ("IF3|H6s", "L0x|H7s", max(fl_["H6s"], fl_["H7s"])),
                "E6": ("IF3|H7s", "L0x|H7s", fl_["H7s_rfx"]),
                "E7": ("IF2|H7s", "IF0|H7s", fl_["H7s_ca"])}

    res["E"] = {}
    for k, (a, b, f) in table_E(floors).items():
        x = dc(a, b)
        v = NL.verdict(x, f)
        x.update(verdict=v, label=label_of(k, x, v), floor=f,
                 cells={m: dc(a, b, m, False)["delta"] for m in cfg["cells_report"]},
                 mav=dc(a, b, "M_MAV", False)["delta"], oof4=dc(a, b, "M_OOF4", False)["delta"])
        res["E"][k] = x
        say(f"{k} {a} − {b}: {fmt(x)} sàn {f:.2f} → {v} → {x['label']} | " +
            " ".join(f"{m} {x['cells'][m]:+.2f}" for m in cfg["cells_report"]) +
            f" | cùng lượt: M_MAV {x['mav']:+.2f} M_OOF4 {x['oof4']:+.2f}")

    # ---- H_src ----
    solo = pd.read_parquet(ROOT / "Experiment/SOLO-01/out/score_systems.parquet")
    saved = list(IS.CELLS)
    IS.CELLS = sorted(set(IS.MEASURES["M_MAV"]))
    m_solo = make_measure(solo, boot_table(solo, hit))
    IS.CELLS = saved
    a, b = m_solo("IF3|H6s", "M_MAV", ("point", "face")), m_solo("L0x|H6s", "M_MAV", ("point", "face"))
    d_mav = float(a["point"] - b["point"])
    A, B_ = measure("IF3|H6s", M, ("face",)), measure("L0x|H6s", M, ("face",))
    diff = (A["face"] - B_["face"]) - (a["face"] - b["face"])
    ci = np.nanpercentile(diff, [2.5, 97.5]).round(3).tolist()
    e4 = res["E"]["E4"]
    hs = "bị bác" if e4["label"] == "tái lập" else ("được ủng hộ" if e4["delta"] >= -0.3 and ci[0] > 0 else "chưa kết luận")
    res["H_src"] = {"d_test": e4["delta"], "d_mav_solo": d_mav, "diff": e4["delta"] - d_mav, "diff_ci95": ci, "ket_luan": hs}
    say(f"H_src: Δ_{mode}(E4) {e4['delta']:+.2f}, Δ_MAV(E4, SOLO-01) {d_mav:+.2f} (README EXTSF: {SOLO_E4_MAV:+.2f}), hiệu "
        f"{e4['delta'] - d_mav:+.2f} CI95 {ci} → {hs}")

    if mode == "v3":
        # ---- L1, L2 (README §7) ----
        en, de = measure("base|H7s", "M_V3-En"), measure("base|H7s", "M_V3-De")
        dl = {k: de[k] - en[k] for k in en}
        l1 = {"delta": float(dl["point"]), "ci95": np.nanpercentile(dl["face"], [2.5, 97.5]).round(3).tolist(),
              "ci95_dyad": np.nanpercentile(dl["dyad"], [2.5, 97.5]).round(3).tolist(),
              "en": float(en["point"]), "de": float(de["point"])}
        l1["read"] = (f"German costs {l1['delta']:.2f} points" if l1["ci95"][0] > 0 else
                      "German better" if l1["ci95"][1] < 0 else "not detectably different")
        res["L1"] = l1
        say(f"L1 Δ_lang = M_V3-De − M_V3-En (H7s) {l1['delta']:+.2f} (De {l1['de']:.2f}, En {l1['en']:.2f}) CI95 {l1['ci95']} "
            f"dyad {l1['ci95_dyad']} → {l1['read']} (rút độc lập theo ô)")
        res["L2"] = {}
        for m in ("M_V3-De", "M_V3-En"):
            fm = floors_of(m)
            for k in ("E2", "E3"):
                a_, b_, f = table_E(fm)[k]
                x = dc(a_, b_, m)
                v = NL.verdict(x, f)
                x.update(verdict=v, label=label_of(k, x, v), floor=f)
                res["L2"][f"{k}|{m}"] = x
                say(f"L2 {k} trên {m}: {fmt(x)} sàn {f:.2f} → {v} → {x['label']}")
        if has_all:
            fa = floors_of("M_V3all")
            res["E_all"] = {}
            for k, (a_, b_, f) in table_E(fa).items():
                x = dc(a_, b_, "M_V3all")
                v = NL.verdict(x, f)
                x.update(verdict=v, label=label_of(k, x, v), floor=f)
                res["E_all"][k] = x
                say(f"độ nhạy mọi người {k}: {fmt(x)} sàn {f:.2f} → {v} → {x['label']}")

    if not (k1_pass and k2_pass and k3_pass):
        say("⚠ có kiểm trượt: theo §8 không đọc §7, tìm lỗi trước")
    res["seconds"] = time.time() - t0
    say(f"({res['seconds']:.0f} s)")
    (OUT / "score_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    if mode == "sf" and IS.N_BOOT == 1000:
        wiring(res)


def wiring(res):
    """So với EERPIN-01 (EXTSF-01 chấm lại bằng EER chính thức, 1 000 lần, seed 0): mọi số phải trùng."""
    ref = json.load(open(ROOT / "Experiment/EERPIN-01/out/extsf_official/score.json", encoding="utf-8"))
    worst = [0.0, ""]

    def cmp(a, b, path):
        if isinstance(b, dict):
            for k in b:
                cmp(a[k], b[k], f"{path}.{k}")
        elif isinstance(b, list):
            for i, (u, v) in enumerate(zip(a, b)):
                cmp(u, v, f"{path}[{i}]")
        elif isinstance(b, (int, float)) and not isinstance(b, bool):
            e = abs(float(a) - float(b))
            if e > worst[0]:
                worst[:] = [e, path]
        else:
            assert a == b, (path, a, b)
    for k in ("levels", "floors", "E"):
        cmp(res[k], ref[k], k)
    for k in ("diff", "diff_ci95", "ket_luan", "d_mav_solo"):
        cmp(res["H_src"][k], ref["H_src"][k], f"H_src.{k}")
    cmp(res["H_src"]["d_test"], ref["H_src"]["d_sf"], "H_src.d_sf")
    cmp(res["checks"]["K2"]["voice_ecapa_btc"], ref["checks"]["K2"]["voice_ecapa_btc"], "K2v")
    cmp(res["checks"]["K2"]["face_vggface"], ref["checks"]["K2"]["face_vggface"], "K2f")
    cmp(res["checks"]["K1"]["dH7s_OOF4"], ref["checks"]["K1"]["dH7s_OOF4"], "K1")
    print(f"kiểm nối dây với EERPIN-01: sai lệch lớn nhất {worst[0]:.2e} ở {worst[1]}", flush=True)
    assert worst[0] <= WIRE_TOL, worst
    json.dump({"max_abs_diff": worst[0], "where": worst[1], "tol": WIRE_TOL, "pass": True},
              open(CFG["sf"]["out"] / "wiring.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", action="store_true")
    main("sf" if ap.parse_args().sf else "v3")
