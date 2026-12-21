"""EXTSF-01: chấm theo luật README §5–§7 (viết 29/11 21:45, trước khi có đặc trưng hay điểm SF nào).

    python Experiment/EXTSF-01/score.py

Đầu vào:
- output 9 nhánh đầu EXTSF tải vào E:/FLAG2027_r01_sf/outputs/<owner>__flag-2027-r01-sf-<tag>/ (tách khỏi
  E:/FLAG2027_r01_outputs, để arm_folder() của SOLO / NLREG / SHARE không lấy nhầm thư mục SF);
- relay đặc trưng SF ở E:/FLAG2027_r01_relay/sffeats/merged (K2, K3);
- cặp thử E:/FLAG2027_r01_sf/oof_trials_sf.csv.
Hệ dựng bằng cell 1–2 notebook 32 (như SOLO-01), bootstrap / verdict của NLREG-01.

Sàn (cách hiện thực §5, ghi cùng lúc viết script, trước khi có số):
- mỗi hệ có sàn phía RFX = |hệ(L01) − hệ(L00)| và phía ISPA = |hệ(I01) − hệ(I00)| trên M_SF;
- E2, E4, E6 (đổi phía RFX): sàn RFX của hệ đó; E3, E7 (đổi phía ISPA): sàn ISPA của H7s;
- E1a, E1b, E5 (khác hệ): lớn nhất của các sàn liên quan (F1s: ISPA; H6s: RFX; H7s: max hai phía).
"""
import importlib.util, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
SF_DIR = Path("E:/FLAG2027_r01_sf")
SF_OUT = SF_DIR / "outputs"
SF_FEATS = Path("E:/FLAG2027_r01_relay/sffeats/merged")
_spec = importlib.util.spec_from_file_location("nlreg_score", ROOT / "Experiment/NLREG-01/score.py")
NL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NL)
NL.OUT = OUT
NL.IS.OUT = OUT
IS = NL.IS
SF_CELLS = [("sf_en", "ng"), ("sf_en", "g")]
IS.CELLS = sorted(set(IS.CELLS + SF_CELLS))
IS.MEASURES.update({"M_SF": SF_CELLS, "sf/ng": [SF_CELLS[0]], "sf/g": [SF_CELLS[1]]})
H6S = ["lpca", "rfx_nf", "rfx_nv", "rfx_age"]
HEAD = {"L00": "rfx", "L01": "rfx", "L0x": "rfx", "IF3": "rfx", "I00": "ca", "I01": "ca", "IF0": "ca", "IF2": "ca", "X00": "f1"}
SOLO_E4_MAV = -1.47          # SOLO-01 S2 trên M_MAV (để in kèm; hiệu H_src tính trên các lần rút)
INDOMAIN = {"E1a": +1, "E1b": +1, "E2": +1, "E3": +1, "E4": -1, "E5": +1, "E6": -1, "E7": +1}   # dấu kết quả trong miền (§6)


def sf_folder(tag, head):
    hits = sorted(SF_OUT.glob(f"*__flag-2027-r01-sf-{tag.lower()}*/abl_{tag}/streams_{head}_oof.csv"))
    hits = [h for h in hits if (h.parent / f"streams_{head}_dev.csv").exists() and "smoke" not in h.parent.parent.name]
    return hits[-1].parent if hits else None


def orig_folder(ns, tag, head):
    return ns["base_folders"][head] if tag in ("L00", "I00", "X00") else IS.arm_folder(tag, head)


def oof4_point(table, score):
    vals = []
    for c, p in IS.MEASURES["M_OOF4"]:
        m = ((table["cell"] == c) & (table["protocol"] == p)).to_numpy()
        vals.append(IS.eer_w(np.asarray(score)[m], table.loc[m, "label"].to_numpy(float), np.ones(int(m.sum()))))
    return float(np.mean(vals))


def load_feat(kind, name):
    folder = SF_FEATS / f"{kind}_{name}"
    if not folder.exists():
        hits = sorted(SF_FEATS.rglob(f"{kind}_{name}/{kind}_{name}.npy"))
        folder = hits[0].parent if hits else folder
    X = np.load(folder / f"{kind}_{name}.npy")
    idx = pd.read_csv(folder / ("faces_index.csv" if kind == "face" else "voices_index.csv"))
    keep = (idx["split"] == "sf").to_numpy()
    return X[keep], idx[keep].reset_index(drop=True)


def k2_eer(kind, name, trials, rng):
    """EER cùng người khác phiên (dương) so với khác người cùng giới (âm, lấy từ các cặp g nhãn 0)."""
    X, idx = load_feat(kind, name)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    idx["session"] = idx["relpath"].str.extract(r"_s(\d)/")[0]
    by = {k: g.index.to_numpy() for k, g in idx.groupby(["person", "session"])}
    pos, neg = [], []
    for p in idx["person"].unique():
        a, b = by.get((p, "1")), by.get((p, "2"))
        if a is None or b is None:
            continue
        pos += [(rng.choice(a), rng.choice(b)) for _ in range(50)]
    g0 = trials[(trials["protocol"] == "g") & (trials["label"] == 0)][["face_person", "voice_person"]].drop_duplicates()
    for fp, vp in g0.itertuples(index=False):
        a, b = by.get((fp, "1")), by.get((vp, "2"))
        if a is not None and b is not None:
            neg.append((rng.choice(a), rng.choice(b)))
    pr = np.array(pos + neg)
    s = np.einsum("ij,ij->i", X[pr[:, 0]], X[pr[:, 1]])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    ok = np.isfinite(s)
    return float(IS.eer_w(s[ok], y[ok], np.ones(int(ok.sum())))), len(pos), len(neg)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ns, H7S, hit = NL.setup()
    sf_trials = pd.read_csv(SF_DIR / "oof_trials_sf.csv")
    ns["oof_trials"] = pd.concat([ns["oof_trials"], sf_trials], ignore_index=True)   # merged() đọc biến toàn cục này
    system, merged = ns["system"], ns["merged"]
    res, lines = {"checks": {}}, []
    say = lambda s="": (print(s, flush=True), lines.append(s))

    F = {t: sf_folder(t, h) for t, h in HEAD.items()}
    miss = [t for t, f in F.items() if f is None]
    assert not miss, f"chưa có output SF của {miss}"
    base_sf = {"rfx": F["L00"], "ca": F["I00"], "f1": F["X00"]}
    base_or = dict(ns["base_folders"])

    # ---- K1: thêm SF không đổi phần học ----
    k1 = {}
    for tag, head in HEAD.items():
        fn = f"streams_{head}_oof.csv"
        a = pd.read_csv(orig_folder(ns, tag, head) / fn)
        b = pd.read_csv(F[tag] / fn)
        m = a.merge(b, on="key", suffixes=("_o", "_s"))
        cols = [c[:-2] for c in m.columns if c.endswith("_o") and c[:-2] + "_s" in m.columns
                and m[c].dtype.kind == "f" and c[:-2] not in ("label", "fold", "same_gender")]
        rho = {c: float(spearmanr(m[c + "_o"], m[c + "_s"], nan_policy="omit")[0]) for c in cols}
        k1[tag] = {"rows_orig": len(a), "rows_matched": len(m), "min_spearman": min(rho.values()) if rho else float("nan"),
                   "worst": min(rho, key=rho.get) if rho else None}
    sets = {"base": {}, "L01": {"rfx": F["L01"]}, "L0x": {"rfx": F["L0x"]}, "IF3": {"rfx": F["IF3"]},
            "I01": {"ca": F["I01"]}, "IF0": {"ca": F["IF0"]}, "IF2": {"ca": F["IF2"]}}
    sets_or = {"base": {}, "L01": {"rfx": orig_folder(ns, "L01", "rfx")}, "L0x": {"rfx": orig_folder(ns, "L0x", "rfx")},
               "IF3": {"rfx": orig_folder(ns, "IF3", "rfx")}, "I01": {"ca": orig_folder(ns, "I01", "ca")},
               "IF0": {"ca": orig_folder(ns, "IF0", "ca")}, "IF2": {"ca": orig_folder(ns, "IF2", "ca")}}
    tables, k1h = {}, {}
    for name in sets:
        o, d = merged({**base_sf, **sets[name]}, "oof"), merged({**base_sf, **sets[name]}, "dev")
        oo, do = merged({**base_or, **sets_or[name]}, "oof"), merged({**base_or, **sets_or[name]}, "dev")
        tables[name] = (o, d)
        old = ~(o["cell"] == "sf_en").to_numpy()
        h_sf = system(o, d, H7S)["H7"][0]
        h_or = system(oo, do, H7S)["H7"][0]
        k1h[name] = oof4_point(o[old].reset_index(drop=True), h_sf[old]) - oof4_point(oo, h_or)
        print(f"  K1 {name}: ΔH7s M_OOF4 {k1h[name]:+.3f} ({time.time() - t0:.0f} s)", flush=True)
    k1_pass = all(v["min_spearman"] >= 0.99 for v in k1.values()) and all(abs(v) <= 0.3 for v in k1h.values())
    res["checks"]["K1"] = {"streams": k1, "dH7s_OOF4": k1h, "pass": bool(k1_pass)}
    say(f"K1 Spearman nhỏ nhất theo nhánh: " + ", ".join(f"{t} {v['min_spearman']:.4f} ({v['worst']})" for t, v in k1.items()))
    say(f"K1 ΔH7s M_OOF4 (SF − gốc): " + ", ".join(f"{k} {v:+.3f}" for k, v in k1h.items()) + f" → {'ĐẠT' if k1_pass else 'TRƯỢT'}")

    # ---- K2, K3 ----
    rng = np.random.default_rng(0)
    k2v, npv, nnv = k2_eer("voice", "ecapa_btc", sf_trials, rng)
    k2f, npf, nnf = k2_eer("face", "vggface", sf_trials, rng)
    k2_pass = k2v <= 10 and k2f <= 10
    res["checks"]["K2"] = {"voice_ecapa_btc": k2v, "face_vggface": k2f, "pairs_voice": [npv, nnv], "pairs_face": [npf, nnf], "pass": bool(k2_pass)}
    say(f"K2 EER khác phiên: giọng ecapa_btc {k2v:.2f} % ({npv} dương / {nnv} âm), mặt vggface {k2f:.2f} % → {'ĐẠT' if k2_pass else 'TRƯỢT'}")
    o0 = tables["base"][0]
    sfm = (o0["cell"] == "sf_en").to_numpy()
    streams = [s for s in ns["ALL_STREAMS"] if s in o0.columns]
    finite = {n: float(np.isfinite(t[0].loc[(t[0]["cell"] == "sf_en").to_numpy(), streams].to_numpy(float)).all(axis=1).mean())
              for n, t in tables.items()}
    persons = sf_trials["face_person"].nunique()
    cover = {}
    for kind, name in [("face", n) for n in ("vggface", "imagebind", "clip", "farl16", "age", "clipc5s")] + \
                      [("voice", n) for n in ("ecapa_btc", "imagebind", "imagebind_full", "age_gender", "whisper", "sam", "sam100p",
                                              "sam100f", "r221", "rn293", "ecapa1024", "imagebind_c1")]:
        try:
            X, _ = load_feat(kind, name)
            cover[f"{kind}_{name}"] = float(np.isfinite(X).all(axis=1).mean())
        except FileNotFoundError:
            cover[f"{kind}_{name}"] = 0.0
    k3_pass = persons >= 120 and min(cover.values()) >= 0.98 and min(finite.values()) == 1.0 and int(sfm.sum()) == len(sf_trials)
    res["checks"]["K3"] = {"persons": persons, "rows_sf": int(sfm.sum()), "coverage": cover, "finite_share": finite, "pass": bool(k3_pass)}
    say(f"K3 người {persons}, hàng sf_en {int(sfm.sum())}/{len(sf_trials)}, phủ thấp nhất {min(cover, key=cover.get)} "
        f"{min(cover.values()):.4f}, tỉ lệ điểm hữu hạn thấp nhất {min(finite.values()):.4f} → {'ĐẠT' if k3_pass else 'TRƯỢT'}")
    res["checks"]["K4"] = "đọc code (README §7 ghi thêm 20:15): kho học của 20 / 21 / 22 lọc split train"

    # ---- hệ trên SF ----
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
    measure = NL.make_measure(S, NL.boot_table(S, hit))
    fmt = lambda x: (f"Δ {x['delta']:+.2f} CI95 [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] dyad [{x['ci95_dyad'][0]:+.2f}, "
                     f"{x['ci95_dyad'][1]:+.2f}] CI90 [{x['ci90'][0]:+.2f}, {x['ci90'][1]:+.2f}] MDE {x['mde']:.2f}")
    dc = lambda a, b, m="M_SF": _dcols(measure, a, b, m)

    res["levels"] = {}
    for c in [c for c in S.columns if "|" in c]:
        res["levels"][c] = {m: float(measure(c, m)["point"]) for m in ("M_SF", "sf/ng", "sf/g", "M_MAV", "M_OOF4")}
        say(f"mức {c}: " + " | ".join(f"{k} {v:.2f}" for k, v in res["levels"][c].items()))

    fl = lambda sys_, side: abs(dc(f"{'L01' if side == 'rfx' else 'I01'}|{sys_}", f"base|{sys_}")["delta"])
    floors = {"H6s": fl("H6s", "rfx"), "F1s": fl("F1s", "ca"), "H7s_rfx": fl("H7s", "rfx"), "H7s_ca": fl("H7s", "ca"),
              "H7s-lpca": fl("H7s-lpca", "rfx")}
    floors["H7s"] = max(floors["H7s_rfx"], floors["H7s_ca"])
    res["floors"] = floors
    say("sàn M_SF: " + ", ".join(f"{k} {v:.2f}" for k, v in floors.items()))

    E = {"E1a": ("base|F1s", "base|H7s", max(floors["F1s"], floors["H7s"])),
         "E1b": ("base|H6s", "base|H7s", max(floors["H6s"], floors["H7s"])),
         "E2": ("base|H7s-lpca", "base|H7s", max(floors["H7s-lpca"], floors["H7s_rfx"])),
         "E3": ("base|H7s-ca", "base|H7s", floors["H7s_ca"]),
         "E4": ("IF3|H6s", "L0x|H6s", floors["H6s"]),
         "E5": ("IF3|H6s", "L0x|H7s", max(floors["H6s"], floors["H7s"])),
         "E6": ("IF3|H7s", "L0x|H7s", floors["H7s_rfx"]),
         "E7": ("IF2|H7s", "IF0|H7s", floors["H7s_ca"])}
    res["E"] = {}
    for k, (a, b, f) in E.items():
        x = dc(a, b)
        v = NL.verdict(x, f)
        if v == "có tác động":
            label = "tái lập" if np.sign(x["delta"]) == INDOMAIN[k] else "trái chiều"
        elif v.startswith("không tác động"):
            label = "tương đương"
        else:
            label = "chưa kết luận"
        x.update(verdict=v, label=label, floor=f, cells={m: dc(a, b, m)["delta"] for m in ("sf/ng", "sf/g")},
                 mav=dc(a, b, "M_MAV")["delta"], oof4=dc(a, b, "M_OOF4")["delta"])
        res["E"][k] = x
        say(f"{k} {a} − {b}: {fmt(x)} sàn {f:.2f} → {v} → {label} | ng {x['cells']['sf/ng']:+.2f} g {x['cells']['sf/g']:+.2f} "
            f"| cùng lượt: M_MAV {x['mav']:+.2f} M_OOF4 {x['oof4']:+.2f}")

    # ---- H_src ----
    solo = pd.read_parquet(ROOT / "Experiment/SOLO-01/out/score_systems.parquet")
    saved = list(IS.CELLS)
    IS.CELLS = sorted(set(IS.MEASURES["M_MAV"]))
    m_solo = NL.make_measure(solo, NL.boot_table(solo, hit))
    IS.CELLS = saved
    a, b = m_solo("IF3|H6s", "M_MAV"), m_solo("L0x|H6s", "M_MAV")
    d_mav_face = a["face"] - b["face"]
    d_mav = float(a["point"] - b["point"])
    A, B = measure("IF3|H6s", "M_SF"), measure("L0x|H6s", "M_SF")
    diff = (A["face"] - B["face"]) - d_mav_face
    ci = np.nanpercentile(diff, [2.5, 97.5]).round(3).tolist()
    e4 = res["E"]["E4"]
    if e4["label"] == "tái lập":
        hs = "bị bác"
    elif e4["delta"] >= -0.3 and ci[0] > 0:
        hs = "được ủng hộ"
    else:
        hs = "chưa kết luận"
    res["H_src"] = {"d_sf": e4["delta"], "d_mav_solo": d_mav, "diff": e4["delta"] - d_mav, "diff_ci95": ci, "ket_luan": hs}
    say(f"H_src: Δ_SF(E4) {e4['delta']:+.2f}, Δ_MAV(E4, SOLO-01) {d_mav:+.2f} (README: {SOLO_E4_MAV:+.2f}), hiệu "
        f"{e4['delta'] - d_mav:+.2f} CI95 {ci} → {hs}")
    if not (k1_pass and k2_pass and k3_pass):
        say("⚠ có kiểm trượt: theo §7 không đọc §6, tìm lỗi trước")
    say(f"({time.time() - t0:.0f} s)")
    (OUT / "score_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)


def _dcols(measure, a, b, mname):
    A, R = measure(a, mname), measure(b, mname)
    d = {k: A[k] - R[k] for k in A}
    return {"delta": float(d["point"]), "clean": float(d["clean"]),
            "ci95": np.nanpercentile(d["face"], [2.5, 97.5]).round(3).tolist(),
            "ci90": np.nanpercentile(d["face"], [5, 95]).round(3).tolist(),
            "ci95_dyad": np.nanpercentile(d["dyad"], [2.5, 97.5]).round(3).tolist(),
            "mde": float(2.8 * np.nanstd(d["face"]))}


if __name__ == "__main__":
    main()
