"""SEEDREP-01: lặp seed học cho bốn tương phản chính của bài P2 (luật: README.md, ghi 01/12 trước khi chạy).

    python Experiment/SEEDREP-01/run.py     # sau khi tải output 11 nhánh mới: Δ theo seed, SD, khoảng gộp, luật R1 / R2

Seed A lấy cột H7s đã có trong docs/he_thong/r01_dev/oof_scores.parquet (dev_all_arms.py); seed B / C dựng ở đây theo
đúng cách của dev_all_arms.py (thay một bảng luồng, system() trên H7s) và lưu riêng ở out/, không ghi vào bảng chung
(để số nhánh của compute.py không đổi).
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
EXP = ROOT / "Experiment"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

MARGIN, METHOD, SD_MAX = 0.3, "official", 0.15
HEAD = {"20": "rfx", "21": "ca", "22": "f1"}
CONTRASTS = {   # tên: (thước đo chính, [(nhánh, tham chiếu) cho seed A, B, C])
    "L30": ("OOF4", [("L30", "L00"), ("L30b", "L01"), ("L30c", "L02")]),
    "L23": ("OOF4", [("L23", "L00"), ("L23b", "L01"), ("L23c", "L02")]),
    "C11": ("OOF4", [("C11", "L00"), ("C11b", "L01"), ("C11c", "L02")]),
    "Q1": ("M_MAV", [("IF2", "IF0"), ("IF2b", "IF0b"), ("IF2c", "IF0c")]),
}
NEW = {"L02": "20", "L30b": "20", "L23b": "20", "C11b": "20", "L30c": "20", "L23c": "20", "C11c": "20",
       "IF0b": "21", "IF2b": "21", "IF0c": "21", "IF2c": "21"}


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    S.ensure_root()
    ns = S.load_nb32()
    oof, system, merged, base_folders = ns["oof"], ns["system"], ns["merged"], ns["base_folders"]
    H7S = [s for s in ns["ALL_STREAMS"] if s not in ns["GROUPS"]["ImageBind"]]
    old = pd.read_parquet(ROOT / "docs/he_thong/r01_dev/oof_scores.parquet")
    assert (old["key"].to_numpy() == oof["key"].to_numpy()).all()

    cache = OUT / "oof_scores.parquet"
    O = pd.read_parquet(cache) if cache.exists() else oof[["key"]].copy()
    folders = {}
    for tag, nb in NEW.items():
        if tag in O.columns:
            continue
        head = HEAD[nb]
        folder = S.arm_folder(tag, head)
        if folder is None:
            print(f"  {tag}: chưa có output, bỏ qua", flush=True)
            continue
        folders[tag] = str(folder)
        fo = dict(base_folders)
        fo[head] = folder
        o, d = merged(fo, "oof"), merged(fo, "dev")
        assert (o["key"].to_numpy() == oof["key"].to_numpy()).all(), tag
        O[tag] = system(o, d, H7S)["H7"][0]
        O.to_parquet(cache, index=False)
        print(f"  {tag}: xong ({folder.parent.name}, {time.time() - t0:.0f} s)", flush=True)

    def score(tag):
        return (O[tag] if tag in O.columns else old[f"{tag}|H7s"]).to_numpy(float)

    have = lambda t: t in O.columns or f"{t}|H7s" in old.columns and t not in NEW
    ready = {n: c for n, c in CONTRASTS.items() if all(have(t) for pair in c[1] for t in pair)}
    print(f"tương phản đủ ba seed: {list(ready)}; chưa đủ: {[n for n in CONTRASTS if n not in ready]}", flush=True)
    stats = {}
    for tags in (p for _, ps in ready.values() for pair in ps for p in pair):
        if tags not in stats:
            s = score(tags)
            stats[tags] = (estim.boot_eers(ns["boot_oof"], s, METHOD, unit=True).iloc[0],
                           estim.boot_eers(ns["boot_oof"], s, METHOD))

    res = {"folders": folders, "contrasts": {}, "missing": [n for n in CONTRASTS if n not in ready]}
    for name, (m, pairs) in ready.items():
        per, boots = [], []
        for seed, (a, r) in zip("ABC", pairs):
            d = float(stats[a][0][m] - stats[r][0][m])
            b = (stats[a][1][m] - stats[r][1][m]).to_numpy()
            per.append({"seed": seed, "arm": a, "ref": r} | estim.summarize(d, b, MARGIN))
            boots.append(b)
        deltas = np.array([x["delta"] for x in per])
        sd = float(np.std(deltas, ddof=1))
        mean = float(deltas.mean())
        se_boot = float(np.nanstd(np.mean(boots, axis=0), ddof=1))
        half = 1.96 * np.sqrt(se_boot ** 2 + sd ** 2 / 3)
        pooled = [round(float(mean - half), 3), round(float(mean + half), 3)]
        keeps = (pooled[0] > 0 or pooled[1] < 0) and abs(mean) >= MARGIN
        res["contrasts"][name] = {"measure": m, "per_seed": per, "sd": sd, "mean": mean, "se_boot_mean": se_boot,
                                  "pooled_ci95": pooled, "loss_kept": bool(keeps)}
    res["rule"] = ("R1" if all(c["sd"] < SD_MAX for c in res["contrasts"].values()) else "R2") + \
        (" (CHƯA ĐỦ: " + ", ".join(res["missing"]) + ")" if res["missing"] else "")
    res["max_sd"] = max(c["sd"] for c in res["contrasts"].values())
    json.dump(res, open(OUT / "score.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    L = [f"SEEDREP-01 ({time.strftime('%d/%m %H:%M')}), ước lượng {METHOD}, bootstrap người mặt"]
    for name, c in res["contrasts"].items():
        L.append(f"{name} ({c['measure']}): SD {c['sd']:.3f}, Δ̄ {c['mean']:+.3f}, khoảng gộp {c['pooled_ci95']}, "
                 f"giữ 'mất': {c['loss_kept']}")
        for x in c["per_seed"]:
            L.append(f"   seed {x['seed']} {x['arm']:5s} − {x['ref']:5s} {x['delta']:+.3f} {x['ci95']} {x['verdict']}")
    L.append(f"Luật: {res['rule']} (SD lớn nhất {res['max_sd']:.3f}, ngưỡng {SD_MAX})")
    (OUT / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
