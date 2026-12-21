"""Bảng 1 của P2 tính lại bằng đúng ước lượng và bootstrap của bài (REVIEW_2026-12-11, yêu cầu 11/12).

Notebook 40 (kaggle/clean_nb/src/40_bang_tong_hop.py) chấm các dòng baseline bằng EER bậc thang
(argmin |FNR - FPR| trên roc_curve) và 1 000 lần rút seed 0; dòng H7s của bài dùng ước lượng chính thức.
Script này chấm mọi dòng bằng estim.eer_w(..., "official") và Boot theo người mặt 10 000 lần rút, seed 1.
Dòng nhiều seed: trung bình điểm thô các seed (như notebook 40), cộng trung bình ± độ lệch chuẩn VAL4 theo seed.
Chạy: python Experiment/REVSTAT-01/table1.py  (khoảng 2 phút)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACK = Path("D:/FLAG2027_p2review_pack")
R01 = Path("E:/FLAG2027_r01_outputs")
OUT = Path(__file__).parent / "out"
sys.path.insert(0, str(PACK))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402

N, SEED = 10000, 1
CELLS = ["ng/En", "g/En", "ng/Ur", "g/Ur", "VAL4"]
ROWS = {  # khoá macro: thư mục output Kaggle của từng seed (đúng các lượt notebook 40 ghép; bỏ smoke).
    # Dòng LoRA: output còn ba lượt cũ chỉ học người có nhãn (<account> s1 / s2, <account> s3, VAL4 ≈ 37.3,
    # "bản cũ" của REPRO-01 §9); bảng dùng ba lượt học toàn bộ train (VAL4 30.3–30.8).
    # Baseline BTC = FOP (FULLTRAIN-01 §6.1): cùng trần 500 epoch và lưới α thì điểm trùng từng byte → một dòng
    # (người dùng 11/12: "gộp thành một dòng"); kiểm trùng ở FOP_SAME.
    "sBase": ["<account>__flag-2027-fulltrain-10-s1", "<account>__flag-2027-fulltrain-10-s2",
              "<account>__flag-2027-fulltrain-10-s3"],
    "sIB": ["<account>__flag-2027-r01-12-ib-zeroshot-b"],
    "sXM": ["<account>__flag-2027-r01-13-xmalign-s1", "<account>__flag-2027-r01-13-xmalign-s2",
            "<account>__flag-2027-r01-13-xmalign-s3"],
    # Dòng LoRA: cả ba seed là lượt FULLTRAIN-01 trần 500, dừng theo patience 10 (seed 1 / 2 / 3: dừng ở epoch
    # 15 / 27 / 13, giữ epoch 5 / 17 / 3). Seed 2 thay lượt cũ trần 15 ngày 13/12 khi lora2 xong (FULLTRAIN-01 §6.2).
    "sLoRA": ["<account>__flag-2027-fulltrain-lora1-h02", "<account>__flag-2027-fulltrain-lora2-h03",
              "<account>__flag-2027-fulltrain-lora3-h02"],
}
FOP_SAME = ["<account>__flag-2027-fulltrain-11-s1", "<account>__flag-2027-fulltrain-11-s2",
            "<account>__flag-2027-fulltrain-11-s3"]


def load(dirs, dev):
    files = [glob.glob(str(R01 / d / "scores_row*.csv")) for d in dirs]
    assert all(len(f) == 1 for f in files), files
    files = [f[0] for f in files]
    per_seed = {f: pd.read_csv(f).set_index("key")["score"].reindex(dev["key"]).to_numpy(float) for f in files}
    assert all(np.isfinite(v).all() for v in per_seed.values()), dirs
    return files, per_seed


def main():
    dev = pd.read_parquet(PACK / "dev.parquet")
    base = pd.read_parquet(PACK / "scores_dev.parquet", columns=["key", "base"]).set_index("key")["base"]
    boot = FC.Boot(dev, "dev", N, SEED)
    res = {}
    rows = {k: load(p, dev) for k, p in ROWS.items()}
    for b, f in zip(ROWS["sBase"], FOP_SAME):   # bằng chứng gộp: điểm FOP trùng từng byte với Baseline cùng seed
        [fb], [ff] = glob.glob(str(R01 / b / "scores_row*.csv")), glob.glob(str(R01 / f / "scores_row*.csv"))
        assert Path(fb).read_bytes() == Path(ff).read_bytes(), (fb, ff)
    rows["sHseven"] = (["pack:scores_dev.parquet[base]"], {"base": base.reindex(dev["key"]).to_numpy(float)})
    for key, (files, per_seed) in rows.items():
        s = np.mean(list(per_seed.values()), axis=0)
        pt = estim.boot_eers(boot, s, "official", unit=True).iloc[0]
        bd = estim.boot_eers(boot, s, "official")["VAL4"].to_numpy()
        seeds = [float(estim.boot_eers(boot, v, "official", unit=True).iloc[0]["VAL4"]) for v in per_seed.values()]
        res[key] = dict(files=[str(f) for f in files], cells={c: float(pt[c]) for c in CELLS},
                        ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                        seed_val4=seeds, seed_mean=float(np.mean(seeds)),
                        seed_sd=float(np.std(seeds, ddof=1)) if len(seeds) > 1 else None)
        r = res[key]
        print(f"{key:8s} " + " ".join(f"{r['cells'][c]:6.2f}" for c in CELLS)
              + f"  CI [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]  seeds {np.round(seeds, 2).tolist()}", flush=True)
    # So với notebook 40 (ước lượng bậc thang): chênh điểm VAL4
    s40 = pd.read_csv(R01 / "<account>__flag-2027-r01-40-bang/summary_table.csv")
    print(s40.iloc[:, [0, 5, 6, 7]].to_string(index=False))
    OUT.mkdir(exist_ok=True)
    (OUT / "table1.json").write_text(json.dumps(dict(n=N, seed=SEED, estimator="official", rows=res), indent=1))


if __name__ == "__main__":
    main()
