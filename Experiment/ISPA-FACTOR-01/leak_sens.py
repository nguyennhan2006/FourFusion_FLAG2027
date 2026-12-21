"""ISPA-FACTOR-01 giai đoạn 0, độ nhạy (mô tả): đóng góp G của ISPA / LPCA / ImageBind trong H7 r01 có khác nhau giữa
cặp chạm người có nhãn nghi trùng người phụ ("chạm") và cặp còn lại ("sạch") không.

    python Experiment/ISPA-FACTOR-01/leak_sens.py      # máy, < 5 phút; cần out/aux_overlap.csv của audit_overlap.py

G_X = EER(H7 bỏ X) − EER(H7) trên điểm OOF của TRANSPORT-01. Chạm = mặt hoặc giọng thuộc người bị nghi ở ngưỡng t.
CI 95 %: 1 000 lần rút lại theo người mặt trong từng ô, chung bộ mẫu cho hai tập con.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = pd.read_parquet(HERE.parent / "TRANSPORT-01" / "h7_pairs_oof.parquet")
OV = pd.read_csv(HERE / "out" / "aux_overlap.csv")
SYS = {"ISPA": "loo_ISPA", "LPCA": "loo_LPCA", "ImageBind": "loo_ImageBind"}
N_BOOT = 1000


def eer(s, y, w):
    o = np.argsort(-s, kind="stable")
    y, w = y[o], w[o]
    tp = np.cumsum(w * y) / (w * y).sum()
    fp = np.cumsum(w * (1 - y)) / (w * (1 - y)).sum()
    i = np.argmin(np.abs((1 - tp) - fp))
    return 100 * ((1 - tp[i]) + fp[i]) / 2


rng = np.random.default_rng(0)
res, lines = {}, []
for thr in (0.698, 0.80):
    hit = set(OV.loc[OV.cos >= thr, "labelled"])
    for cell in ("v4_en", "en_ext", "en_v2", "hi_ext"):
        for p in ("ng", "g"):
            t = D[(D.cell == cell) & (D.protocol == p)]
            y = t.label.to_numpy(np.float64)
            touch = (t.face_person.isin(hit) | t.voice_person.isin(hit)).to_numpy()
            fp_ = t.face_person.to_numpy()
            P = np.unique(fp_)
            pi = pd.Series(range(len(P)), index=P)[fp_].to_numpy()
            draws = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=N_BOOT)
            sc = {k: t[c].to_numpy(np.float64) for k, c in {"H7": "H7", **SYS}.items()}
            out = {"n_touch": int(touch.sum()), "n_clean": int((~touch).sum())}
            for sub, m in (("touch", touch), ("clean", ~touch)):
                if (y[m] == 1).sum() < 20 or (y[m] == 0).sum() < 20:
                    continue
                out[f"H7_{sub}"] = round(eer(sc["H7"][m], y[m], np.ones(m.sum())), 2)
            if "H7_touch" not in out or "H7_clean" not in out:
                res[f"{thr}|{cell}|{p}"] = out
                continue
            for k in SYS:
                pt = {}
                bt = {}
                for sub, m in (("touch", touch), ("clean", ~touch)):
                    pt[sub] = eer(sc[k][m], y[m], np.ones(m.sum())) - eer(sc["H7"][m], y[m], np.ones(m.sum()))
                    bt[sub] = np.array([eer(sc[k][m], y[m], draws[b, pi[m]].astype(float))
                                        - eer(sc["H7"][m], y[m], draws[b, pi[m]].astype(float)) for b in range(N_BOOT)])
                d = bt["touch"] - bt["clean"]
                out[k] = {"G_touch": round(pt["touch"], 2), "G_clean": round(pt["clean"], 2),
                          "diff": round(pt["touch"] - pt["clean"], 2), "ci95": np.percentile(d, [2.5, 97.5]).round(2).tolist()}
            res[f"{thr}|{cell}|{p}"] = out
            s = f"t={thr} {cell:6s} {p:2s} chạm {out['n_touch']:6d} sạch {out['n_clean']:6d} | H7 {out['H7_touch']:.2f} / {out['H7_clean']:.2f}"
            for k in SYS:
                v = out[k]
                s += f" | {k} {v['G_touch']:+.2f}/{v['G_clean']:+.2f} Δ{v['diff']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]"
            print(s, flush=True)
            lines.append(s)
(HERE / "out" / "leak_sens.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
json.dump(res, open(HERE / "out" / "leak_sens.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
