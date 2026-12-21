"""ISPA-FACTOR-01 giai đoạn 0: người phụ (VoxCeleb2 / VoxBlink) có trùng danh tính với người có nhãn / validation không.

    python Experiment/ISPA-FACTOR-01/audit_overlap.py      # máy, đọc face_vggface của relay feats (2.5 GB, mmap)

Tâm VGGFace mỗi người = trung bình các vector đã chuẩn hoá, chuẩn hoá lại. Nghi trùng khi cos(tâm có nhãn, tâm phụ) ≥ 0.698
(ngưỡng F3 của REPRO-01). Ra out/aux_overlap.csv (mọi cặp ≥ 0.60) và out/aux_exclude.json (người phụ nghi trùng).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
F = Path("E:/FLAG2027_r01_relay/feats/merged/feats/face_vggface")
THR, REPORT = 0.698, 0.60

idx = pd.read_csv(F / "faces_index.csv")
X = np.load(F / "face_vggface.npy", mmap_mode="r")
aux_src = idx["source"].isin(["voxceleb2", "voxblink"])
persons = np.where(aux_src, idx["source"] + "|" + idx["person"].astype(str), idx["person"].astype(str))   # tên người phụ như rows_aux: <nguồn>|<id>
order = np.argsort(persons, kind="stable")
names, start, count = np.unique(persons[order], return_index=True, return_counts=True)
C = np.zeros((len(names), X.shape[1]), np.float32)
for k, (s, n) in enumerate(zip(start, count)):
    rows = np.sort(order[s:s + n])
    v = np.asarray(X[rows], np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    m = v.mean(0)
    C[k] = m / (np.linalg.norm(m) + 1e-8)
is_aux = np.array([n.split("|")[0] in ("voxceleb2", "voxblink") for n in names])
lab, aux = np.flatnonzero(~is_aux), np.flatnonzero(is_aux)
S = C[lab] @ C[aux].T
rows = []
for i, li in enumerate(lab):
    for j in np.flatnonzero(S[i] >= REPORT):
        rows.append(dict(labelled=names[li], aux=names[aux[j]], cos=round(float(S[i, j]), 4), flagged=bool(S[i, j] >= THR)))
T = pd.DataFrame(rows, columns=["labelled", "aux", "cos", "flagged"]).sort_values("cos", ascending=False)
T.to_csv(OUT / "aux_overlap.csv", index=False)
flag = T[T.flagged]
json.dump({"threshold": THR, "n_labelled_persons": int(len(lab)), "n_aux_persons": int(len(aux)),
           "max_cos_per_labelled_quantiles": np.percentile(S.max(1), [50, 90, 99, 100]).round(4).tolist(),
           "aux_exclude": sorted(flag["aux"].unique().tolist()), "labelled_hit": sorted(flag["labelled"].unique().tolist())},
          open(OUT / "aux_exclude.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"{len(lab)} người có nhãn / validation, {len(aux)} người phụ; cos lớn nhất mỗi người có nhãn (trung vị, p90, p99, max): "
      f"{np.percentile(S.max(1), [50, 90, 99, 100]).round(3).tolist()}")
print(f"nghi trùng (≥ {THR}): {len(flag)} cặp, {flag['aux'].nunique()} người phụ, {flag['labelled'].nunique()} người có nhãn")
print(T.head(15).to_string(index=False))
