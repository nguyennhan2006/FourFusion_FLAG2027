# %% [markdown]
# # 56. EXTV3-01: giới, kiểm trùng người và cặp thử của MAV-Celeb v3
#
# Notebook này làm bước 3 của `Experiment/EXTV3-01/README.md` (luật §2–§4, ghi 12/12, trước khi có điểm), trên Kaggle CPU vì máy quá tải. Không học gì trên v3 ngoài việc đọc đặc trưng mặt đã trích.
#
# Cần gắn: `flag2027-1354-traindev-p` (bảng giới người train), relay `flag2027-r01-feats-p` (ImageBind, VGG-Face, `face_pmale` của mọi người có nhãn và người phụ), `flag2027-r01-v3-p` (bảng mục v3) và output notebook 01 trên `MANIFEST_v3.csv` (biến `V3_01` = slug, mặc định `flag-2027-r01-01-v3`). Output (`oof_trials_v3.csv`, `MANIFEST_v3.csv`, `v3_gender.csv`, `v3_overlap.csv`, `prep.json`) đi vào relay `flag2027-r01-v3feats-p` cho notebook 20 / 21 / 22.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Tìm đầu vào và nạp bảng mục v3 kèm ngôn ngữ, video của từng file.

# %%
print("[cell] 1. chuẩn bị", flush=True)
print("[boot] 56: EXTV3-01 giới, kiểm trùng, cặp thử", flush=True)

import os, json, shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

IN = Path("/kaggle/input")
OUT = Path("/kaggle/working")


def under(name):
    # thư mục đầu vào tên `name` (dataset hoặc output notebook), ở độ sâu nhỏ nhất
    for d in (1, 2, 3, 4):
        hits = [p for p in IN.glob("/".join(["*"] * (d - 1) + [name])) if p.is_dir()]
        if hits:
            return hits[0]
    raise AssertionError(f"chưa gắn {name}")


def one(root, pattern):
    # file khớp `pattern` ở độ sâu nhỏ nhất dưới `root` (không rglob: traindev-p có hàng trăm nghìn file)
    for d in range(7):
        hits = sorted(root.glob("/".join(["*"] * d + [pattern])))
        if hits:
            assert len(hits) == 1, (root, pattern, hits)
            return hits[0]
    raise AssertionError((root, pattern))


MAIN_FEATS = under("flag2027-r01-feats-p")
V3_MEDIA = under("flag2027-r01-v3-p")
V3_01 = under(os.environ.get("V3_01", "flag-2027-r01-01-v3"))      # output notebook 01 trên MANIFEST_v3.csv
PERSONS = one(under("flag2027-1354-traindev-p"), "train/split_tables/persons.csv")
THR, REPORT, MIN_CLEAN = 0.698, 0.60, 25
N_FOLDS, PER_CELL, TRIAL_SEED = 5, 500, 0
AUX = ("voxceleb2", "voxblink")


def load(folder, name):
    return pd.read_csv(folder / "faces_index.csv"), np.load(folder / f"{name}.npy", mmap_mode="r")


def unit(x):
    x = np.nan_to_num(np.asarray(x, np.float32))
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def centroids(persons, X):
    order = np.argsort(persons, kind="stable")
    names, start, count = np.unique(persons[order], return_index=True, return_counts=True)
    C = np.zeros((len(names), X.shape[1]), np.float32)
    for k, (s, n) in enumerate(zip(start, count)):
        m = unit(X[np.sort(order[s:s + n])]).mean(0)
        C[k] = m / (np.linalg.norm(m) + 1e-8)
    return names, C


manifest = pd.read_csv(one(V3_MEDIA, "MANIFEST_v3.csv"))
files = pd.read_csv(one(V3_MEDIA, "v3_files.csv"))
manifest = manifest.merge(files[["relpath", "lang", "video"]], on="relpath", how="left", validate="1:1")
assert manifest["lang"].notna().all() and manifest["video"].notna().all()
info = {}

# %% [markdown]
# ## Cell 2. Giới
#
# Bản phát hành không có metadata, nên giới của mỗi người v3 = đa số của pf từng ảnh (README §2). pf học lại đúng như Cell 8 notebook 01 (hồi quy logistic C = 1 trên ImageBind mặt chuẩn hoá của người train có nhãn); kiểm bản học lại khớp `face_pmale` của relay.

# %%
print("[cell] 2. giới", flush=True)
idx, ib = load(one(MAIN_FEATS, "face_imagebind.npy").parent, "face_imagebind")
persons = pd.read_csv(PERSONS)
gender_of = dict(zip(persons["person"], persons["gender"]))
ib = np.asarray(ib, np.float32)
ok = np.isfinite(ib).all(1)
labelled = (idx["split"] == "train").to_numpy() & idx["person"].isin(gender_of).to_numpy() & ok
y = (idx.loc[labelled, "person"].map(gender_of) == "M").astype(int).to_numpy()
probe = LogisticRegression(C=1.0, max_iter=5000).fit(unit(ib)[labelled], y)
p_main = probe.predict_proba(unit(ib))[:, 1]
ref = np.load(one(MAIN_FEATS, "face_pmale.npy"))[:, 0]
diff = np.abs(p_main - ref)[ok]
info["pf_refit"] = {"n_train_images": int(labelled.sum()), "max_abs_diff_vs_face_pmale": float(diff.max()),
                    "side_agree": float(((p_main >= 0.5) == (ref >= 0.5))[ok].mean())}
print("pf học lại so với face_pmale chính:", info["pf_refit"], flush=True)
assert info["pf_refit"]["side_agree"] > 0.999, "pf học lại không khớp notebook 01"
del ib
v3_idx, v3_ib = load(one(V3_01, "face_imagebind.npy").parent, "face_imagebind")
v3_ib = np.asarray(v3_ib, np.float32)
pf = pd.DataFrame({"relpath": v3_idx["relpath"], "person": v3_idx["person"], "p": probe.predict_proba(unit(v3_ib))[:, 1]})
pf = pf[np.isfinite(v3_ib).all(1)]
G = pf.groupby("person").agg(n=("p", "size"), male_share=("p", lambda s: float((s >= 0.5).mean())), p_mean=("p", "mean"))
G["gender"] = np.where(G["male_share"] > 0.5, "M", np.where(G["male_share"] < 0.5, "F", np.where(G["p_mean"] >= 0.5, "M", "F")))
G["agree_mean_rule"] = (G["gender"] == np.where(G["p_mean"] >= 0.5, "M", "F"))
G.reset_index().to_csv(OUT / "v3_gender.csv", index=False)
info["gender"] = {"counts": G["gender"].value_counts().to_dict(), "ties": int((G["male_share"] == 0.5).sum()),
                  "min_majority_share": float(np.maximum(G["male_share"], 1 - G["male_share"]).min()),
                  "agree_mean_rule": float(G["agree_mean_rule"].mean())}
print("giới v3:", info["gender"], flush=True)

# %% [markdown]
# ## Cell 3. Kiểm trùng người
#
# Như ISPA-FACTOR-01 §3b: tâm VGG-Face mỗi người v3 so với tâm của mọi người có nhãn và mọi người phụ (VoxCeleb2, VoxBlink), cờ khi cos ≥ 0.698. Tập chính = người không bị cờ nếu còn ≥ 25, nếu không thì mọi người ("in-pool").

# %%
print("[cell] 3. kiểm trùng người", flush=True)
idx, X = load(one(MAIN_FEATS, "face_vggface.npy").parent, "face_vggface")
names_all = np.where(idx["source"].isin(AUX), idx["source"] + "|" + idx["person"].astype(str), idx["person"].astype(str))
names, C = centroids(names_all, X)
is_aux = np.array([n.split("|")[0] in AUX for n in names])
v3_idx, v3_X = load(one(V3_01, "face_vggface.npy").parent, "face_vggface")
v3_names, v3_C = centroids(v3_idx["person"].astype(str).to_numpy(), v3_X)
S = v3_C @ C.T
rows = []
for i, p in enumerate(v3_names):
    for j in np.flatnonzero(S[i] >= REPORT):
        rows.append(dict(v3_person=p, other=names[j], group="aux" if is_aux[j] else "labelled", cos=round(float(S[i, j]), 4),
                         flagged=bool(S[i, j] >= THR)))
T = pd.DataFrame(rows, columns=["v3_person", "other", "group", "cos", "flagged"]).sort_values("cos", ascending=False)
T.to_csv(OUT / "v3_overlap.csv", index=False)
flagged = sorted(T.loc[T["flagged"], "v3_person"].unique())
clean = sorted(set(v3_names) - set(flagged))
in_pool = len(clean) < MIN_CLEAN
primary = sorted(v3_names) if in_pool else clean
# Trùng giữa các người v3 với nhau (cùng người hai id) chỉ báo, không đổi luật.
SV = v3_C @ v3_C.T
np.fill_diagonal(SV, -1)
info["overlap"] = {"threshold": THR, "n_v3": int(len(v3_names)), "n_labelled": int((~is_aux).sum()), "n_aux": int(is_aux.sum()),
                   "max_cos_quantiles_labelled": np.percentile(S[:, ~is_aux].max(1), [50, 90, 100]).round(4).tolist(),
                   "max_cos_quantiles_aux": np.percentile(S[:, is_aux].max(1), [50, 90, 100]).round(4).tolist(),
                   "flagged": flagged, "n_flagged_by_labelled": int(T.loc[T.flagged & (T.group == "labelled"), "v3_person"].nunique()),
                   "n_flagged_by_aux": int(T.loc[T.flagged & (T.group == "aux"), "v3_person"].nunique()),
                   "n_clean": len(clean), "primary": "in-pool (all persons)" if in_pool else "unflagged persons",
                   "v3_within_max_cos": float(SV.max())}
print("kiểm trùng:", {k: v for k, v in info["overlap"].items() if k != "flagged"}, "| bị cờ:", len(flagged), flush=True)

# %% [markdown]
# ## Cell 4. Cặp thử
#
# 5 fold theo người, phân tầng theo giới; ô `v3_en` / `v3_de` × `ng` / `g` × nhãn, tối đa 500 cặp khác nhau mỗi fold, hạt giống 0. Dương: giọng người a ở ngôn ngữ L với mặt của a từ id video khác. Âm: mặt người b ≠ a cùng fold (ô g: cùng giới). Có người bị cờ thì thêm ô `v3all_*` (mọi người, cùng cách dựng) cho độ nhạy.

# %%
print("[cell] 4. cặp thử", flush=True)
gender = G["gender"].to_dict()
faces = manifest[(manifest["kind"] == "face") & manifest["relpath"].isin(set(pf["relpath"]))]
voices = manifest[manifest["kind"] == "voice"]


def build(people_all, cell_prefix, key_prefix):
    rng = np.random.default_rng(TRIAL_SEED)
    fold_of = {}
    for g in sorted({gender[p] for p in people_all}):
        people = [p for p in people_all if gender[p] == g]
        people = [people[i] for i in rng.permutation(len(people))]
        for i, p in enumerate(people):
            fold_of[p] = i % N_FOLDS + 1
    faces_of = dict(tuple(faces[faces["person"].isin(people_all)].groupby("person")))
    trials, short = [], {}
    for fold in range(1, N_FOLDS + 1):
        people = sorted(p for p in people_all if fold_of[p] == fold)
        for lang, cell in (("English", f"{cell_prefix}_en"), ("German", f"{cell_prefix}_de")):
            vo = voices[(voices["lang"] == lang) & voices["person"].isin(people)]
            voices_of = dict(tuple(vo.groupby("person")))
            speakers = sorted(voices_of)
            for protocol in ("ng", "g"):
                for label in (1, 0):
                    seen, tries = set(), 0
                    while speakers and len(seen) < PER_CELL and tries < 50 * PER_CELL:   # fold rỗng chỉ có ở smoke
                        tries += 1
                        a = speakers[rng.integers(len(speakers))]
                        v = voices_of[a].iloc[rng.integers(len(voices_of[a]))]
                        if label == 1:
                            pool, b = faces_of[a][faces_of[a]["video"] != v["video"]], a
                        else:
                            cand = [p for p in people if p != a and (protocol == "ng" or gender[p] == gender[a])]
                            if not cand:
                                continue
                            b = cand[rng.integers(len(cand))]
                            pool = faces_of[b]
                        if not len(pool):
                            continue
                        f = pool.iloc[rng.integers(len(pool))]
                        if (f["relpath"], v["relpath"]) in seen:
                            continue
                        seen.add((f["relpath"], v["relpath"]))
                        trials.append(dict(fold=fold, cell=cell, protocol=protocol, label=label, face=f["relpath"],
                                           voice=v["relpath"], face_person=b, voice_person=a,
                                           same_gender=int(gender[a] == gender[b]), face_video=f["video"], voice_video=v["video"]))
                    if len(seen) < PER_CELL:
                        short[f"{fold}/{cell}/{protocol}/{label}"] = len(seen)
    T = pd.DataFrame(trials)
    T.insert(0, "key", [f"{key_prefix}{i:06d}" for i in range(len(T))])
    return T, fold_of, short


T, fold_of, short = build(primary, "v3", "v3")
parts, extra = [T], {}
if flagged and not in_pool:
    T_all, fold_all, short_all = build(sorted(v3_names), "v3all", "v3all")
    parts.append(T_all)
    extra = {"n_pairs_all": int(len(T_all)), "short_all": short_all}
trials = pd.concat(parts, ignore_index=True)
trials.drop(columns=["face_video", "voice_video"]).to_csv(OUT / "oof_trials_v3.csv", index=False)
pos = T[T["label"] == 1]
info["trials"] = {"n_pairs": int(len(T)), "by_cell": {"/".join(map(str, k)): int(v) for k, v in
                                                       T.groupby(["cell", "protocol", "label"]).size().items()}, "short": short,
                  "fold_x_gender": pd.crosstab(pd.Series(fold_of), pd.Series(gender)).to_dict(),
                  "pos_other_video": float((pos["face_video"] != pos["voice_video"]).mean()),
                  "pos_face_other_language": float((pos["face"].str.split("/").str[4] != pos["voice"].str.split("/").str[4]).mean()),
                  "g_same_gender": float(T.loc[T["protocol"] == "g", "same_gender"].mean()),
                  "ng_neg_same_gender": float(T.loc[(T["protocol"] == "ng") & (T["label"] == 0), "same_gender"].mean()),
                  "persons_primary": len(primary), **extra}
print("cặp thử:", info["trials"], flush=True)
json.dump(info, open(OUT / "prep.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
shutil.copy2(one(V3_MEDIA, "MANIFEST_v3.csv"), OUT / "MANIFEST_v3.csv")   # relay v3feats mang theo cho notebook 20 / 21 / 22
