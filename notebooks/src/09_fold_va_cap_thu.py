# %% [markdown]
# # 09. Fold, cặp thử OOF và bảng hàng ghép
#
# Các đầu học của H7s (LPCA, ISPA, XALL, T3) đều cần hai thứ ngoài đặc trưng. Thứ nhất là điểm OOF (out-of-fold) trên người train, để học bộ trộn mà không đụng tập dev. Thứ hai là các "hàng ghép", tức một ảnh mặt và một file giọng của cùng người lấy từ cùng video, là đơn vị dữ liệu của đầu ISPA, XALL và T3. Notebook này dựng cả hai một lần để mọi notebook sau dùng chung, nhờ đó các đầu được so trên cùng fold và cùng cặp thử.
#
# Notebook chỉ chạy CPU, vài phút. Cần gắn bộ dữ liệu r01 (README mục 3).

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Bảng split của tập train ghi đường dẫn dạng `v4/faces/...`; hàm `dataset_path` đổi sang đường dẫn trong dataset (`train/btc_v4/faces/...`), cũng là khoá của mọi file đặc trưng. Người VoxCeleb2 và VoxBlink chỉ có trong `MANIFEST.csv`.

# %%
print("[cell] 1. chuẩn bị", flush=True)
print("[boot] 09: fold, cặp thử OOF, hàng ghép", flush=True)

import os, glob, json
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------- Cấu hình ----------------
N_FOLDS = 5
FOLD_SEED = 2027
TRIAL_SEED = 2028
PAIR_SEED = 2029
TRIALS_PER_CELL = 1500         # mỗi fold, mỗi ô, mỗi giao thức: 1 500 cặp đúng + 1 500 cặp sai
if os.environ.get("SMOKE", "0") == "1":
    TRIALS_PER_CELL = 60
SOURCE_NAME = {"v4": "btc_v4", "mav_v1": "mavceleb_v1", "mav_v2": "mavceleb_v2"}
OUT = Path("/kaggle/working") if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else Path("out_09")
OUT.mkdir(parents=True, exist_ok=True)


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]


def find_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn bộ dữ liệu r01 hoặc đặt DATA_ROOT")


def find_file(name):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(name)


def dataset_path(split_relpath, split):
    source, rest = split_relpath.split("/", 1)
    return f"{split}/{SOURCE_NAME[source]}/{rest}"


TRAIN_BASE, DEV_BASE = find_base("train"), find_base("dev")
persons = pd.read_csv(TRAIN_BASE / "train/split_tables/persons.csv")
split_manifest = pd.read_csv(TRAIN_BASE / "train/split_tables/manifest.csv")
split_manifest["path"] = [dataset_path(p, "train") for p in split_manifest["relpath"]]
print("người train có nhãn:", len(persons), persons.groupby(["src", "gender"]).size().to_dict())

# %% [markdown]
# ## Cell 2. Chia fold
#
# Người được chia theo nhóm danh tính: hai mã người trỏ cùng một người thật (ví dụ một người có mặt ở cả bản 4 lẫn MAV-Celeb) luôn rơi vào cùng fold, để không người nào vừa được học vừa được chấm. Nhóm được xếp theo giới, xáo trong từng giới rồi chia vòng tròn vào 5 fold, nên mỗi fold có tỉ lệ nam nữ gần như nhau.

# %%
print("[cell] 2. chia fold theo nhóm danh tính, cân giới", flush=True)
rng = np.random.default_rng(FOLD_SEED)
groups = persons.groupby("group")["gender"].first()
ordered = []
for gender in ("F", "M"):
    names = sorted(groups[groups == gender].index)
    rng.shuffle(names)
    ordered += names
fold_of_group = {g: 1 + i % N_FOLDS for i, g in enumerate(ordered)}
persons["fold"] = persons["group"].map(fold_of_group)
persons["source"] = persons["src"].map(SOURCE_NAME)
persons[["person", "source", "group", "gender", "fold"]].to_csv(OUT / "folds.csv", index=False)
print(persons.groupby(["fold", "src"]).size().unstack(fill_value=0))

# %% [markdown]
# ## Cell 3. Cặp thử OOF
#
# Mỗi fold có cặp thử riêng, chỉ gồm người của fold đó, chia theo hai ô giống dev: `v4_en` (người bản 4) và `en_ext` (người MAV-Celeb, tiếng Anh). Cặp đúng là giọng của một người với một ảnh mặt của chính người đó lấy từ video khác (nếu người đó chỉ có một video thì lấy ảnh bất kỳ). Cặp sai ghép giọng của một người với mặt của người khác nhóm danh tính; ở giao thức `g` hai người phải cùng giới, như các file "gender" của cuộc thi.
#
# Khi đầu học được chấm trên fold k, nó đã được học trên bốn fold còn lại, nên điểm của các cặp này là điểm OOF.

# %%
print("[cell] 3. cặp thử OOF", flush=True)
labelled = split_manifest[split_manifest["person"].isin(persons["person"])]
faces_of = labelled[labelled["kind"] == "face"].groupby("person")
voices_of = labelled[labelled["kind"] == "voice"].groupby("person")
gender_of = dict(zip(persons["person"], persons["gender"]))
group_of = dict(zip(persons["person"], persons["group"]))
trial_rng = np.random.default_rng(TRIAL_SEED)


def sample_trials(fold, cell, people, protocol):
    rows = []
    people = [p for p in people if p in faces_of.groups and p in voices_of.groups]
    for label in (1, 0):
        for _ in range(TRIALS_PER_CELL):
            a = people[trial_rng.integers(len(people))]
            voice = voices_of.get_group(a).iloc[trial_rng.integers(len(voices_of.get_group(a)))]
            if label == 1:
                b = a
                person_faces = faces_of.get_group(a)
                other_video = person_faces[person_faces["video"] != voice["video"]]
                pool = other_video if len(other_video) else person_faces
            else:
                candidates = [p for p in people if group_of[p] != group_of[a]
                              and (protocol == "ng" or gender_of[p] == gender_of[a])]
                b = candidates[trial_rng.integers(len(candidates))]
                pool = faces_of.get_group(b)
            face = pool.iloc[trial_rng.integers(len(pool))]
            rows.append(dict(fold=fold, cell=cell, protocol=protocol, label=label, face=face["path"], voice=voice["path"],
                             face_person=b, voice_person=a, same_gender=int(gender_of[a] == gender_of[b])))
    return rows


trials = []
for fold in range(1, N_FOLDS + 1):
    in_fold = persons[persons["fold"] == fold]
    for cell, sources in (("v4_en", ["v4"]), ("en_ext", ["mav_v1", "mav_v2"])):
        people = sorted(in_fold.loc[in_fold["src"].isin(sources), "person"])
        for protocol in ("ng", "g"):
            trials += sample_trials(fold, cell, people, protocol)
oof = pd.DataFrame(trials)
oof.insert(0, "key", [f"oof{i:06d}" for i in range(len(oof))])
oof.to_csv(OUT / "oof_trials.csv", index=False)
print("cặp thử OOF:", len(oof), oof.groupby(["fold", "cell", "protocol", "label"]).size().unstack().head(8).to_dict())

# %% [markdown]
# ## Cell 4. Cặp thử dev
#
# Cặp thử dev chép từ `dev/split_tables/trials.csv`, chỉ đổi đường dẫn sang dạng của dataset. Các notebook đầu học chấm đúng bảng này, nhờ vậy mọi dòng của bảng kết quả dùng cùng một bộ cặp.

# %%
print("[cell] 4. cặp thử dev", flush=True)
dev = pd.read_csv(DEV_BASE / "dev/split_tables/trials.csv")
dev["face"] = [dataset_path(p, "dev") for p in dev["face"]]
dev["voice"] = [dataset_path(p, "dev") for p in dev["voice"]]
dev[["key", "cell", "protocol", "label", "face", "voice", "face_person", "voice_person", "same_gender", "lang"]].to_csv(
    OUT / "dev_trials.csv", index=False)
print("cặp thử dev:", len(dev), dev.groupby(["cell", "protocol"]).size().to_dict())

# %% [markdown]
# ## Cell 5. Hàng ghép mặt–giọng
#
# Một hàng ghép là một file giọng cùng một ảnh mặt của cùng người. Có hai loại hàng:
#
# - Người có nhãn (`rows_labelled.csv`): mặt và giọng cùng video. Với bản 4, mỗi đoạn có đúng một ảnh và một file giọng cùng tên; với MAV-Celeb, ảnh được chọn ngẫu nhiên trong các ảnh của cùng video, file giọng không có ảnh cùng video thì bỏ. Bảng có cột fold để các notebook sau loại người của fold đang chấm.
# - Người phụ VoxCeleb2 và VoxBlink (`rows_aux.csv`): mặt lấy từ một video khác của cùng người, nếu người đó chỉ có một video thì lấy ảnh bất kỳ. File giọng thứ j của một người nhận ảnh thứ j (quay vòng) trong danh sách ảnh hợp lệ. Khoá người là `nguồn|người` vì mã của hai nguồn trùng dạng.

# %%
print("[cell] 5. hàng ghép mặt-giọng", flush=True)
pair_rng = np.random.default_rng(PAIR_SEED)


def same_video_rows(faces, voices, person_col):
    face_groups = faces.groupby([person_col, "video"])["path"].apply(list).to_dict()
    out = []
    for r in voices.itertuples(index=False):
        candidates = face_groups.get((getattr(r, person_col), r.video))
        if candidates:
            out.append((getattr(r, person_col), r.video, candidates[pair_rng.integers(len(candidates))], r.path))
    return pd.DataFrame(out, columns=[person_col, "video", "face", "voice"])


rows_labelled = same_video_rows(labelled[labelled["kind"] == "face"], labelled[labelled["kind"] == "voice"], "person")
rows_labelled = rows_labelled.merge(persons[["person", "source", "group", "gender", "fold"]], on="person")
rows_labelled.to_csv(OUT / "rows_labelled.csv", index=False)
print("hàng ghép có nhãn:", len(rows_labelled), rows_labelled.groupby("source").size().to_dict())

manifest = pd.read_csv(find_file("MANIFEST.csv"))
aux = manifest[(manifest["split"] == "train") & manifest["source"].isin(["voxceleb2", "voxblink"])].copy()
aux["id"] = aux["source"] + "|" + aux["person"].astype(str)
aux["video"] = [p.split("/")[4] for p in aux["relpath"]]
aux["path"] = aux["relpath"]


def other_video_rows(faces, voices):
    face_groups = {k: d for k, d in faces.groupby("id")}
    out = []
    for person, person_voices in voices.groupby("id"):
        person_faces = face_groups.get(person)
        if person_faces is None:
            continue
        for j, r in enumerate(person_voices.sort_values("path").itertuples(index=False)):
            candidates = person_faces.loc[person_faces["video"] != r.video, "path"].sort_values().tolist()
            if not candidates:
                candidates = person_faces["path"].sort_values().tolist()
            out.append((person, r.video, candidates[j % len(candidates)], r.path))
    return pd.DataFrame(out, columns=["id", "video", "face", "voice"])


rows_aux = other_video_rows(aux[aux["kind"] == "face"], aux[aux["kind"] == "voice"])
rows_aux["source"] = [s.split("|")[0] for s in rows_aux["id"]]
rows_aux.to_csv(OUT / "rows_aux.csv", index=False)
print("hàng ghép phụ:", len(rows_aux), rows_aux.groupby("source")["id"].nunique().to_dict(), "người")

json.dump({"folds": N_FOLDS, "fold_seed": FOLD_SEED, "trials_per_cell": TRIALS_PER_CELL,
           "oof_trials": len(oof), "dev_trials": len(dev), "rows_labelled": len(rows_labelled), "rows_aux": len(rows_aux)},
          open(OUT / "manifest_09.json", "w", encoding="utf-8"), indent=1)
print("xong:", sorted(p.name for p in OUT.iterdir()))
