# %% [markdown]
# # Dòng 1. Official Baseline (VGG-Face + ECAPA)
#
# Notebook này tái lập baseline của Ban tổ chức FLAG 2027 trên split REPRO-01. Mô hình là FOP (Fusion and Orthogonal Projection): hai nhánh mạng nhỏ đưa đặc trưng mặt VGG-Face (4 096 chiều) và đặc trưng giọng ECAPA (192 chiều) về cùng một không gian 128 chiều, học bằng phân loại danh tính cộng một số hạng chiếu trực giao. Ban tổ chức chỉ học trên 56 người bản 4; trong bảng REPRO-01 mọi dòng học trên cùng một tập train (người có nhãn bản 4, MAV-Celeb bản 1 và 2 cộng người phụ VoxCeleb2 và VoxBlink), nên dòng 1 học trên toàn bộ tập đó và chỉ giữ công thức học của Ban tổ chức (tối đa 50 epoch).
#
# Mọi lựa chọn bên trong (hệ số α của số hạng trực giao, số epoch) được làm trên một split trong gồm 20 % người train, chưa bao giờ nhìn tập dev. Notebook chạy ba seed, chấm cả ba trên dev rồi báo trung bình.
#
# Cần gắn dataset `ngnnguynchn/flag2027-1354-traindev-p` (để lấy danh sách người, video và cặp thử) và output của notebook đặc trưng (`face_vggface.npy`, `voice_ecapa_btc.npy`). Với dữ liệu chỉ gồm người có nhãn, ba seed mất khoảng 1 giờ GPU; tập train nay có thêm người phụ (khoảng 7 lần số cặp học), nên mỗi seed chạy thành một notebook riêng (`SEEDS=1`, `2`, `3`), tiến độ in 20 epoch một lần. Kết quả là file `scores_row1_btc.csv` (điểm từng cặp thử dev) và `results_row1_btc.json` (bảng EER).

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình chứa mọi con số của công thức. Hai hàm tìm đường dẫn giúp notebook chạy được dù Kaggle giải nén dataset vào thư mục lồng thêm một cấp: `find_base` tìm thư mục chứa `train/` hoặc `dev/`, `find_file` tìm file đặc trưng theo tên.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, tìm dữ liệu", flush=True)
print("[boot] dòng 1: baseline FOP của Ban tổ chức", flush=True)

import os, glob, copy, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_curve

# ---------------- Cấu hình ----------------
ROW = "row1_btc"                       # tên dòng trong bảng, dùng đặt tên file kết quả
TRAIN_SOURCES = ["btc_v4", "mavceleb_v1", "mavceleb_v2"]   # người có nhãn dùng để học (như mọi dòng)
AUX_SOURCES = ["voxceleb2", "voxblink"]                     # người phụ dùng để học (như mọi dòng)
MAX_EPOCHS = 50                        # số epoch tối đa khi chọn trên split trong (công thức của Ban tổ chức)
ALPHAS = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]  # các giá trị α được thử
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3").split(",")]   # mỗi seed có thể chạy thành một notebook riêng
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
BATCH_SIZE = 128
INNER_FRACTION = 0.2                   # tỉ lệ người train để làm split trong
INNER_PAIRS_PER_PERSON = 10            # số cặp đúng (và số cặp sai cùng giới) mỗi người của split trong
N_BOOTSTRAP = 1000
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử nhanh để kiểm code: 2 giá trị alpha, 2 epoch, 1 seed
if SMOKE:
    ALPHAS, MAX_EPOCHS, SEEDS, N_BOOTSTRAP = [0.0, 1.0], 2, [1], 20
if len(SEEDS) == 1:
    ROW = f"{ROW}_s{SEEDS[0]}"          # một seed mỗi notebook: file scores_<dòng>_s<seed>.csv, notebook 40 ghép các seed

FACE_FEATURE, VOICE_FEATURE = "vggface", "ecapa_btc"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_" + ROW)
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SOURCE_NAME = {"v4": "btc_v4", "mav_v1": "mavceleb_v1", "mav_v2": "mavceleb_v2"}   # tên nguồn trong bảng split -> tên thư mục


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]


def find_base(split):
    # Trả về thư mục B sao cho B/<split>/split_tables tồn tại (split là "train" hoặc "dev").
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


def find_file(name):
    # Tìm một file đặc trưng theo tên trong các dataset / output đã gắn.
    roots = [r for r in (os.environ.get("FEATURE_ROOT", ""),) if r] + search_roots()
    for root in roots:
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"không thấy {name}: hãy gắn output của notebook đặc trưng")


TRAIN_BASE, DEV_BASE = find_base("train"), find_base("dev")
print("thiết bị:", DEVICE)
print("train:", TRAIN_BASE / "train")
print("dev:  ", DEV_BASE / "dev")

# %% [markdown]
# ## Cell 2. Đọc dữ liệu
#
# Bảng `train/split_tables/manifest.csv` liệt kê mọi file media của tập train, kèm người, nhóm danh tính, giới và video. Đường dẫn trong bảng có dạng `v4/faces/...`; hàm `dataset_path` đổi nó sang đường dẫn trong dataset (`train/btc_v4/faces/...`), là khoá của file đặc trưng.
#
# Mỗi file đặc trưng là một ma trận, dòng thứ *i* ứng với dòng thứ *i* của file chỉ mục `faces_index.csv` hoặc `voices_index.csv` nằm cùng thư mục. Hai từ điển `face_row` và `voice_row` cho biết đặc trưng của một file nằm ở dòng nào.
#
# Cặp thử dev lấy từ `dev/split_tables/trials.csv`. Mỗi cặp có ô (`v4_en`, `en_ext`, `urdu`), giao thức (`ng` hoặc `g`) và nhãn (1 = cùng người).

# %%
print("[cell] 2. đọc bảng split, đặc trưng và cặp thử dev", flush=True)


def dataset_path(split_relpath, split):
    # "v4/faces/English/id001/00001.jpg" -> "train/btc_v4/faces/English/id001/00001.jpg"
    source, rest = split_relpath.split("/", 1)
    return f"{split}/{SOURCE_NAME[source]}/{rest}"


def load_feature(kind, name):
    # kind = "face" hoặc "voice"; trả về ma trận đặc trưng và từ điển đường dẫn -> số dòng.
    matrix_path = find_file(f"{kind}_{name}.npy")
    index = pd.read_csv(matrix_path.parent / f"{kind}s_index.csv")
    matrix = np.load(matrix_path).astype("float32")
    assert len(matrix) == len(index), f"{matrix_path.name}: số dòng khác file chỉ mục"
    return matrix, dict(zip(index["relpath"], range(len(index))))


manifest = pd.read_csv(TRAIN_BASE / "train/split_tables/manifest.csv")
manifest["path"] = [dataset_path(p, "train") for p in manifest["relpath"]]
manifest["source"] = manifest["src"].map(SOURCE_NAME)
persons = pd.read_csv(TRAIN_BASE / "train/split_tables/persons.csv")
persons["source"] = persons["src"].map(SOURCE_NAME)


def find_manifest():
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, "MANIFEST.csv"))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError("không thấy MANIFEST.csv của dataset flag2027-1354-traindev-p")


# Người phụ VoxCeleb2 / VoxBlink của tập train (khoá người `nguồn|người` như notebook 09): như mọi dòng của bảng,
# họ chỉ vào danh sách người học, không vào split trong.
aux = pd.read_csv(find_manifest(), usecols=["split", "source", "kind", "relpath", "person"])
aux = aux[(aux["split"] == "train") & aux["source"].isin(AUX_SOURCES)].copy()
aux["person"] = aux["source"] + "|" + aux["person"].astype(str)
aux["video"] = [p.split("/")[4] for p in aux["relpath"]]
aux["path"] = aux["relpath"]
if SMOKE:
    keep = aux.groupby("source")["person"].apply(lambda s: sorted(set(s))[:6]).explode()
    aux = aux[aux["person"].isin(keep)].groupby(["person", "kind"]).head(4)
AUX_PERSONS = sorted(set(aux.loc[aux["kind"] == "face", "person"]) & set(aux.loc[aux["kind"] == "voice", "person"]))
manifest = pd.concat([manifest, aux[["source", "kind", "person", "video", "path"]]], ignore_index=True)

trials = pd.read_csv(DEV_BASE / "dev/split_tables/trials.csv")
trials["face_path"] = [dataset_path(p, "dev") for p in trials["face"]]
trials["voice_path"] = [dataset_path(p, "dev") for p in trials["voice"]]

face_feat, face_row = load_feature("face", FACE_FEATURE)
voice_feat, voice_row = load_feature("voice", VOICE_FEATURE)
lost = [p for p, k in zip(manifest["path"], manifest["kind"]) if p not in (face_row if k == "face" else voice_row)]
assert not lost, f"{len(lost)} file train không có đặc trưng, ví dụ {lost[:2]}"
FACE_OK = ~np.isnan(face_feat).any(axis=1)        # ảnh / file giọng không đọc được có đặc trưng NaN: không dùng để học
VOICE_OK = ~np.isnan(voice_feat).any(axis=1)
manifest["ok"] = [bool(FACE_OK[face_row[p]]) if k == "face" else bool(VOICE_OK[voice_row[p]])
                  for p, k in zip(manifest["path"], manifest["kind"])]
missing = [p for p in trials["face_path"] if p not in face_row] + [p for p in trials["voice_path"] if p not in voice_row]
assert not missing, f"{len(missing)} file dev không có đặc trưng, ví dụ {missing[:2]}"

train_persons = persons[persons["source"].isin(TRAIN_SOURCES)]
print("người học:", len(train_persons), train_persons.groupby("source").size().to_dict(), "+ người phụ", len(AUX_PERSONS))
print("đặc trưng: mặt", face_feat.shape, "| giọng", voice_feat.shape)
print("cặp thử dev:", len(trials), trials.groupby(["cell", "protocol"]).size().to_dict())

# %% [markdown]
# ## Cell 3. Mô hình FOP và vòng học
#
# Mỗi nhánh của `FOP` là một khối "lớp tuyến tính, BatchNorm, ReLU, dropout 0.5" đưa đặc trưng về 128 chiều, rồi chuẩn hoá độ dài. Khối `GatedFusion` trộn hai vectơ bằng một cổng sigmoid, và lớp phân loại đoán danh tính từ vectơ đã trộn. Mất mát là cross-entropy của phép phân loại cộng α nhân mất mát chiếu trực giao `orthogonal_projection_loss`. Số hạng này kéo các vectơ cùng người về cùng hướng (cosine gần 1) và đẩy các vectơ khác người về vuông góc (cosine gần 0, hệ số 0.7).
#
# Lúc chấm, điểm của một cặp là −‖f − v‖² giữa vectơ mặt và vectơ giọng đã chuẩn hoá; điểm cao nghĩa là cùng người. Cặp học được dựng bởi `make_training_pairs`: ở bản 4, mặt và giọng của cùng một clip; ở MAV-Celeb, VoxCeleb2 và VoxBlink, mỗi file giọng ghép với một khung mặt của cùng video (không có thì lấy một khung bất kỳ của người đó).
#
# `train_fop` học `epochs` epoch. Nếu có hàm `evaluate`, nó đo EER trên split trong sau mỗi epoch và giữ lại epoch tốt nhất.

# %%
print("[cell] 3. định nghĩa FOP, mất mát, cặp học, vòng học", flush=True)


def branch(in_dim, out_dim=128):
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU(), nn.Dropout(0.5))


class GatedFusion(nn.Module):
    # Trộn vectơ mặt f và vectơ giọng v bằng một cổng a = sigmoid(MLP([f, v])).
    def __init__(self, dim=128):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(2 * dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, dim))

    def forward(self, f, v):
        a = torch.sigmoid(self.gate(torch.cat([f, v], dim=1)))
        return a * torch.tanh(f) + (1 - a) * torch.tanh(v)


class FOP(nn.Module):
    def __init__(self, face_dim, voice_dim, n_persons, dim=128):
        super().__init__()
        self.face_branch = branch(face_dim, dim)
        self.voice_branch = branch(voice_dim, dim)
        self.fusion = GatedFusion(dim)
        self.classifier = nn.Linear(dim, n_persons)

    def embed(self, face, voice):
        return F.normalize(self.face_branch(face), dim=1), F.normalize(self.voice_branch(voice), dim=1)

    def forward(self, face, voice):
        f, v = self.embed(face, voice)
        z = self.fusion(f, v)
        return z, self.classifier(z)


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        module.bias.data.fill_(0.01)


def orthogonal_projection_loss(z, labels):
    # (1 - cosine trung bình của cặp cùng người) + 0.7 * |cosine| trung bình của cặp khác người.
    z = F.normalize(z, dim=1)
    same = (labels[:, None] == labels[None, :]).float()
    eye = torch.eye(len(labels), device=z.device)
    positive_mask, negative_mask = same - eye, 1 - same
    cos = z @ z.T
    positive_term = 1 - (positive_mask * cos).sum() / (positive_mask.sum() + 1e-6)
    negative_term = (negative_mask * cos).abs().sum() / (negative_mask.sum() + 1e-6)
    return positive_term + 0.7 * negative_term


def fop_score(model, face, voice):
    # Điểm -||f - v||^2 cho từng cặp (dòng i của face với dòng i của voice).
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(face), 4096):
            f, v = model.embed(torch.tensor(face[start:start + 4096], device=DEVICE),
                               torch.tensor(voice[start:start + 4096], device=DEVICE))
            scores.append(-((f - v) ** 2).sum(dim=1).cpu().numpy())
    return np.concatenate(scores)


def make_training_pairs(person_list, seed):
    # Một cặp (dòng mặt, dòng giọng, người) cho mỗi file giọng của các người trong person_list.
    rng = np.random.default_rng(seed)
    m = manifest[manifest["person"].isin(person_list) & manifest["ok"]]
    faces = m[m["kind"] == "face"]
    face_by_video = {key: d["path"].tolist() for key, d in faces.groupby(["person", "video"])}
    face_by_person = {key: d["path"].tolist() for key, d in faces.groupby("person")}
    face_idx, voice_idx, labels = [], [], []
    for r in m[m["kind"] == "voice"].itertuples():
        candidates = face_by_video.get((r.person, r.video), face_by_person.get(r.person))
        if candidates is None:
            continue
        face_idx.append(face_row[candidates[rng.integers(len(candidates))]])
        voice_idx.append(voice_row[r.path])
        labels.append(r.person)
    return np.array(face_idx), np.array(voice_idx), np.array(labels)


def train_fop(face, voice, labels, alpha, epochs, seed, evaluate=None):
    # Học FOP; trả về (mô hình, epoch tốt nhất theo evaluate hoặc epoch cuối).
    set_seed(seed)
    t0 = time.time()
    classes = {c: i for i, c in enumerate(sorted(set(labels)))}
    y = torch.tensor([classes[c] for c in labels], device=DEVICE)
    face_t, voice_t = torch.tensor(face, device=DEVICE), torch.tensor(voice, device=DEVICE)
    model = FOP(face.shape[1], voice.shape[1], len(classes)).to(DEVICE)
    model.apply(init_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(seed)
    best_eer, best_state, best_epoch = np.inf, None, epochs
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator).to(DEVICE)
        for start in range(0, len(y), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            if len(idx) < 2:
                continue
            z, logits = model(face_t[idx], voice_t[idx])
            loss = F.cross_entropy(logits, y[idx]) + alpha * orthogonal_projection_loss(z, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if evaluate is not None:
            eer = evaluate(model)
            if eer < best_eer:
                best_eer, best_state, best_epoch = eer, copy.deepcopy(model.state_dict()), epoch
        if epoch % 20 == 0 or epoch == epochs:
            print(f"    seed {seed}  alpha {alpha}  epoch {epoch}/{epochs}  ({time.time() - t0:.0f} s)", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_eer


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    # EER (%): điểm trên đường ROC nơi tỉ lệ nhận nhầm = tỉ lệ từ chối nhầm.
    false_accept, true_accept, _ = roc_curve(labels, scores)
    false_reject = 1 - true_accept
    i = np.argmin(np.abs(false_reject - false_accept))
    return 100 * (false_accept[i] + false_reject[i]) / 2

# %% [markdown]
# ## Cell 4. Chọn α và số epoch trên split trong, học lại, chấm dev
#
# Với mỗi seed, `inner_split` để riêng 20 % nhóm danh tính của người học, chia đều theo giới; một nhóm không bao giờ bị cắt đôi. `inner_trials` dựng cặp thử cho các người đó: mỗi người 10 cặp đúng (mặt và giọng khác video khi có thể) và 10 cặp sai **cùng giới**, như ô khó của file thi.
#
# Mỗi α được học trên 80 % người còn lại tới `MAX_EPOCHS` epoch; α và epoch cho EER trong thấp nhất được chọn. Sau đó mô hình học lại trên toàn bộ người học, đúng số epoch đã chọn, rồi chấm mọi cặp thử dev.

# %%
print("[cell] 4. chọn alpha / epoch, học lại, chấm dev", flush=True)


def inner_split(person_table, fraction, seed):
    # Để riêng khoảng `fraction` nhóm danh tính của mỗi giới; trả về (người để học, người của split trong).
    rng = np.random.default_rng(seed)
    group_gender = person_table.groupby("group")["gender"].first()
    inner_groups = set()
    for gender, groups in group_gender.groupby(group_gender):
        k = max(1, int(round(fraction * len(groups))))
        inner_groups |= set(rng.choice(sorted(groups.index), k, replace=False))
    inner = person_table["group"].isin(inner_groups)
    return person_table[~inner]["person"].tolist(), person_table[inner]


def inner_trials(inner_persons, seed):
    # Cặp đúng (khác video khi có thể) và cặp sai cùng giới, INNER_PAIRS_PER_PERSON mỗi người.
    rng = np.random.default_rng(seed)
    m = manifest[manifest["person"].isin(inner_persons["person"])]
    faces = {p: d for p, d in m[m["kind"] == "face"].groupby("person")}
    voices = {p: d for p, d in m[m["kind"] == "voice"].groupby("person")}
    gender = dict(zip(inner_persons["person"], inner_persons["gender"]))
    group = dict(zip(inner_persons["person"], inner_persons["group"]))
    people = sorted(set(faces) & set(voices))
    face_idx, voice_idx, labels = [], [], []
    for p in people:
        negatives = [q for q in people if group[q] != group[p] and gender[q] == gender[p]]
        for _ in range(INNER_PAIRS_PER_PERSON):
            f = faces[p].iloc[rng.integers(len(faces[p]))]
            other_video = voices[p][voices[p]["video"] != f["video"]]
            pool = other_video if len(other_video) else voices[p]
            face_idx.append(face_row[f["path"]]); voice_idx.append(voice_row[pool.iloc[rng.integers(len(pool))]["path"]]); labels.append(1)
            if negatives:
                q = negatives[rng.integers(len(negatives))]
                face_idx.append(face_row[f["path"]]); voice_idx.append(voice_row[voices[q].iloc[rng.integers(len(voices[q]))]["path"]]); labels.append(0)
    return np.array(face_idx), np.array(voice_idx), np.array(labels)


trial_face = np.array([face_row[p] for p in trials["face_path"]])
trial_voice = np.array([voice_row[p] for p in trials["voice_path"]])
scores = trials[["key", "cell", "protocol", "label", "face_person"]].copy()
selection = []

for seed in SEEDS:
    fit_persons, inner_persons = inner_split(train_persons, INNER_FRACTION, seed)
    fi, vi, labels = make_training_pairs(fit_persons + AUX_PERSONS, seed)
    ifi, ivi, ilabels = inner_trials(inner_persons, seed)
    evaluate = lambda model: compute_eer(fop_score(model, face_feat[ifi], voice_feat[ivi]), ilabels)
    best = None
    for alpha in ALPHAS:
        _, epoch, eer = train_fop(face_feat[fi], voice_feat[vi], labels, alpha, MAX_EPOCHS, seed, evaluate)
        print(f"seed {seed}  alpha {alpha:<4}  EER trong {eer:6.2f}  tại epoch {epoch}", flush=True)
        if best is None or eer < best[2]:
            best = (alpha, epoch, eer)
    alpha, epoch, eer = best
    all_fi, all_vi, all_labels = make_training_pairs(train_persons["person"].tolist() + AUX_PERSONS, seed)
    model, _, _ = train_fop(face_feat[all_fi], voice_feat[all_vi], all_labels, alpha, epoch, seed)
    scores[f"score_s{seed}"] = fop_score(model, face_feat[trial_face], voice_feat[trial_voice])
    selection.append({"seed": seed, "alpha": alpha, "epoch": epoch, "inner_eer": eer, "train_pairs": len(all_labels)})
    print(f"seed {seed}: chọn alpha {alpha}, {epoch} epoch; học lại trên {len(all_labels)} cặp", flush=True)

# %% [markdown]
# ## Cell 5. Bảng EER trên dev
#
# Bảng có bốn cột như điểm của Ban tổ chức, với Urdu thay Bangla. Cột English gộp hai ô `v4_en` (14 người bản 4) và `en_ext` (14 người MAV-Celeb bản 1). Cột Urdu là ô `urdu`, gồm cùng 14 người MAV đó nhưng nói tiếng Urdu, thứ tiếng mô hình chưa nghe khi học. Mỗi cột có hai giao thức: `ng` (cặp sai bất kỳ giới) và `g` (cặp sai cùng giới). VAL4 là trung bình bốn cột.
#
# Mỗi seed cho một bảng; dòng "trung bình seed" là trung bình EER của ba bảng. Dòng "ghép seed" chấm bằng trung bình điểm của ba seed; điểm của mọi seed cùng thang −‖f − v‖², nên không cần chuẩn hoá (chuẩn hoá theo trung bình của tập dev là dùng thống kê tập thử, trái luật mức 0). Khoảng tin cậy 95 % của dòng này lấy bằng bootstrap: rút lại 14 + 14 người mặt có hoàn lại 1 000 lần, mỗi lần lấy mọi cặp của người được rút. Với số người ít như vậy, khoảng này rộng vài điểm EER.

# %%
print("[cell] 5. bảng EER, khoảng tin cậy, lưu kết quả", flush=True)
COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}


def eer_table(table, score_column):
    # EER của bốn cột và VAL4 cho một cột điểm.
    row = {}
    for name, (protocol, cells) in COLUMNS.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    row["VAL4"] = np.mean([row[c] for c in COLUMNS])
    return row


def bootstrap_ci(table, score_column, n, seed=0):
    # Khoảng tin cậy 95 % của bốn cột và VAL4, rút lại người mặt có hoàn lại.
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    samples = []
    for _ in range(n):
        sample = pd.concat([by_person[p] for p in rng.choice(people, len(people))])
        samples.append(eer_table(sample, score_column))
    samples = pd.DataFrame(samples)
    return {c: (float(samples[c].quantile(0.025)), float(samples[c].quantile(0.975))) for c in samples.columns}


seed_columns = [f"score_s{s}" for s in SEEDS]
scores["score"] = scores[seed_columns].mean(axis=1)

table = pd.DataFrame({c: eer_table(scores, c) for c in seed_columns}).T
table.loc["trung bình seed"] = table.loc[seed_columns].mean()
table.loc["độ lệch chuẩn seed"] = table.loc[seed_columns].std(ddof=0)
table.loc["ghép seed"] = pd.Series(eer_table(scores, "score"))
ci = bootstrap_ci(scores, "score", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4 (ghép seed): {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")

scores.to_csv(OUT / f"scores_{ROW}.csv", index=False)
json.dump({"row": ROW, "table": table.round(4).to_dict(orient="index"), "ci95": ci, "selection": selection,
           "config": {"train_sources": TRAIN_SOURCES, "aux_sources": AUX_SOURCES, "aux_persons": len(AUX_PERSONS), "max_epochs": MAX_EPOCHS, "alphas": ALPHAS, "seeds": SEEDS}},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
