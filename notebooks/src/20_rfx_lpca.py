# %% [markdown]
# # 20. Bộ chiếu cặp LPCA
#
# LPCA (Large-Scale Pair-Contrastive Alignment) là nửa "đối chiếu cặp quy mô lớn" của H7s. Trong tên file, nó còn mang tên cũ là RFX. Hai lớp chiếu tuyến tính đưa khối đặc trưng mặt (2 560 chiều) và khối đặc trưng giọng (2 432 chiều) vào cùng một không gian 512 chiều. Mỗi bước học lấy 512 người khác nhau, mỗi người một cặp mặt–giọng khác video, và học bằng InfoNCE: cặp của cùng người phải gần nhau hơn mọi cặp chéo trong lô. Kho người gồm cả gần 19 nghìn người VoxCeleb2 và VoxBlink, nên lớp chiếu thấy rất nhiều danh tính dù chỉ có vài chục người có nhãn.
#
# Từ ba lớp chiếu (ba seed) ta lấy ba luồng điểm: cos trong không gian chung (`lpca`), log độ dài vector mặt và vector giọng trước khi chuẩn hoá (`nf`, `nv`). Thêm luồng tuổi (`age`) và bốn điều kiện về giới. Notebook chỉ ghi các luồng này; bộ trộn nằm ở `h7s.py`.
#
# Cần gắn bộ dữ liệu r01 (README mục 3) và output của notebook 01, 02, 03, 04, 09. Chạy trên GPU khoảng 10 phút. Kết quả: `streams_rfx_oof.csv`, `streams_rfx_dev.csv` cho `h7s.py`, trọng số mô hình cuối `rfx_final.pt`, và `results_rfx.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Mọi con số của công thức nằm trong khối Cấu hình và giống hệ đã nộp. Mỗi người được gọi bằng một khoá duy nhất: người có nhãn giữ mã sẵn có (`v4|id002`, `mav_v1|id0001`), người phụ thêm tên nguồn phía trước.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng dữ liệu", flush=True)
print("[boot] 20: bộ chiếu cặp LPCA", flush=True)

import os, glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

# ---------------- Cấu hình ----------------
DIM = 512
DROPOUT_FACE, DROPOUT_VOICE = 0.8, 0.5
LEARNING_RATE, WEIGHT_DECAY = 5e-4, 1e-4
STEPS, WARMUP = 3000, 100
PERSONS_PER_STEP = 512
TAU = 0.05
SEEDS = [1, 2, 3]                     # ba lớp chiếu, điểm là trung bình
PAIRS_PER_PERSON = 64                 # bảng cặp khác video của mỗi người
PAIR_SEED = 20261103
V4_SAME_GENDER_PERSONS, V4_SAME_GENDER_WEIGHT = 32, 0.5
FACE_BLOCKS = ["clip", "imagebind", "clipc5s"]
VOICE_BLOCKS = ["sam", "r221", "ecapa_btc", "whisper", "rn293", "ecapa1024"]
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    STEPS, PERSONS_PER_STEP, SEEDS = 5, 16, [1]

LABELLED = ("btc_v4", "mavceleb_v1", "mavceleb_v2")
OUT = Path("/kaggle/working") if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else Path("out_20")
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]


def find_file(name):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"không thấy {name}: hãy gắn dataset và output của các notebook trước")


def find_all(name):
    # Mọi file tên `name` ở độ sâu nhỏ nhất có file đó. Một đặc trưng có hai file khi có thêm giọng Hindi.
    for depth in range(7):
        hits = sorted({os.path.realpath(h) for root in search_roots() for h in glob.glob(os.path.join(root, *["*"] * depth, name))})
        if hits:
            return [Path(h) for h in hits]
    return []


def video_of(relpath, source):
    parts = relpath.split("/")
    if source in ("mavceleb_v1", "mavceleb_v2"):
        return parts[5]
    if source in ("voxceleb2", "voxblink"):
        return parts[4]
    return parts[-1].rsplit(".", 1)[0]          # bản 4: mỗi đoạn là một video riêng


manifest = pd.read_csv(find_file("MANIFEST.csv"))
for extra in find_all("MANIFEST_hi.csv"):       # tuỳ chọn (tools/make_hindi.py): giọng Hindi, split "hindi", chỉ để chấm
    manifest = pd.concat([manifest, pd.read_csv(extra)], ignore_index=True)
manifest = manifest[manifest["kind"].isin(["face", "voice"])].reset_index(drop=True)
manifest["pid"] = np.where(manifest["source"].isin(LABELLED), manifest["person"],
                           manifest["source"] + "|" + manifest["person"].astype(str))
manifest["video"] = [video_of(r, s) for r, s in zip(manifest["relpath"], manifest["source"])]
faces = manifest[manifest["kind"] == "face"].reset_index(drop=True)
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
face_row = dict(zip(faces["relpath"], range(len(faces))))
voice_row = dict(zip(voices["relpath"], range(len(voices))))

folds = pd.read_csv(find_file("folds.csv"))
fold_of = dict(zip(folds["person"], folds["fold"]))
gender_of = dict(zip(folds["person"], folds["gender"]))
oof_trials = pd.read_csv(find_file("oof_trials.csv"))
for extra in find_all("oof_trials_hi.csv"):     # ô hi_ext: chấm bằng mô hình của các fold khác, không bộ trộn nào học trên ô này
    oof_trials = pd.concat([oof_trials, pd.read_csv(extra)], ignore_index=True)
    print("thêm ô hi_ext:", int((oof_trials["cell"] == "hi_ext").sum()), "cặp thử", flush=True)
dev_trials = pd.read_csv(find_file("dev_trials.csv"))
print("thiết bị:", DEVICE, "| mặt", len(faces), "| giọng", len(voices))
print("cặp thử OOF", len(oof_trials), "| cặp thử dev", len(dev_trials))

# %% [markdown]
# ## Cell 2. Khối đầu vào
#
# Mỗi đặc trưng được chuẩn hoá độ dài riêng rồi ghép nối, nên không khối nào lấn khối khác chỉ vì có độ lớn khác. Phía mặt là `[CLIP-L | ImageBind | CLIP-L có adapter C5s]`, phía giọng là `[SimAM-ResNet100 | ResNet221 | ECAPA của Ban tổ chức | Whisper | ResNet293 | ECAPA1024]`. Khối của file hỏng được đặt bằng 0 khi chấm; file như vậy bị loại khỏi kho học.
#
# Các đặc trưng phụ giữ ở dạng thô: VGG-Face và ECAPA (cho bộ đoán giới), tuổi mặt và tuổi giọng (cho luồng tuổi).

# %%
print("[cell] 2. khối đầu vào", flush=True)


def load_aligned(kind, name, table, lookup):
    # Đưa một file đặc trưng về thứ tự dòng của `table` (mặt hoặc giọng); file không có đặc trưng thành NaN.
    out = None
    for path in find_all(f"{kind}_{name}.npy"):      # thường một file; thêm file của giọng Hindi nếu có
        index = pd.read_csv(path.parent / f"{kind}s_index.csv")
        matrix = np.load(path).astype(np.float32)
        if out is None:
            out = np.full((len(table), matrix.shape[1]), np.nan, np.float32)
        rows = index["relpath"].map(lookup)
        keep = rows.notna().to_numpy()
        out[rows[keep].astype(int).to_numpy()] = matrix[keep]
    if out is None:
        raise FileNotFoundError(f"không thấy {kind}_{name}.npy: hãy gắn dataset và output của các notebook trước")
    return out


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def unit_block(x):
    u = unit(np.nan_to_num(x))
    u[~np.isfinite(x).all(1)] = 0.0
    return u


# Khối của lớp chiếu, cộng đặc trưng phụ cho bộ đoán giới và luồng tuổi.
face_raw = {n: load_aligned("face", n, faces, face_row) for n in dict.fromkeys(FACE_BLOCKS + ["vggface", "age"])}
voice_raw = {n: load_aligned("voice", n, voices, voice_row) for n in dict.fromkeys(VOICE_BLOCKS + ["age_gender"])}
X_face = np.hstack([unit_block(face_raw[n]) for n in FACE_BLOCKS]).astype(np.float16)
X_voice = np.hstack([unit_block(voice_raw[n]) for n in VOICE_BLOCKS]).astype(np.float16)
face_ok = np.all([np.isfinite(face_raw[n]).all(1) for n in FACE_BLOCKS], axis=0)
voice_ok = np.all([np.isfinite(voice_raw[n]).all(1) for n in VOICE_BLOCKS], axis=0)
FACE_GPU = torch.from_numpy(X_face).to(DEVICE)
VOICE_GPU = torch.from_numpy(X_voice).to(DEVICE)
print(f"khối mặt {X_face.shape}, khối giọng {X_voice.shape}; file đủ đặc trưng: mặt {face_ok.mean():.3f}, giọng {voice_ok.mean():.3f}")

# %% [markdown]
# ## Cell 3. Bảng cặp, lớp chiếu và vòng học
#
# `pair_table` lập cho mỗi người 64 cặp (mặt, giọng) ngẫu nhiên với mặt và giọng thuộc hai video khác nhau. Người phụ không có cặp khác video bị bỏ; người bản 4 được dùng cặp cùng đoạn nếu chỉ có một đoạn.
#
# Lớp chiếu mỗi phía là LayerNorm → Dropout → Linear. Dropout rất mạnh ở phía mặt (0,8) vì khối mặt dài và dễ học thuộc. Mỗi bước lấy 512 người không lặp, mỗi người một cặp, tính InfoNCE đối xứng với nhiệt độ 0,05. Thêm một số hạng nhỏ (trọng số 0,5) trên 32 người bản 4 cùng một giới chọn ngẫu nhiên, để lớp chiếu không dựa vào giới. Tốc độ học tăng dần trong 100 bước rồi giữ nguyên.

# %%
print("[cell] 3. bảng cặp, lớp chiếu, vòng học", flush=True)


def pair_table(person_keys, seed):
    rng = np.random.default_rng(seed)
    # chỉ file của split train: giọng Hindi (split "hindi") không bao giờ vào kho học
    face_rows = faces.index[faces["pid"].isin(person_keys) & face_ok & (faces["split"] == "train")].to_numpy()
    voice_rows = voices.index[voices["pid"].isin(person_keys) & voice_ok & (voices["split"] == "train")].to_numpy()
    f_by = pd.Series(face_rows).groupby(faces.loc[face_rows, "pid"].to_numpy()).apply(np.asarray).to_dict()
    v_by = pd.Series(voice_rows).groupby(voices.loc[voice_rows, "pid"].to_numpy()).apply(np.asarray).to_dict()
    face_video, voice_video = faces["video"].to_numpy(), voices["video"].to_numpy()
    names, PF, PV = [], [], []
    for person in sorted(f_by.keys() & v_by.keys()):
        fi, vi = f_by[person], v_by[person]
        allowed = face_video[fi][:, None] != voice_video[vi][None, :]
        if not allowed.any():
            if not person.startswith("v4|"):
                continue
            allowed = np.ones_like(allowed)
        a, b = np.nonzero(allowed)
        pick = rng.integers(0, len(a), PAIRS_PER_PERSON)
        names.append(person)
        PF.append(fi[a[pick]])
        PV.append(vi[b[pick]])
    return np.array(names), np.array(PF), np.array(PV)


class Projector(nn.Module):
    def __init__(self, d_face, d_voice):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d_face), nn.Dropout(DROPOUT_FACE), nn.Linear(d_face, DIM))
        self.v = nn.Sequential(nn.LayerNorm(d_voice), nn.Dropout(DROPOUT_VOICE), nn.Linear(d_voice, DIM))


def symmetric_infonce(f, v):
    logits = F.normalize(f, dim=-1) @ F.normalize(v, dim=-1).T / TAU
    target = torch.arange(len(f), device=f.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def project(model, face_rows, voice_rows):
    f = model.f(FACE_GPU[torch.from_numpy(face_rows).to(DEVICE)].float())
    v = model.v(VOICE_GPU[torch.from_numpy(voice_rows).to(DEVICE)].float())
    return f, v


def train_projector(names, PF, PV, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Projector(X_face.shape[1], X_voice.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / WARMUP))
    v4_by_gender = {g: np.flatnonzero([n.startswith("v4|") and gender_of.get(n) == g for n in names]) for g in ("F", "M")}
    batch = min(PERSONS_PER_STEP, len(names))
    model.train()
    for step in range(STEPS):
        people = rng.choice(len(names), batch, replace=False)
        k = rng.integers(0, PAIRS_PER_PERSON, batch)
        loss = symmetric_infonce(*project(model, PF[people, k], PV[people, k]))
        group = v4_by_gender["F" if rng.random() < 0.5 else "M"]
        if len(group) >= 2:
            sub = rng.choice(group, min(V4_SAME_GENDER_PERSONS, len(group)), replace=False)
            ks = rng.integers(0, PAIRS_PER_PERSON, len(sub))
            loss = loss + V4_SAME_GENDER_WEIGHT * symmetric_infonce(*project(model, PF[sub, ks], PV[sub, ks]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == STEPS - 1:
            print(f"    seed {seed} bước {step}/{STEPS}: loss {loss.item():.4f}", flush=True)
    return model.eval()

# %% [markdown]
# ## Cell 4. Luồng điểm và hằng số học từ người bản 4
#
# Với mỗi cặp thử (một ảnh mặt, một file giọng), ba lớp chiếu cho ba luồng `lpca`, `nf`, `nv` (trung bình trên ba seed, chế độ đánh giá, không dropout). Các luồng còn lại cần vài hằng số, tất cả học từ người bản 4 thuộc phần train của fold, như hệ đã nộp:
#
# - Bộ đoán giới mặt: chuẩn hoá VGG-Face, PCA 256 chiều, hồi quy logistic. Bộ đoán giới giọng: chuẩn hoá ECAPA, hồi quy logistic. `gender_agree` là xác suất hai bên cùng giới; `protocol_gender` bằng 1 ở file "g".
# - Luồng tuổi = −|tuổi mặt − f(tuổi giọng)|, với f là đường thẳng khớp tuổi mặt trung bình theo tuổi giọng trung bình của từng người.

# %%
print("[cell] 4. luồng điểm, hằng số từ người bản 4", flush=True)


def fit_constants(train_persons):
    v4 = [p for p in train_persons if p.startswith("v4|")]
    fm = (faces["pid"].isin(v4) & (faces["split"] == "train")).to_numpy()
    vm = (voices["pid"].isin(v4) & (voices["split"] == "train")).to_numpy()
    c = {}
    c["fill_vgg"] = np.nanmean(face_raw["vggface"][fm], axis=0)
    c["fill_ecapa"] = np.nanmean(voice_raw["ecapa_btc"][vm], axis=0)
    xf = np.where(np.isfinite(face_raw["vggface"][fm]), face_raw["vggface"][fm], c["fill_vgg"])
    yf = (faces.loc[fm, "pid"].map(gender_of) == "M").astype(int).to_numpy()
    c["mf"], c["sf"] = xf.mean(0), np.where(xf.std(0) == 0, 1, xf.std(0))
    zf = (xf - c["mf"]) / c["sf"]
    c["pca"] = PCA(n_components=min(256, len(zf) - 1), svd_solver="randomized", random_state=0).fit(zf)
    c["face_lr"] = LogisticRegression(max_iter=2000).fit(c["pca"].transform(zf), yf)
    xv = np.where(np.isfinite(voice_raw["ecapa_btc"][vm]), voice_raw["ecapa_btc"][vm], c["fill_ecapa"])
    yv = (voices.loc[vm, "pid"].map(gender_of) == "M").astype(int).to_numpy()
    c["mv"], c["sv"] = xv.mean(0), np.where(xv.std(0) == 0, 1, xv.std(0))
    c["voice_lr"] = LogisticRegression(max_iter=2000).fit((xv - c["mv"]) / c["sv"], yv)
    face_age = pd.Series(face_raw["age"][fm, 0]).groupby(faces.loc[fm, "pid"].to_numpy()).mean()
    voice_age = pd.Series(voice_raw["age_gender"][vm, 0]).groupby(voices.loc[vm, "pid"].to_numpy()).mean()
    both = pd.concat([face_age, voice_age], axis=1).dropna()
    c["age_line"] = np.polyfit(both[1], both[0], 1)
    c["age_fill"] = float(-np.abs(both[0] - np.polyval(c["age_line"], both[1])).mean())
    return c


def fill(raw, value):
    return np.where(np.isfinite(raw), raw, value)


@torch.no_grad()
def trial_streams(models, trials, c):
    fi = trials["face"].map(face_row).to_numpy()
    vi = trials["voice"].map(voice_row).to_numpy()
    f_in = FACE_GPU[torch.tensor(fi, device=DEVICE)].float()
    v_in = VOICE_GPU[torch.tensor(vi, device=DEVICE)].float()
    cos, nf, nv = [], [], []
    for m in models:
        fz, vz = m.f(f_in), m.v(v_in)
        cos.append((F.normalize(fz, dim=-1) * F.normalize(vz, dim=-1)).sum(1).cpu().numpy())
        nf.append(fz.norm(dim=1).clamp(min=1e-12).log().cpu().numpy())
        nv.append(vz.norm(dim=1).clamp(min=1e-12).log().cpu().numpy())
    s = pd.DataFrame({"key": trials["key"].to_numpy()})
    s["lpca"], s["nf"], s["nv"] = np.mean(cos, 0), np.mean(nf, 0), np.mean(nv, 0)
    for i, seed_cos in enumerate(cos):   # điểm từng seed, để đo độ dao động
        s[f"lpca_s{i}"] = seed_cos
    vgg = fill(face_raw["vggface"][fi], c["fill_vgg"])
    s["p_face_male"] = c["face_lr"].predict_proba(c["pca"].transform((vgg - c["mf"]) / c["sf"]))[:, 1]
    ecapa = fill(voice_raw["ecapa_btc"][vi], c["fill_ecapa"])
    s["p_voice_male"] = c["voice_lr"].predict_proba((ecapa - c["mv"]) / c["sv"])[:, 1]
    s["gender_agree"] = s["p_face_male"] * s["p_voice_male"] + (1 - s["p_face_male"]) * (1 - s["p_voice_male"])
    s["protocol_gender"] = (trials["protocol"].to_numpy() == "g").astype(float)
    age = -np.abs(face_raw["age"][fi, 0] - np.polyval(c["age_line"], voice_raw["age_gender"][vi, 0]))
    s["age"] = np.where(np.isfinite(age), age, c["age_fill"])
    return s


all_train_persons = sorted(set(manifest.loc[manifest["split"] == "train", "pid"]))
print("người trong kho train:", len(all_train_persons))

# %% [markdown]
# ## Cell 5. Điểm OOF theo fold
#
# Ở fold k, lớp chiếu học trên mọi người train trừ người có nhãn của fold k (người phụ luôn có mặt), các hằng số học trên người bản 4 của bốn fold còn lại, rồi chấm cặp thử OOF của fold k. Sau năm fold, mỗi cặp thử OOF có điểm từ một mô hình chưa từng thấy người trong cặp.

# %%
print("[cell] 5. điểm OOF theo fold", flush=True)
oof_parts = []
for fold in sorted(oof_trials["fold"].unique()):
    t0 = time.time()
    held = {p for p, k in fold_of.items() if k == fold}
    train_persons = [p for p in all_train_persons if p not in held]
    names, PF, PV = pair_table(train_persons, PAIR_SEED)
    models = [train_projector(names, PF, PV, s) for s in SEEDS]
    constants = fit_constants(train_persons)
    trials = oof_trials[oof_trials["fold"] == fold]
    oof_parts.append(trial_streams(models, trials, constants))
    print(f"  fold {fold}: {len(names)} người học, {len(trials)} cặp thử [{time.time() - t0:.0f} s]", flush=True)
oof_streams = pd.concat(oof_parts).merge(oof_trials[["key", "fold", "cell", "protocol", "label"]], on="key")

# %% [markdown]
# ## Cell 6. Mô hình cuối, điểm dev và trọng số
#
# Lớp chiếu và hằng số được học lại trên toàn bộ người train, rồi chấm cặp thử dev. `rfx_final.pt` giữ mọi thứ mà `trial_streams` cần để chấm một cặp mới: trọng số ba lớp chiếu và các hằng số của Cell 4 (gồm PCA và hai mô hình đoán giới của scikit-learn).
#
# Bảng in EER của riêng luồng `lpca`; điểm của cả hệ do `h7s.py` tính. Điểm lớn = cùng người.

# %%
print("[cell] 6. mô hình cuối, điểm dev, trọng số", flush=True)


def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


names, PF, PV = pair_table(all_train_persons, PAIR_SEED)
final_models = [train_projector(names, PF, PV, s) for s in SEEDS]
final_constants = fit_constants(all_train_persons)
dev_streams = trial_streams(final_models, dev_trials, final_constants)
dev_streams = dev_streams.merge(dev_trials[["key", "cell", "protocol", "label", "face_person"]], on="key")

COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}


def eer_table(table, score_column):
    row = {}
    for name, (protocol, cells) in COLUMNS.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    row["VAL4"] = np.mean([row[c] for c in COLUMNS])
    return row


for p in ("g", "ng"):
    d = oof_streams[(oof_streams["protocol"] == p) & oof_streams["cell"].isin(["v4_en", "en_ext"])]
    print(f"  OOF {p}: EER luồng lpca {compute_eer(d['lpca'], d['label']):.2f}")
table = pd.DataFrame({"luồng lpca": eer_table(dev_streams, "lpca")}).T
print(table.round(2).to_string())

oof_streams.to_csv(OUT / "streams_rfx_oof.csv", index=False)
dev_streams.to_csv(OUT / "streams_rfx_dev.csv", index=False)
config = {"dim": DIM, "dropout": [DROPOUT_FACE, DROPOUT_VOICE], "steps": STEPS, "persons_per_step": PERSONS_PER_STEP, "tau": TAU,
          "seeds": SEEDS, "face_blocks": FACE_BLOCKS, "voice_blocks": VOICE_BLOCKS, "persons_final": int(len(names))}
torch.save({"projectors": [{k: v.cpu() for k, v in m.state_dict().items()} for m in final_models],
            "constants": final_constants, "config": config}, OUT / "rfx_final.pt")
json.dump({"table": table.round(4).to_dict(orient="index"), "config": config},
          open(OUT / "results_rfx.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / "streams_rfx_dev.csv", flush=True)
