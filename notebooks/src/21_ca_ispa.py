# %% [markdown]
# # 21. Đầu CA: căn chỉnh nguyên mẫu có giám sát danh tính (ISPA)
#
# Đầu này (tên cũ trong code và tên file: CA) là nửa "giám sát danh tính" của hệ (Identity-Supervised Prototype Alignment, ISPA). Hai lớp chiếu tuyến tính đưa mặt và giọng vào cùng một không gian 512 chiều, nhưng khác LPCA (notebook 20) ở cách học: mỗi danh tính có một vector nguyên mẫu (prototype) dùng chung cho cả hai phía. Mặt và giọng của một người cùng bị kéo về nguyên mẫu của người đó bằng biên góc cộng (AAM), cộng thêm một số hạng tương phản có giám sát giữa hai phía và một số hạng kéo trung bình mặt về trung bình giọng của từng người. LPCA chỉ biết "cặp này khớp, các cặp khác trong lô không khớp"; ISPA biết thêm "mọi hàng của người này thuộc một lớp".
#
# Danh tính chính là người train có nhãn (bản 4 và MAV-Celeb), lô luôn cân nam nữ, và có thêm số hạng tương phản bên trong từng giới. Người VoxCeleb2 và VoxBlink vào với vai trò phụ: mỗi nguồn có bộ nguyên mẫu riêng và cùng hàm mất mát. Điểm của một cặp thử là cos trong không gian chung, chuẩn hoá bằng hằng số đo trên người bản 4, rồi lấy trung bình trên 5 seed.
#
# Cần gắn bộ dữ liệu r01 (README mục 3) và output của notebook 01, 03, 04, 09. Chạy trên GPU khoảng 3,5 giờ (30 lần học: 5 seed × 5 fold + 5 seed cho mô hình cuối). Kết quả: `streams_ca_oof.csv`, `streams_ca_dev.csv` cho `h7s.py`, trọng số mô hình cuối `ca_final.pt`, và `results_ca.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình ghi toàn bộ công thức. Nhiệt độ của số hạng tương phản giữ 0,2 tới 40 % quãng học rồi giảm dần về 0,1. Mỗi bước có 128 danh tính phụ từ mỗi nguồn. H7s dùng 5 seed (hệ đã nộp dùng 10). Ở chế độ SMOKE mọi vòng học chỉ chạy vài bước để kiểm đường đi của dữ liệu.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng dữ liệu", flush=True)
print("[boot] 21: đầu CA (ISPA)", flush=True)

import os, glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_curve

# ---------------- Cấu hình ----------------
DIM = 512
FACE_DROPOUT, VOICE_DROPOUT = 0.55, 0.45
MARGIN, SCALE = 0.1, 30.0               # biên góc và hệ số của AAM
W_CON, W_PROTO, W_SAME_GENDER = 0.5, 0.6, 0.5
TEMP_START, TEMP_END, TEMP_FROM = 0.2, 0.1, 0.4
EPOCHS = 80                             # số bước = 80 × (số hàng chính // 128)
IDS_PER_BATCH = 64                      # 32 nam + 32 nữ, mỗi người 2 hàng khác nhau
AUX_IDS = 128                           # danh tính phụ mỗi bước, cho mỗi nguồn phụ
AUX_WEIGHT = 1.0
LEARNING_RATE, WEIGHT_DECAY, CLIP = 3e-4, 1e-4, 5.0
AUX_SOURCES = ["voxceleb2", "voxblink"]
N_SEEDS = 5                             # H7s: 5 seed
MAV_CAP, CAP_SEED = 150, 4000           # tối đa 150 hàng mỗi người MAV-Celeb
N_REFERENCE = 20000                     # số cặp bản 4 ngẫu nhiên để chuẩn hoá cos
FACE_BLOCKS = ["farl16", "clipc5s"]
VOICE_BLOCKS = ["sam100p", "sam100f", "rn293", "ecapa1024"]
SMOKE = os.environ.get("SMOKE", "0") == "1"
MAX_STEPS = 5 if SMOKE else None
if SMOKE:
    N_SEEDS = 2

OUT = Path("/kaggle/working") if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else Path("out_21")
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


manifest = pd.read_csv(find_file("MANIFEST.csv"))
for extra in find_all("MANIFEST_hi.csv"):       # tuỳ chọn (tools/make_hindi.py): giọng Hindi, split "hindi", chỉ để chấm
    manifest = pd.concat([manifest, pd.read_csv(extra)], ignore_index=True)
manifest = manifest[manifest["kind"].isin(["face", "voice"])].reset_index(drop=True)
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
rows_labelled = pd.read_csv(find_file("rows_labelled.csv"))
rows_aux = pd.read_csv(find_file("rows_aux.csv"))
print("thiết bị:", DEVICE, "| hàng có nhãn", len(rows_labelled), "| hàng phụ", len(rows_aux))

# %% [markdown]
# ## Cell 2. Khối đầu vào và hàng học
#
# Phía mặt là `[FaRL | CLIP-L có adapter C5s]` (1 280 chiều), phía giọng là `[SimAM-ResNet100 hai bản | ResNet293 | ECAPA1024]` (960 chiều). Mỗi đặc trưng được chuẩn hoá độ dài riêng rồi ghép; khối của file hỏng đặt bằng 0, và hàng có file hỏng bị loại khỏi tập học.
#
# Người MAV-Celeb có nhiều đoạn hơn hẳn người bản 4, nên mỗi người MAV-Celeb giữ tối đa 150 hàng (chọn ngẫu nhiên, seed 4000) như hệ đã nộp. Người bản 4 giữ mọi hàng.

# %%
print("[cell] 2. khối đầu vào, hàng học", flush=True)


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


def unit_block(x):
    u = np.nan_to_num(x) / (np.linalg.norm(np.nan_to_num(x), axis=1, keepdims=True) + 1e-8)
    u[~np.isfinite(x).all(1)] = 0.0
    return u


face_parts = [load_aligned("face", n, faces, face_row) for n in FACE_BLOCKS]
voice_parts = [load_aligned("voice", n, voices, voice_row) for n in VOICE_BLOCKS]
face_ok = np.all([np.isfinite(x).all(1) for x in face_parts], axis=0)
voice_ok = np.all([np.isfinite(x).all(1) for x in voice_parts], axis=0)
FACE_GPU = torch.from_numpy(np.hstack([unit_block(x) for x in face_parts]).astype(np.float16)).to(DEVICE)
VOICE_GPU = torch.from_numpy(np.hstack([unit_block(x) for x in voice_parts]).astype(np.float16)).to(DEVICE)
del face_parts, voice_parts
print(f"khối mặt {tuple(FACE_GPU.shape)}, khối giọng {tuple(VOICE_GPU.shape)}")


def usable(rows):
    fi, vi = rows["face"].map(face_row), rows["voice"].map(voice_row)
    ok = fi.notna() & vi.notna()
    ok[ok] = face_ok[fi[ok].astype(int)] & voice_ok[vi[ok].astype(int)]
    out = rows[ok.to_numpy()].copy()
    out["fi"], out["vi"] = out["face"].map(face_row).astype(int), out["voice"].map(voice_row).astype(int)
    return out


cap_rng = np.random.RandomState(CAP_SEED)
kept = []
for person, d in usable(rows_labelled).groupby("person", sort=True):
    if d["source"].iloc[0] != "btc_v4" and len(d) > MAV_CAP:
        d = d.iloc[np.sort(cap_rng.choice(len(d), MAV_CAP, replace=False))]
    kept.append(d)
main_rows = pd.concat(kept, ignore_index=True)
aux_rows = usable(rows_aux)
print("hàng chính:", len(main_rows), main_rows.groupby("source").size().to_dict())
print("hàng phụ:", len(aux_rows), aux_rows.groupby("source")["id"].nunique().to_dict(), "người")

# %% [markdown]
# ## Cell 3. Hàm mất mát
#
# Ba số hạng, dùng chung cho danh tính chính và danh tính phụ:
#
# - `aam_logits`: cos giữa vector của một hàng và mọi nguyên mẫu, cộng biên góc 0,1 vào góc với nguyên mẫu đúng, nhân 30. Mặt và giọng dùng cùng bộ nguyên mẫu, nên hai phía bị kéo về cùng một điểm.
# - `supcon`: tương phản có giám sát giữa hai phía. Với mỗi mặt, mọi giọng cùng danh tính trong lô là dương; tính theo cả hai chiều mặt → giọng và giọng → mặt.
# - `proto_align`: với mỗi danh tính trong lô, 1 − cos giữa trung bình các vector mặt và trung bình các vector giọng.

# %%
print("[cell] 3. hàm mất mát", flush=True)


def aam_logits(emb, prototypes, labels):
    cos = F.normalize(emb, dim=1) @ F.normalize(prototypes, dim=1).T
    theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
    target = F.one_hot(labels, cos.shape[1]).bool()
    return SCALE * torch.where(target, torch.cos(theta + MARGIN), cos)


def supcon(fe, ve, labels, tau):
    similarity = fe @ ve.T
    positive = (labels[:, None] == labels[None, :]).float()

    def one_direction(logits):
        logits = logits / tau
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        return (-(positive * log_prob).sum(1) / positive.sum(1)).mean()

    return 0.5 * (one_direction(similarity) + one_direction(similarity.T))


def proto_align(fe, ve, labels):
    ids, inverse = torch.unique(labels, return_inverse=True)
    member = torch.zeros(len(ids), len(labels), device=fe.device)
    member[inverse, torch.arange(len(labels), device=fe.device)] = 1.0
    face_mean, voice_mean = F.normalize(member @ fe, dim=1), F.normalize(member @ ve, dim=1)
    return (1 - (face_mean * voice_mean).sum(1)).mean()


def ispa_loss(fe, ve, labels, prototypes, tau):
    aam = 0.5 * (F.cross_entropy(aam_logits(fe, prototypes, labels), labels)
                 + F.cross_entropy(aam_logits(ve, prototypes, labels), labels))
    return aam + W_CON * supcon(fe, ve, labels, tau) + W_PROTO * proto_align(fe, ve, labels)


def temperature(progress):
    # 0,2 tới 40 % quãng học, rồi giảm tuyến tính về 0,1 ở cuối.
    ramp = min(1.0, max(0.0, (progress - TEMP_FROM) / (1 - TEMP_FROM)))
    return TEMP_START + (TEMP_END - TEMP_START) * ramp

# %% [markdown]
# ## Cell 4. Nguồn hàng, lớp chiếu và vòng học
#
# `Source` gom hàng của một nguồn theo danh tính; `batch` lấy hai hàng khác nhau của mỗi danh tính được chọn (trùng nếu người đó chỉ có một hàng). Lớp chiếu mỗi phía là LayerNorm → Dropout → Linear → chuẩn hoá độ dài.
#
# Mỗi bước: chọn 32 người nam và 32 người nữ trong danh tính chính, tính `ispa_loss` trên 128 hàng, cộng 0,5 × `supcon` bên trong từng giới (để không gian chung không chỉ tách nam với nữ), rồi với mỗi nguồn phụ chọn 128 danh tính và cộng `ispa_loss` với bộ nguyên mẫu riêng của nguồn đó. AdamW với tốc độ học cố định, cắt chuẩn gradient ở 5.

# %%
print("[cell] 4. nguồn hàng, lớp chiếu, vòng học", flush=True)


class Source:
    def __init__(self, rows, label_column):
        labels = rows[label_column].astype(str).to_numpy()
        order = np.argsort(labels, kind="mergesort")
        self.ids, self.start, self.count = np.unique(labels[order], return_index=True, return_counts=True)
        self.face_index = torch.tensor(rows["fi"].to_numpy()[order], device=DEVICE)
        self.voice_index = torch.tensor(rows["vi"].to_numpy()[order], device=DEVICE)
        self.n_rows = len(rows)

    def batch(self, ids, rng):
        count, start = self.count[ids], self.start[ids]
        first = np.floor(rng.random(len(ids)) * count).astype(np.int64)
        second = np.floor(rng.random(len(ids)) * np.maximum(count - 1, 1)).astype(np.int64)
        second = np.where(count > 1, second + (second >= first), first)
        rows = torch.tensor(np.stack([start + first, start + second], 1).reshape(-1), device=DEVICE)
        labels = torch.tensor(np.repeat(ids, 2), device=DEVICE)
        return FACE_GPU[self.face_index[rows]].float(), VOICE_GPU[self.voice_index[rows]].float(), labels


class Stem(nn.Module):
    def __init__(self, d_in, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout), nn.Linear(d_in, DIM))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class CAHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.face = Stem(FACE_GPU.shape[1], FACE_DROPOUT)
        self.voice = Stem(VOICE_GPU.shape[1], VOICE_DROPOUT)


def train_ca(main, aux_sources, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = CAHead().to(DEVICE)
    prototypes = nn.Parameter(torch.randn(len(main.ids), DIM, device=DEVICE) * 0.01)
    aux_prototypes = [nn.Parameter(torch.randn(len(a.ids), DIM, device=DEVICE) * 0.01) for a in aux_sources]
    params = list(model.parameters()) + [prototypes] + aux_prototypes
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    male_ids, female_ids = np.flatnonzero(main.male), np.flatnonzero(~main.male)
    half = IDS_PER_BATCH // 2
    steps = EPOCHS * max(1, main.n_rows // (IDS_PER_BATCH * 2))
    if MAX_STEPS:
        steps = min(steps, MAX_STEPS)
    model.train()
    for step in range(steps):
        tau = temperature(step / steps)
        pick = np.concatenate([rng.choice(male_ids, min(half, len(male_ids)), replace=False),
                               rng.choice(female_ids, min(half, len(female_ids)), replace=False)])
        f_in, v_in, labels = main.batch(pick, rng)
        fe, ve = model.face(f_in), model.voice(v_in)
        loss = ispa_loss(fe, ve, labels, prototypes, tau)
        is_male = torch.tensor(np.repeat(main.male[pick], 2), device=DEVICE)
        for same_gender in (is_male, ~is_male):
            if same_gender.sum() > 2:
                loss = loss + W_SAME_GENDER * supcon(fe[same_gender], ve[same_gender], labels[same_gender], tau)
        for source, source_prototypes in zip(aux_sources, aux_prototypes):
            ids = rng.choice(len(source.ids), min(AUX_IDS, len(source.ids)), replace=False)
            fa, va, la = source.batch(ids, rng)
            loss = loss + AUX_WEIGHT * ispa_loss(model.face(fa), model.voice(va), la, source_prototypes, tau)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        optimizer.step()
        if (step + 1) % max(1, steps // 4) == 0:
            print(f"    seed {seed} bước {step + 1}/{steps}: loss {loss.item():.3f} (tau {tau:.3f})", flush=True)
    return model.eval()


def main_source(rows):
    source = Source(rows, "person")
    source.male = np.array([gender_of[p] == "M" for p in source.ids])
    return source


aux_sources = [Source(aux_rows[aux_rows["source"] == s], "id") for s in AUX_SOURCES]
aux_sources = [a for a in aux_sources if a.n_rows > 0]
print("nguồn phụ:", [(len(a.ids), a.n_rows) for a in aux_sources])

# %% [markdown]
# ## Cell 5. Điểm z-score và điểm OOF theo fold
#
# Cos của mỗi mô hình có thang riêng, nên trước khi lấy trung bình các seed ta chuẩn hoá từng mô hình: lấy 20 000 cặp (mặt, giọng) ngẫu nhiên trong các hàng bản 4 của phần train (bộ sinh số RandomState(0), rút hàng mặt trước rồi hàng giọng), tính trung bình và độ lệch chuẩn của cos trên các cặp đó. Hằng số này chỉ dùng người train, nên điểm của một cặp thử chỉ phụ thuộc chính cặp đó.
#
# Ở fold k, danh tính chính là người có nhãn của bốn fold còn lại; người phụ luôn có mặt. Sau năm fold, mỗi cặp thử OOF có điểm từ mô hình chưa thấy người trong cặp.

# %%
print("[cell] 5. điểm z-score, điểm OOF theo fold", flush=True)


@torch.no_grad()
def pair_cos(model, fi, vi, chunk=8192):
    out = []
    for i in range(0, len(fi), chunk):
        f = model.face(FACE_GPU[torch.tensor(fi[i:i + chunk], device=DEVICE)].float())
        v = model.voice(VOICE_GPU[torch.tensor(vi[i:i + chunk], device=DEVICE)].float())
        out.append((f * v).sum(1).double().cpu().numpy())
    return np.concatenate(out)


def reference_pairs(rows):
    v4 = rows[rows["source"] == "btc_v4"]
    rr = np.random.RandomState(0)
    rf = rr.randint(len(v4), size=N_REFERENCE)
    rv = rr.randint(len(v4), size=N_REFERENCE)
    return v4["fi"].to_numpy()[rf], v4["vi"].to_numpy()[rv]


def ca_scores(models, ref, trials):
    fi = trials["face"].map(face_row).to_numpy().astype(int)
    vi = trials["voice"].map(voice_row).to_numpy().astype(int)
    per_model, zscore = [], []
    for model in models:
        r = pair_cos(model, *ref)
        zscore.append((float(r.mean()), float(r.std() + 1e-9)))
        per_model.append((pair_cos(model, fi, vi) - zscore[-1][0]) / zscore[-1][1])
    return np.mean(per_model, axis=0), per_model, zscore


def train_seeds(rows, base_seed):
    main = main_source(rows)
    models = []
    for i in range(N_SEEDS):
        t0 = time.time()
        models.append(train_ca(main, aux_sources, base_seed + i))
        print(f"  mô hình {i + 1}/{N_SEEDS}: {len(main.ids)} danh tính chính, {main.n_rows} hàng [{time.time() - t0:.0f} s]", flush=True)
    return models


oof_parts = []
for fold in sorted(oof_trials["fold"].unique()):
    train_rows = main_rows[main_rows["fold"] != fold]
    models = train_seeds(train_rows, 1000 * fold)
    trials = oof_trials[oof_trials["fold"] == fold]
    score, per_seed, _ = ca_scores(models, reference_pairs(train_rows), trials)
    part = trials[["key", "fold", "cell", "protocol", "label"]].assign(ca=score)
    for i, s in enumerate(per_seed):     # điểm từng seed, để đo độ dao động
        part[f"ca_s{i}"] = s
    oof_parts.append(part)
    del models
    torch.cuda.empty_cache()
    print(f"fold {fold}: xong {len(trials)} cặp thử", flush=True)
oof_streams = pd.concat(oof_parts, ignore_index=True)

# %% [markdown]
# ## Cell 6. Mô hình cuối, điểm dev và trọng số
#
# Mô hình cuối học trên mọi người train có nhãn (5 seed), chấm các cặp thử dev. Bảng EER cho thấy ISPA đứng riêng làm được đến đâu; trong H7s, luồng này là một cột của bộ trộn ở `h7s.py`. `ca_final.pt` giữ trọng số từng mô hình và hằng số chuẩn hoá cos của nó, đủ để chấm một cặp mới.

# %%
print("[cell] 6. mô hình cuối, điểm dev, trọng số", flush=True)
final_models = train_seeds(main_rows, 0)
dev_score, dev_per_seed, final_zscore = ca_scores(final_models, reference_pairs(main_rows), dev_trials)
dev_streams = dev_trials[["key", "cell", "protocol", "label", "face_person"]].assign(ca=dev_score)
for i, s in enumerate(dev_per_seed):
    dev_streams[f"ca_s{i}"] = s


def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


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
    print(f"  OOF {p}: EER ISPA {compute_eer(d['ca'], d['label']):.2f}")
table = pd.DataFrame({"ISPA (trung bình các seed)": eer_table(dev_streams, "ca"),
                      "ISPA seed 0": eer_table(dev_streams, "ca_s0")}).T
print(table.round(2).to_string())

oof_streams.to_csv(OUT / "streams_ca_oof.csv", index=False)
dev_streams.to_csv(OUT / "streams_ca_dev.csv", index=False)
config = {"dim": DIM, "dropout": [FACE_DROPOUT, VOICE_DROPOUT], "margin": MARGIN, "scale": SCALE, "w_con": W_CON,
          "w_proto": W_PROTO, "w_same_gender": W_SAME_GENDER, "temperature": [TEMP_START, TEMP_END, TEMP_FROM], "epochs": EPOCHS,
          "ids_per_batch": IDS_PER_BATCH, "aux_ids": AUX_IDS, "seeds": N_SEEDS, "face_blocks": FACE_BLOCKS,
          "voice_blocks": VOICE_BLOCKS, "main_rows": int(len(main_rows)), "aux_rows": int(len(aux_rows))}
torch.save({"heads": [{k: v.cpu() for k, v in m.state_dict().items()} for m in final_models], "zscore": final_zscore,
            "config": config}, OUT / "ca_final.pt")
json.dump({"table": table.round(4).to_dict(orient="index"), "config": config},
          open(OUT / "results_ca.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / "streams_ca_dev.csv", flush=True)
