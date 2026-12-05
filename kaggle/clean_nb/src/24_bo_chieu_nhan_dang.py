# %% [markdown]
# # 24. Bộ chiếu nhận dạng cho tiếng Anh (dòng 9, phần 1)
#
# Dòng 9 là hệ đã nộp Evaluation 13.54: dòng 7 cộng một bộ chiếu nhỏ học trên đặc trưng của các encoder nhận dạng người (c_rec; thư mục gốc `Experiment/XJF-01`, công thức `xjf.py`). Notebook này dựng lại bộ chiếu đó trên dữ liệu của REPRO-01 và ra điểm z của nó cho cặp thử OOF và cặp thử dev; notebook 25 ghép điểm này với dòng 7.
#
# Đầu vào phía mặt là ba khối: VGG-Face fc7 (lấy căn bậc hai rồi chuẩn hoá độ dài), AdaFace IR-101 và ArcFace R100. Phía giọng là ECAPA của Ban tổ chức, ECAPA của SpeechBrain và đầu ra 6 144 chiều của tầng gộp thống kê trong ECAPA SpeechBrain. Mỗi khối chuẩn hoá độ dài riêng, ghép lại rồi chia √3, để ba khối nặng như nhau. Mỗi phía có một tháp hai lớp (Linear → 256, BatchNorm, ReLU, Dropout 0.7, Linear → 128, chuẩn hoá độ dài), học bằng InfoNCE đối xứng với nhiệt độ học được.
#
# Cần gắn ba dataset: `ngnnguynchn/flag2027-1354-traindev-p` (bảng `MANIFEST.csv`), relay `flag2027-r01-feats-p` (VGG-Face, ECAPA của Ban tổ chức, fold và cặp thử của notebook 09) và relay `flag2027-r01-recog-p` (ArcFace, AdaFace, ECAPA SpeechBrain của notebook 06). Chỉ CPU, khoảng 15–30 phút. Kết quả: `streams_rec_oof.csv`, `streams_rec_dev.csv`, `results_rec.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị và nạp đặc trưng
#
# Bảng mặt và bảng giọng gồm mọi file của người có nhãn (train) và mọi file dev. `load_aligned` đưa từng file đặc trưng về thứ tự dòng của hai bảng này theo `relpath`; file thiếu đặc trưng thành NaN. Khi ghép khối, khối NaN được đặt bằng 0 (như `unit_block` của notebook 20), và hàng học nào có file thiếu đặc trưng bị bỏ.

# %%
print("[cell] 1. chuẩn bị, nạp đặc trưng", flush=True)
print("[boot] 24: bộ chiếu nhận dạng", flush=True)
import os, glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_curve

# ---------------- Cấu hình (xjf.py) ----------------
LABELLED = ["btc_v4", "mavceleb_v1", "mavceleb_v2"]
MAV_SOURCES = ["mavceleb_v1", "mavceleb_v2"]
FACE_BLOCKS = ["vggface", "adaface", "arcface"]
VOICE_BLOCKS = ["ecapa_btc", "ecapa_sb192", "ecapa_sb6144"]
SEEDS = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]
OOF_SEEDS = SEEDS[:3]
EPOCHS, BATCH, LR, WEIGHT_DECAY, DROPOUT = 3, 128, 1e-3, 1e-4, 0.7
EXT_RATIO = 4                  # số hàng ngoài mỗi epoch = min(4 × số hàng v4, cả kho)
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    SEEDS, OOF_SEEDS = SEEDS[:2], SEEDS[:1]
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_24")
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
T0 = time.time()


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]


def find_all(name):
    for depth in range(7):
        hits = sorted({os.path.realpath(h) for root in search_roots() for h in glob.glob(os.path.join(root, *["*"] * depth, name))})
        if hits:
            return [Path(h) for h in hits]
    return []


def find_file(name):
    hits = find_all(name)
    if not hits:
        raise FileNotFoundError(f"không thấy {name}: hãy gắn các dataset ghi ở đầu notebook")
    return hits[0]


manifest = pd.read_csv(find_file("MANIFEST.csv"), usecols=["split", "source", "kind", "relpath", "person"])
manifest = manifest[manifest["kind"].isin(["face", "voice"]) & manifest["source"].isin(LABELLED)].reset_index(drop=True)
faces = manifest[manifest["kind"] == "face"].reset_index(drop=True)
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
face_row = dict(zip(faces["relpath"], range(len(faces))))
voice_row = dict(zip(voices["relpath"], range(len(voices))))


def load_aligned(kind, name, table, lookup):
    path = find_file(f"{kind}_{name}.npy")
    index = pd.read_csv(path.parent / f"{kind}s_index.csv")
    matrix = np.load(path).astype(np.float32)
    out = np.full((len(table), matrix.shape[1]), np.nan, np.float32)
    rows = index["relpath"].map(lookup)
    keep = rows.notna().to_numpy()
    out[rows[keep].astype(int).to_numpy()] = matrix[keep]
    return out


def l2(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def unit_block(x):
    u = l2(np.nan_to_num(x))
    u[~np.isfinite(x).all(1)] = 0.0
    return u


face_raw = {n: load_aligned("face", n, faces, face_row) for n in FACE_BLOCKS}
voice_raw = {n: load_aligned("voice", n, voices, voice_row) for n in VOICE_BLOCKS}
face_raw["vggface"] = np.sqrt(np.maximum(face_raw["vggface"], 0))          # VGG-Face: căn bậc hai trước khi chuẩn hoá (face_cat của xjf.py)
XF = (np.hstack([unit_block(face_raw[n]) for n in FACE_BLOCKS]) / np.sqrt(3)).astype(np.float32)
XV = (np.hstack([unit_block(voice_raw[n]) for n in VOICE_BLOCKS]) / np.sqrt(3)).astype(np.float32)
face_ok = np.all([np.isfinite(face_raw[n]).all(1) for n in FACE_BLOCKS], axis=0)
voice_ok = np.all([np.isfinite(voice_raw[n]).all(1) for n in VOICE_BLOCKS], axis=0)
del face_raw, voice_raw
print(f"mặt {XF.shape} (đủ đặc trưng {face_ok.mean():.4f}), giọng {XV.shape} (đủ đặc trưng {voice_ok.mean():.4f})", flush=True)

folds = pd.read_csv(find_file("folds.csv"))
fold_of = dict(zip(folds["person"], folds["fold"]))
group_of = dict(zip(folds["person"], folds["group"]))
rows_labelled = pd.read_csv(find_file("rows_labelled.csv"))
oof_trials = pd.read_csv(find_file("oof_trials.csv"))
dev_trials = pd.read_csv(find_file("dev_trials.csv"))
if SMOKE:
    oof_trials = oof_trials.groupby(["fold", "cell", "protocol", "label"], group_keys=False).head(60)
print("cặp thử OOF:", len(oof_trials), "| cặp thử dev:", len(dev_trials), flush=True)

# %% [markdown]
# ## Cell 2. Hai phần dữ liệu học
#
# Thiết kế gốc học trên hai phần. Phần "FLAG" là các hàng mặt–giọng cùng đoạn của người bản 4 (`rows_labelled.csv`, mỗi đoạn một ảnh và một file giọng). Phần ngoài là mọi file giọng của người MAV-Celeb bản 1 và 2 trong train; mỗi epoch rút không lặp min(4 × số hàng FLAG, cả kho) file giọng, mỗi file ghép một ảnh mặt ngẫu nhiên của cùng người. Không dùng người phụ VoxCeleb2 / VoxBlink.
#
# Đầu vào được trừ trung bình của phần FLAG (tính một lần trên mọi hàng FLAG, như `xjf.py`). Khoá người dùng để loại cặp cùng người khỏi mẫu âm là nhóm danh tính của notebook 09, vì một người thật có thể có mã ở cả bản 4 lẫn MAV-Celeb.

# %%
print("[cell] 2. hai phần dữ liệu học", flush=True)
flag = rows_labelled[rows_labelled["source"] == "btc_v4"].copy()
flag["fi"], flag["vi"] = flag["face"].map(face_row), flag["voice"].map(voice_row)
flag = flag[flag["fi"].notna() & flag["vi"].notna()]
flag = flag[face_ok[flag["fi"].astype(int)] & voice_ok[flag["vi"].astype(int)]].reset_index(drop=True)
flag["fi"], flag["vi"] = flag["fi"].astype(int), flag["vi"].astype(int)

train_voices = voices[(voices["split"] == "train") & voices["source"].isin(MAV_SOURCES) & voice_ok].copy()
train_faces = faces[(faces["split"] == "train") & faces["source"].isin(MAV_SOURCES) & face_ok]
ext_faces_of = {p: d.index.to_numpy() for p, d in train_faces.groupby("person")}
ext = train_voices[train_voices["person"].isin(ext_faces_of) & train_voices["person"].isin(fold_of)].copy()
ext["vi"] = ext.index.to_numpy()
ext["fold"] = ext["person"].map(fold_of)
ext = ext.reset_index(drop=True)
assert flag["person"].isin(fold_of).all()

MU_F = XF[flag["fi"]].mean(0)
MU_V = XV[flag["vi"]].mean(0)
XF_T = torch.from_numpy(XF - MU_F)
XV_T = torch.from_numpy(XV - MU_V)
all_groups = sorted(set(group_of.values()))
group_index = {g: i for i, g in enumerate(all_groups)}
flag["gid"] = flag["person"].map(group_of).map(group_index)
ext["gid"] = ext["person"].map(group_of).map(group_index)
print(f"phần FLAG: {len(flag)} hàng, {flag['person'].nunique()} người | phần ngoài: {len(ext)} file giọng, "
      f"{ext['person'].nunique()} người MAV-Celeb", flush=True)

# %% [markdown]
# ## Cell 3. Tháp, mất mát và vòng học
#
# Mỗi phía một tháp; hai vectơ ra được chuẩn hoá độ dài nên tích vô hướng là cosine. Logit của lô là cosine nhân exp(s), với s học được, khởi đầu log(1/0.07) và exp(s) không vượt 100. Ô (i, j) của hai hàng cùng nhóm danh tính được đặt −∞ trước khi tính cross-entropy hai chiều (mặt → giọng và giọng → mặt). Adam lr 0.001, weight decay 1e-4, lô 128 (bỏ lô lẻ cuối), 3 epoch, như `xjf.py`.

# %%
print("[cell] 3. tháp, mất mát, vòng học", flush=True)


class Tower(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n = nn.Sequential(nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(256, 128))

    def forward(self, x):
        return F.normalize(self.n(x), dim=-1)


def train(seed, flag_rows, ext_rows):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f, v = Tower(XF.shape[1]), Tower(XV.shape[1])
    log_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
    opt = torch.optim.Adam(list(f.parameters()) + list(v.parameters()) + [log_scale], lr=LR, weight_decay=WEIGHT_DECAY)
    n_ext = min(EXT_RATIO * len(flag_rows), len(ext_rows))
    ext_people = ext_rows["person"].to_numpy()
    for epoch in range(EPOCHS):
        pick = rng.choice(len(ext_rows), n_ext, replace=False)
        ext_fi = np.array([rng.choice(ext_faces_of[p]) for p in ext_people[pick]])
        fi = np.concatenate([flag_rows["fi"].to_numpy(), ext_fi])
        vi = np.concatenate([flag_rows["vi"].to_numpy(), ext_rows["vi"].to_numpy()[pick]])
        gid = np.concatenate([flag_rows["gid"].to_numpy(), ext_rows["gid"].to_numpy()[pick]])
        order = rng.permutation(len(fi))
        f.train()
        v.train()
        for lo in range(0, len(order) - BATCH + 1, BATCH):
            b = order[lo:lo + BATCH]
            logits = log_scale.exp().clamp(max=100) * f(XF_T[fi[b]]) @ v(XV_T[vi[b]]).T
            g = torch.from_numpy(gid[b])
            same = (g[:, None] == g[None, :]) & ~torch.eye(len(b), dtype=torch.bool)
            logits = logits.masked_fill(same, float("-inf"))
            y = torch.arange(len(b))
            loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
    f.eval()
    v.eval()
    return f, v, float(loss)


@torch.no_grad()
def cosine(models, trials):
    fi = trials["face"].map(face_row).to_numpy()
    vi = trials["voice"].map(voice_row).to_numpy()
    assert not (pd.isna(fi).any() or pd.isna(vi).any()), "cặp thử có file không nằm trong bảng đặc trưng"
    xf, xv = XF_T[fi.astype(int)], XV_T[vi.astype(int)]
    return np.mean([(f(xf) * v(xv)).sum(1).numpy() for f, v, _ in models], axis=0)

# %% [markdown]
# ## Cell 4. Điểm OOF và hằng số z
#
# Fold của notebook 09 chia theo nhóm danh tính. Khi chấm fold k, bộ chiếu học trên mọi hàng của các fold còn lại ở cả hai phần (người fold k bị bỏ khỏi cả phần FLAG lẫn phần ngoài), với 3 seed (0, 1000, 2000), rồi chấm các cặp thử OOF của fold k bằng trung bình cosine của 3 mô hình.
#
# Hằng số z là trung bình và độ lệch chuẩn của cosine OOF trên ô `v4_en`, theo từng giao thức, như hệ gốc đo trên cặp thử của người bản 4 giữ ra. Đây là hằng số từ dữ liệu train, không từ cặp thử dev.

# %%
print("[cell] 4. điểm OOF, hằng số z", flush=True)


def compute_eer(scores, labels):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


oof = oof_trials[oof_trials["cell"].isin(["v4_en", "en_ext"])].copy()
oof["cos"] = np.nan
for k in sorted(oof["fold"].unique()):
    models = [train(s, flag[flag["fold"] != k], ext[ext["fold"] != k]) for s in OOF_SEEDS]
    held = (oof["fold"] == k).to_numpy()
    oof.loc[held, "cos"] = cosine(models, oof[held])
    print(f"  fold {k}: loss cuối {models[-1][2]:.3f}, {int(held.sum())} cặp thử [{time.time() - T0:.0f} s]", flush=True)
CONST = {}
for protocol in ("ng", "g"):
    d = oof[(oof["cell"] == "v4_en") & (oof["protocol"] == protocol)]
    CONST[protocol] = (float(d["cos"].mean()), float(d["cos"].std(ddof=0)))
oof["z"] = [(c - CONST[p][0]) / CONST[p][1] for c, p in zip(oof["cos"], oof["protocol"])]
oof_eer = {f"{cell} {p}": compute_eer(d["cos"], d["label"]) for (cell, p), d in oof.groupby(["cell", "protocol"])}
print("hằng số z (trung bình, độ lệch chuẩn):", {p: tuple(round(x, 4) for x in c) for p, c in CONST.items()})
print("EER OOF của bộ chiếu:", {k: round(v, 2) for k, v in oof_eer.items()}, flush=True)

# %% [markdown]
# ## Cell 5. Mô hình cuối, điểm dev và lưu kết quả
#
# Mô hình cuối là 10 seed (0 … 9 000) học trên mọi hàng của cả hai phần. Điểm z của một cặp dev là (cosine − trung bình) / độ lệch chuẩn với hằng số của giao thức tương ứng. Bảng EER của bộ chiếu đứng riêng trên dev chỉ để tham khảo; dòng 9 dùng z ở hai ô tiếng Anh (notebook 25).

# %%
print("[cell] 5. mô hình cuối, điểm dev, lưu", flush=True)
models = [train(s, flag, ext) for s in SEEDS]
print("mô hình cuối:", len(models), "seed; loss cuối", [round(m[2], 3) for m in models[:3]], f"[{time.time() - T0:.0f} s]", flush=True)
dev = dev_trials.copy()
dev["cos"] = cosine(models, dev)
dev["z"] = [(c - CONST[p][0]) / CONST[p][1] for c, p in zip(dev["cos"], dev["protocol"])]

COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}
dev_eer = {}
for name, (protocol, cells) in COLUMNS.items():
    d = dev[(dev["protocol"] == protocol) & dev["cell"].isin(cells)]
    dev_eer[name] = compute_eer(d["z"], d["label"])
dev_eer["VAL4"] = float(np.mean([dev_eer[c] for c in COLUMNS]))
print("EER dev của bộ chiếu đứng riêng:", {k: round(v, 2) for k, v in dev_eer.items()}, flush=True)

keep = ["key", "cell", "protocol", "label", "face_person", "voice_person"]
oof[keep + ["fold", "cos", "z"]].to_csv(OUT / "streams_rec_oof.csv", index=False)
dev[keep + ["cos", "z"]].to_csv(OUT / "streams_rec_dev.csv", index=False)
json.dump({"z_constants": {p: {"mean": m, "sd": s} for p, (m, s) in CONST.items()}, "oof_eer": oof_eer, "dev_eer_alone": dev_eer,
           "n_flag_rows": int(len(flag)), "n_ext_voices": int(len(ext)), "seeds": SEEDS, "oof_seeds": OOF_SEEDS,
           "face_blocks": FACE_BLOCKS, "voice_blocks": VOICE_BLOCKS, "smoke": SMOKE, "seconds": round(time.time() - T0)},
          open(OUT / "results_rec.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", sorted(p.name for p in OUT.iterdir()), flush=True)
