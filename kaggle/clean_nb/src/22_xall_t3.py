# %% [markdown]
# # 22. Hai đầu cổ điển XALL và T3, cùng các điều kiện nhân khẩu học
#
# Hệ gốc có ba đầu học trên người có nhãn: CA (notebook 21) và hai đầu cũ hơn ở notebook này. Cả hai dùng cùng một kiểu mạng: mỗi phía một MLP hai lớp (512 → 128 chiều), học bằng InfoNCE nhiều dương với lô P người × K hàng. Bên cạnh mạng sâu, mỗi đầu có một phép CCA tuyến tính 4 chiều trên cùng dữ liệu, cho một luồng điểm thứ hai khác hẳn về bản chất.
#
# - **XALL** học trên đặc trưng của Ban tổ chức: VGG-Face (4 096 chiều) và ECAPA (192 chiều), với người bản 4 và MAV-Celeb. Đầu này cho thêm hai luồng không cần học: `ib` (cos giữa mặt ImageBind và giọng ImageBind, mỗi bên trừ trung bình) và `age` (−|tuổi mặt − tuổi giọng|).
# - **T3** học trên `[FaRL | CLIP-L]` và `[SimAM-ResNet100 hai bản]`, lô 512 người × 2 hàng, có thêm người VoxCeleb2.
#
# Notebook cũng tính bốn biến điều kiện cho bộ trộn có tương tác (CAIF) ở notebook 23: xác suất mặt là nam, xác suất giọng là nam, tuổi mặt, tuổi giọng.
#
# Cần gắn dataset `<owner>/flag2027-1354-traindev-p` và output của notebook 01, 02, 03, 09. GPU khoảng 20 phút. Kết quả: `streams_f1_oof.csv`, `streams_f1_dev.csv`, `results_xall_t3.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Các con số chép từ hệ gốc. Số bước học nhắm khoảng 1 200: số epoch = làm tròn(1 200 / số lô mỗi epoch), nên số bước thật lệch ít so với 1 200 tuỳ cỡ dữ liệu.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng dữ liệu", flush=True)
print("[boot] 22: đầu XALL, đầu T3, điều kiện", flush=True)

import os, glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

# ---------------- Cấu hình ----------------
HIDDEN, EMB, DROPOUT = 512, 128, 0.3
LEARNING_RATE, WEIGHT_DECAY, TAU = 1e-3, 1e-2, 0.07
STEPS_TARGET = 1200
PCA_FACE = 256                                   # PCA mặt trước mạng; giọng chỉ chuẩn hoá
CCA_K, CCA_REG, CCA_PCA_FACE, CCA_PCA_VOICE = 4, 1.0, 128, 192
XALL = dict(P=32, K=8, seeds=[1, 101, 201, 301, 401])
T3 = dict(P=512, K=2, seeds=[0, 100, 200])
MAV_CAP, CAP_SEED = 150, 4000
N_REFERENCE = 20000
AGE_COLUMN = 0                                   # cột 0 của face_age là tuổi đoán từ mặt
T3_FACE_BLOCKS = ["farl16", "clip"]
T3_VOICE_BLOCKS = ["sam100p", "sam100f"]
T3_VOX = True                                    # T3 có học thêm trên người VoxCeleb2
NEST_OUTER = 0                                   # NESTSTACK-01: fold ngoài k (1–5) bị bỏ khỏi mọi phần học; chỉ chấm 4 fold trong. 0 = tắt
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    STEPS_TARGET = 4
    XALL["seeds"], T3["seeds"] = [1, 101], [0]

# Ablation (ABL-01). Biến môi trường ABL là một JSON đè lên các hằng số ở trên, ví dụ ABL='{"FACE_BLOCKS": ["clip"]}';
# ABL_TAG đặt tên thư mục ra (abl_<tag>). Không đặt hai biến này thì notebook chạy đúng công thức gốc.
ABL = json.loads(os.environ.get("ABL", "{}"))
ABL_TAG = os.environ.get("ABL_TAG", "")
for abl_key, abl_value in ABL.items():
    assert abl_key in globals(), f"ABL: không có hằng số {abl_key}"
    globals()[abl_key] = abl_value

LABELLED = ["btc_v4", "mavceleb_v1", "mavceleb_v2"]
TEST_ONLY = ["speakingfaces", "mavceleb_v3"]   # nguồn chỉ có trong manifest phụ để chấm (EXTSF-01, EXTV3-01); hàng nằm cuối bảng nên chỉ số hàng học không đổi
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_22")
OUT.mkdir(parents=True, exist_ok=True)

if ABL_TAG:
    OUT = OUT / f"abl_{ABL_TAG}"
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
    # Mọi file tên `name` ở độ sâu nhỏ nhất có file đó: thường chỉ một file; một file đặc trưng có thể có thêm bản
    # của dataset Hindi (ABL-01 mức D), cùng độ sâu vì cùng được dựng bằng relay.py.
    for depth in range(7):
        hits = sorted({os.path.realpath(h) for root in search_roots() for h in glob.glob(os.path.join(root, *["*"] * depth, name))})
        if hits:
            return [Path(h) for h in hits]
    return []


manifest = pd.read_csv(find_file("MANIFEST.csv"))
for extra in find_all("MANIFEST_hi.csv") + find_all("MANIFEST_sf.csv") + find_all("MANIFEST_v3.csv"):   # + EXTSF-01: SpeakingFaces, split "sf"; EXTV3-01: MAV-Celeb v3, split "v3"; chỉ để chấm        # ABL-01 mức D: giọng Hindi của người train MAV v2, split "hindi", chỉ để chấm
    manifest = pd.concat([manifest, pd.read_csv(extra)], ignore_index=True)
manifest = manifest[manifest["kind"].isin(["face", "voice"])].reset_index(drop=True)
folds = pd.read_csv(find_file("folds.csv"))
gender_of = dict(zip(folds["person"], folds["gender"]))
oof_trials = pd.read_csv(find_file("oof_trials.csv"))
for extra in find_all("oof_trials_hi.csv") + find_all("oof_trials_sf.csv") + find_all("oof_trials_v3.csv"):   # + ô sf_en (EXTSF-01), v3_en / v3_de (EXTV3-01)      # ô hi_ext: giọng Hindi chấm bằng mô hình của các fold khác; không bộ trộn nào học trên ô này
    oof_trials = pd.concat([oof_trials, pd.read_csv(extra)], ignore_index=True)
    print("thêm ô hi_ext:", int((oof_trials["cell"] == "hi_ext").sum()), "cặp thử", flush=True)
dev_trials = pd.read_csv(find_file("dev_trials.csv"))
rows_labelled = pd.read_csv(find_file("rows_labelled.csv"))
rows_vox = pd.read_csv(find_file("rows_aux.csv"))
rows_vox = rows_vox[rows_vox["source"] == "voxceleb2"].rename(columns={"id": "person"})
print("thiết bị:", DEVICE, "| hàng có nhãn", len(rows_labelled), "| hàng VoxCeleb2", len(rows_vox))

# %% [markdown]
# ## Cell 2. Đặc trưng và hàng học
#
# Đặc trưng của XALL chỉ có cho người có nhãn, đặc trưng của T3 có thêm VoxCeleb2, nên mỗi đầu có bảng file riêng để khỏi giữ ma trận VGG 4 096 chiều cho cả kho người phụ. Đặc trưng XALL giữ ở dạng thô (mạng tự chuẩn hoá); đặc trưng T3 được chuẩn hoá độ dài từng khối rồi ghép.
#
# Hàng học: XALL dùng mọi hàng bản 4 và tối đa 150 hàng mỗi người MAV-Celeb (cùng video). T3 dùng các hàng đó cộng hàng VoxCeleb2 (mặt khác video). Hàng có file hỏng bị loại.

# %%
print("[cell] 2. đặc trưng, hàng học", flush=True)


def feature_table(kind, sources):
    table = manifest[(manifest["kind"] == kind) & manifest["source"].isin(sources)].reset_index(drop=True)
    return table, dict(zip(table["relpath"], range(len(table))))


def load_aligned(kind, name, table, lookup):
    out = None
    for path in find_all(f"{kind}_{name}.npy"):      # thường một file; thêm file của dataset Hindi nếu có gắn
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


# XALL, luồng ib / age và điều kiện: chỉ người có nhãn (train và dev)
faces_x, face_row_x = feature_table("face", LABELLED + TEST_ONLY)
voices_x, voice_row_x = feature_table("voice", LABELLED + TEST_ONLY)
VGG = load_aligned("face", "vggface", faces_x, face_row_x)
IBF = load_aligned("face", "imagebind", faces_x, face_row_x)
AGEF = load_aligned("face", "age", faces_x, face_row_x)[:, AGE_COLUMN]
ECAPA = load_aligned("voice", "ecapa_btc", voices_x, voice_row_x)
IBA = load_aligned("voice", "imagebind_full", voices_x, voice_row_x)
AGE_GENDER = load_aligned("voice", "age_gender", voices_x, voice_row_x)     # tuổi×100, p(nữ), p(nam), p(trẻ em)
AGEV = AGE_GENDER[:, 0]
PV = AGE_GENDER[:, 2] / (AGE_GENDER[:, 1] + AGE_GENDER[:, 2] + 1e-9)

# T3: người có nhãn và VoxCeleb2
faces_t, face_row_t = feature_table("face", LABELLED + ["voxceleb2"] + TEST_ONLY)
voices_t, voice_row_t = feature_table("voice", LABELLED + ["voxceleb2"] + TEST_ONLY)
t3_face_parts = [load_aligned("face", n, faces_t, face_row_t) for n in T3_FACE_BLOCKS]
t3_voice_parts = [load_aligned("voice", n, voices_t, voice_row_t) for n in T3_VOICE_BLOCKS]
T3_FACE = np.hstack([unit_block(x) for x in t3_face_parts])
T3_VOICE = np.hstack([unit_block(x) for x in t3_voice_parts])
t3_face_ok = np.all([np.isfinite(x).all(1) for x in t3_face_parts], axis=0)
t3_voice_ok = np.all([np.isfinite(x).all(1) for x in t3_voice_parts], axis=0)
del t3_face_parts, t3_voice_parts


def attach(rows, face_lookup, voice_lookup, face_ok, voice_ok):
    # Thêm chỉ số dòng của mặt (fi) và giọng (vi) trong bảng đặc trưng; bỏ hàng có file hỏng.
    fi, vi = rows["face"].map(face_lookup), rows["voice"].map(voice_lookup)
    ok = fi.notna() & vi.notna()
    ok[ok] = face_ok[fi[ok].astype(int)] & voice_ok[vi[ok].astype(int)]
    out = rows[ok.to_numpy()].copy()
    out["fi"], out["vi"] = out["face"].map(face_lookup).astype(int), out["voice"].map(voice_lookup).astype(int)
    return out


def cap_mav(rows):
    rng = np.random.RandomState(CAP_SEED)
    kept = []
    for person, d in rows.groupby("person", sort=True):
        if d["source"].iloc[0] != "btc_v4" and len(d) > MAV_CAP:
            d = d.iloc[np.sort(rng.choice(len(d), MAV_CAP, replace=False))]
        kept.append(d)
    return pd.concat(kept, ignore_index=True)


xall_rows = cap_mav(attach(rows_labelled, face_row_x, voice_row_x, np.isfinite(VGG).all(1), np.isfinite(ECAPA).all(1)))
t3_labelled = cap_mav(attach(rows_labelled, face_row_t, voice_row_t, t3_face_ok, t3_voice_ok))
t3_vox = attach(rows_vox, face_row_t, voice_row_t, t3_face_ok, t3_voice_ok).assign(fold=0)
t3_rows = pd.concat([t3_labelled, t3_vox] if T3_VOX else [t3_labelled], ignore_index=True)
print("hàng XALL:", len(xall_rows), "| hàng T3:", len(t3_rows), f"({t3_rows['person'].nunique()} danh tính)")

# %% [markdown]
# ## Cell 3. Tiền xử lý, mạng và CCA
#
# `Prep` chuẩn hoá từng cột theo hàng học, rồi chiếu mặt xuống 256 thành phần chính; phía giọng chỉ chuẩn hoá. Thành phần chính lấy từ phân rã trị riêng của ma trận hiệp phương sai, cùng không gian con với SVD mà rẻ hơn khi có nhiều hàng.
#
# Mạng mỗi phía: Dropout → Linear 512 → BatchNorm → ReLU → Dropout → Linear 128 → chuẩn hoá độ dài. Hàm mất mát là InfoNCE nhiều dương với nhiệt độ 0,07: trong lô, mọi hàng cùng danh tính đều là dương của nhau. Lô gồm P người, mỗi người K hàng; AdamW, tốc độ học giảm theo cos sau mỗi epoch, không cắt gradient.
#
# `RidgeCCA` tìm 4 hướng chiếu mặt và 4 hướng chiếu giọng sao cho hai bên tương quan nhất (có số hạng ridge 1,0); điểm CCA là cos trong không gian 4 chiều đó.

# %%
print("[cell] 3. tiền xử lý, mạng, CCA", flush=True)


def top_components(Z, k):
    values, vectors = np.linalg.eigh(Z.T.astype(np.float64) @ Z.astype(np.float64))
    return vectors[:, np.argsort(values)[::-1][:k]].astype(np.float32)


class Prep:
    def __init__(self, Xf, Xv):
        self.mf, self.sf = Xf.mean(0), Xf.std(0) + 1e-6
        self.mv, self.sv = Xv.mean(0), Xv.std(0) + 1e-6
        self.Pf = top_components((Xf - self.mf) / self.sf, PCA_FACE)

    def face(self, X):
        return (((X - self.mf) / self.sf) @ self.Pf).astype(np.float32)

    def voice(self, X):
        return ((X - self.mv) / self.sv).astype(np.float32)


def branch(d_in):
    return nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(d_in, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU(),
                         nn.Dropout(DROPOUT), nn.Linear(HIDDEN, EMB))


class PairNet(nn.Module):
    def __init__(self, d_face, d_voice):
        super().__init__()
        self.face_branch, self.voice_branch = branch(d_face), branch(d_voice)

    def face(self, x):
        return F.normalize(self.face_branch(x), dim=1)

    def voice(self, x):
        return F.normalize(self.voice_branch(x), dim=1)


def multi_positive_infonce(u, w, labels):
    logits = u @ w.T / TAU
    same = (labels[:, None] == labels[None, :]).float()
    face_to_voice = -(F.log_softmax(logits, dim=1) * same).sum(1) / same.sum(1)
    voice_to_face = -(F.log_softmax(logits, dim=0) * same).sum(0) / same.sum(0)
    return 0.5 * (face_to_voice.mean() + voice_to_face.mean())


def train_pk(Xf, Xv, labels, P, K, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    ids, inverse = np.unique(labels, return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    rows_of = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    batches = max(1, len(labels) // (P * K))
    epochs = max(1, round(STEPS_TARGET / batches))
    net = PairNet(Xf.shape[1], Xv.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    face_gpu, voice_gpu = torch.from_numpy(Xf).to(DEVICE), torch.from_numpy(Xv).to(DEVICE)
    label_gpu = torch.from_numpy(inverse).to(DEVICE)
    for epoch in range(epochs):
        net.train()
        for _ in range(batches):
            chosen = rng.choice(len(ids), min(P, len(ids)), replace=False)
            idx = torch.from_numpy(np.concatenate([rng.choice(rows_of[c], K, replace=len(rows_of[c]) < K) for c in chosen])).to(DEVICE)
            loss = multi_positive_infonce(net.face(face_gpu[idx]), net.voice(voice_gpu[idx]), label_gpu[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
    print(f"    seed {seed}: {epochs} epoch × {batches} lô = {epochs * batches} bước, loss cuối {loss.item():.3f}", flush=True)
    return net.eval()


class RidgeCCA:
    def __init__(self, X, Y):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-6
        self.my, self.sy = Y.mean(0), Y.std(0) + 1e-6
        A0, B0 = (X - self.mx) / self.sx, (Y - self.my) / self.sy
        self.Px = top_components(A0, CCA_PCA_FACE) if CCA_PCA_FACE < X.shape[1] else np.eye(X.shape[1], dtype=np.float32)
        self.Py = top_components(B0, CCA_PCA_VOICE) if CCA_PCA_VOICE < Y.shape[1] else np.eye(Y.shape[1], dtype=np.float32)
        A, B = (A0 @ self.Px).astype(np.float64), (B0 @ self.Py).astype(np.float64)
        n = len(A)
        Lx = np.linalg.inv(np.linalg.cholesky(A.T @ A / n + CCA_REG * np.eye(A.shape[1])))
        Ly = np.linalg.inv(np.linalg.cholesky(B.T @ B / n + CCA_REG * np.eye(B.shape[1])))
        U, _, Vt = np.linalg.svd(Lx @ (A.T @ B / n) @ Ly.T)
        self.Wx, self.Wy = Lx.T @ U[:, :CCA_K], Ly.T @ Vt[:CCA_K].T

    def score(self, X, Y):
        tx = unit((((X - self.mx) / self.sx) @ self.Px) @ self.Wx)
        ty = unit((((Y - self.my) / self.sy) @ self.Py) @ self.Wy)
        return (tx * ty).sum(1)

# %% [markdown]
# ## Cell 4. Học một đầu và tính luồng điểm
#
# `fit_head` học `Prep`, các mạng (một mạng mỗi seed) và CCA trên cùng bộ hàng, rồi đo hằng số chuẩn hoá trên 20 000 cặp ngẫu nhiên trong các hàng bản 4 của phần train (RandomState(0), rút hàng mặt trước rồi hàng giọng). `deep` là trung bình cos đã chuẩn hoá của các mạng, `cca` là cos CCA đã chuẩn hoá.
#
# `xall_extra` đo hằng số cho hai luồng không học của XALL trên chính các cặp đó: trung bình ImageBind mặt và giọng (trên mọi hàng bản 4 của phần train), thang của `ib` và của `age`.
#
# `conditions` cho bốn biến điều kiện: `pf` là xác suất mặt là nam từ một hồi quy logistic trên ImageBind mặt đã chuẩn hoá độ dài (học trên mặt của người có nhãn trong phần train), `pv` là xác suất giọng là nam của mô hình wav2vec2 tuổi/giới, `agef` và `agev` là tuổi đoán từ mặt và từ giọng. Giá trị thiếu được thay bằng trung bình trên phần train.

# %%
print("[cell] 4. học một đầu, luồng điểm", flush=True)


def zscorer(values):
    return float(np.nanmean(values)), float(np.nanstd(values)) + 1e-9


def reference_pairs(rows):
    v4 = rows[rows["source"] == "btc_v4"]
    rr = np.random.RandomState(0)
    rf = rr.randint(len(v4), size=N_REFERENCE)
    rv = rr.randint(len(v4), size=N_REFERENCE)
    return v4["fi"].to_numpy()[rf], v4["vi"].to_numpy()[rv]


@torch.no_grad()
def net_cos(net, Xf, Xv, chunk=8192):
    out = []
    for i in range(0, len(Xf), chunk):
        a = net.face(torch.from_numpy(Xf[i:i + chunk]).to(DEVICE))
        b = net.voice(torch.from_numpy(Xv[i:i + chunk]).to(DEVICE))
        out.append((a * b).sum(1).double().cpu().numpy())
    return np.concatenate(out)


def fit_head(rows, FACE, VOICE, P, K, seeds):
    Xf, Xv = FACE[rows["fi"].to_numpy()], VOICE[rows["vi"].to_numpy()]
    prep = Prep(Xf, Xv)
    nets = [train_pk(prep.face(Xf), prep.voice(Xv), rows["person"].astype(str).to_numpy(), P, K, s) for s in seeds]
    cca = RidgeCCA(Xf, Xv)
    rf, rv = reference_pairs(rows)
    head = dict(prep=prep, nets=nets, cca=cca, FACE=FACE, VOICE=VOICE)
    head["z_nets"] = [zscorer(net_cos(n, prep.face(FACE[rf]), prep.voice(VOICE[rv]))) for n in nets]
    head["z_cca"] = zscorer(cca.score(FACE[rf], VOICE[rv]))
    return head


def head_streams(head, fi, vi):
    Xf, Xv = head["FACE"][fi], head["VOICE"][vi]
    Xf = np.where(np.isfinite(Xf), Xf, head["prep"].mf)          # file hỏng: về trung bình, tức 0 sau chuẩn hoá
    Xv = np.where(np.isfinite(Xv), Xv, head["prep"].mv)
    pf_in, pv_in = head["prep"].face(Xf), head["prep"].voice(Xv)
    deep = np.mean([(net_cos(n, pf_in, pv_in) - m) / s for n, (m, s) in zip(head["nets"], head["z_nets"])], axis=0)
    m, s = head["z_cca"]
    return deep, (head["cca"].score(Xf, Xv) - m) / s


def xall_extra(rows):
    v4 = rows[rows["source"] == "btc_v4"]
    c = {"mean_ibf": np.nanmean(IBF[v4["fi"]], axis=0), "mean_iba": np.nanmean(IBA[v4["vi"]], axis=0)}
    rf, rv = reference_pairs(rows)
    c["z_ib"] = zscorer(ib_raw(rf, rv, c))
    c["z_age"] = zscorer(-np.abs(AGEF[rf] - AGEV[rv]))
    return c


def ib_raw(fi, vi, c):
    f = np.where(np.isfinite(IBF[fi]), IBF[fi], c["mean_ibf"]) - c["mean_ibf"]
    v = np.where(np.isfinite(IBA[vi]), IBA[vi], c["mean_iba"]) - c["mean_iba"]
    return (unit(f) * unit(v)).sum(1)


def fit_conditions(train_persons):
    fm = faces_x["person"].isin(train_persons) & (faces_x["split"] == "train") & np.isfinite(IBF).all(1)
    vm = voices_x["person"].isin(train_persons) & (voices_x["split"] == "train")
    y = (faces_x.loc[fm, "person"].map(gender_of) == "M").astype(int)
    model = LogisticRegression(C=1.0, max_iter=3000).fit(unit(IBF[fm.to_numpy()]), y)
    return dict(face_lr=model, mean_ibf=np.nanmean(IBF[fm.to_numpy()], axis=0),
                fill_pv=float(np.nanmean(PV[vm.to_numpy()])), fill_agef=float(np.nanmean(AGEF[fm.to_numpy()])),
                fill_agev=float(np.nanmean(AGEV[vm.to_numpy()])))


def trial_streams(heads, trials):
    fx = trials["face"].map(face_row_x).to_numpy().astype(int)
    vx = trials["voice"].map(voice_row_x).to_numpy().astype(int)
    ft = trials["face"].map(face_row_t).to_numpy().astype(int)
    vt = trials["voice"].map(voice_row_t).to_numpy().astype(int)
    s = pd.DataFrame({"key": trials["key"].to_numpy()})
    s["xall_deep"], s["xall_cca"] = head_streams(heads["xall"], fx, vx)
    c = heads["extra"]
    s["xall_ib"] = (ib_raw(fx, vx, c) - c["z_ib"][0]) / c["z_ib"][1]
    s["xall_age"] = (-np.abs(AGEF[fx] - AGEV[vx]) - c["z_age"][0]) / c["z_age"][1]
    s["t3_deep"], s["t3_cca"] = head_streams(heads["t3"], ft, vt)
    k = heads["cond"]
    ibf = np.where(np.isfinite(IBF[fx]), IBF[fx], k["mean_ibf"])
    s["pf"] = k["face_lr"].predict_proba(unit(ibf))[:, 1]
    s["pv"] = np.where(np.isfinite(PV[vx]), PV[vx], k["fill_pv"])
    s["agef"] = np.where(np.isfinite(AGEF[fx]), AGEF[fx], k["fill_agef"])
    s["agev"] = np.where(np.isfinite(AGEV[vx]), AGEV[vx], k["fill_agev"])
    stream_columns = ["xall_deep", "xall_cca", "xall_ib", "xall_age", "t3_deep", "t3_cca"]
    s[stream_columns] = s[stream_columns].fillna(0.0)             # luồng không tính được: mức trung bình sau chuẩn hoá
    return s


def fit_all(fold):
    # fold = 0: mô hình cuối, học trên mọi người train
    xr = xall_rows[xall_rows["fold"] != fold]
    tr = t3_rows[(t3_rows["fold"] != fold) | (t3_rows["source"] == "voxceleb2")]
    if NEST_OUTER:      # NESTSTACK-01: người có nhãn của fold ngoài không vào phần học nào
        xr = xr[xr["fold"] != NEST_OUTER]
        tr = tr[(tr["fold"] != NEST_OUTER) | (tr["source"] == "voxceleb2")]
    print(f"  XALL: {len(xr)} hàng, {xr['person'].nunique()} người", flush=True)
    heads = {"xall": fit_head(xr, VGG, ECAPA, XALL["P"], XALL["K"], XALL["seeds"]), "extra": xall_extra(xr)}
    print(f"  T3: {len(tr)} hàng, {tr['person'].nunique()} danh tính", flush=True)
    heads["t3"] = fit_head(tr, T3_FACE, T3_VOICE, T3["P"], T3["K"], T3["seeds"])
    heads["cond"] = fit_conditions(sorted(set(xr["person"])))
    return heads

# %% [markdown]
# ## Cell 5. Điểm OOF theo fold
#
# Như notebook 20 và 21: ở fold k, mọi thứ (mạng, CCA, hằng số, bộ đoán giới) học trên người có nhãn của bốn fold còn lại, người VoxCeleb2 luôn có mặt, rồi chấm cặp thử OOF của fold k.

# %%
print("[cell] 5. điểm OOF theo fold", flush=True)
oof_parts = []
for fold in [f for f in sorted(oof_trials["fold"].unique()) if not NEST_OUTER or f != NEST_OUTER]:
    t0 = time.time()
    heads = fit_all(fold)
    trials = oof_trials[oof_trials["fold"] == fold]
    oof_parts.append(trial_streams(heads, trials).merge(trials[["key", "fold", "cell", "protocol", "label"]], on="key"))
    print(f"fold {fold}: xong {len(trials)} cặp thử [{time.time() - t0:.0f} s]", flush=True)
oof_streams = pd.concat(oof_parts, ignore_index=True)

# %% [markdown]
# ## Cell 6. Mô hình cuối, điểm dev và bảng EER từng luồng
#
# Mô hình cuối học trên mọi người train rồi chấm cặp thử dev. Bảng in EER của từng luồng đứng riêng, để thấy mỗi luồng mang bao nhiêu thông tin trước khi vào bộ trộn ở notebook 23.

# %%
print("[cell] 6. mô hình cuối, điểm dev, bảng EER", flush=True)
if NEST_OUTER:      # chế độ lồng chỉ cần điểm OOF trong; điểm dev dưới đây dùng lại mô hình fold cuối, không có nghĩa
    print(f"NEST_OUTER = {NEST_OUTER}: bỏ mô hình cuối", flush=True)
    final_heads = heads
else:
    final_heads = fit_all(0)
dev_streams = trial_streams(final_heads, dev_trials).merge(
    dev_trials[["key", "cell", "protocol", "label", "face_person"]], on="key")


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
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


STREAMS = ["xall_deep", "xall_cca", "xall_ib", "xall_age", "t3_deep", "t3_cca"]
table = pd.DataFrame({c: eer_table(dev_streams, c) for c in STREAMS}).T
print(table.round(2).to_string())
for p in ("g", "ng"):
    d = oof_streams[(oof_streams["protocol"] == p) & oof_streams["cell"].isin(["v4_en", "en_ext"])]
    print(f"  OOF {p}: " + ", ".join(f"{c} {compute_eer(d[c], d['label']):.1f}" for c in STREAMS))

oof_streams.to_csv(OUT / "streams_f1_oof.csv", index=False)
dev_streams.to_csv(OUT / "streams_f1_dev.csv", index=False)
json.dump({"table": table.round(4).to_dict(orient="index"),
           "config": {"abl": ABL, "abl_tag": ABL_TAG, "xall": XALL, "t3": T3, "t3_face": T3_FACE_BLOCKS,
                      "t3_voice": T3_VOICE_BLOCKS, "t3_vox": T3_VOX, "steps_target": STEPS_TARGET, "pca_face": PCA_FACE,
                      "cca": [CCA_K, CCA_REG, CCA_PCA_FACE, CCA_PCA_VOICE], "mav_cap": MAV_CAP,
                      "xall_rows": int(len(xall_rows)), "t3_rows": int(len(t3_rows)), "nest_outer": NEST_OUTER}},
          open(OUT / "results_xall_t3.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / "streams_f1_dev.csv", flush=True)
