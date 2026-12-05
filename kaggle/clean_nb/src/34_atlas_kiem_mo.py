# %% [markdown]
# # 34. FEATATLAS-02: kiểm các câu hỏi còn mở của bản đồ encoder
#
# Bản đồ encoder (`docs/ATLAS_ENCODER_2026-11-28.md`, notebook 33) để lại bốn câu hỏi cần trả lời trước khi xây một encoder mới tổng quát hoá các encoder cũ. Notebook này đo bốn câu đó theo luật ghi trước ở `Experiment/FEATATLAS-02/README.md` (28/11):
#
# - **K1.** Kênh chung giữa mặt và giọng có mang danh tính ngoài giới, tuổi và nguồn dữ liệu không? Người có nhãn đều là người nổi tiếng Nam Á (MAV-Celeb bản 1 phần lớn người Pakistan nói Urdu, bản 2 người Ấn Độ nói Hindi), nên "vùng" được xử lí bằng cách so trong cùng nguồn; notebook không suy đoán dân tộc của ai.
# - **K2.** Encoder giọng phân biệt English với Hindi vì ngôn ngữ hay vì phiên ghi âm?
# - **K3.** Thứ tự đóng góp của các encoder (rút từ bộ khớp tuyến tính) có giữ khi bộ khớp là mạng phi tuyến không?
# - **K4.** Khối `ecapa_sb6144` của SpeechBrain có giúp ở chế độ A (bộ khớp học trên người phụ) không? Cell 3 trích nó cho giọng người phụ.
#
# Notebook không học encoder nào cho hệ: bộ khớp tuyến tính và mạng hai tháp chỉ là dụng cụ đo. Chỉ dùng người train: 196 người có nhãn theo fold của notebook 09, người phụ VoxCeleb2 và VoxBlink (đã lọc giọng Bengali theo người), giọng Hindi của người MAV-Celeb bản 2 thuộc train (chỉ để đo). Không dùng dev, không dùng dữ liệu Evaluation.
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`, `flag2027-r01-adapt-p`, `flag2027-r01-hindi-p`, `flag2027-r01-hindifeats-p`, `flag2027-r01-streams-p`. Một GPU T4 và Internet (cài SpeechBrain, tải trọng số ECAPA), khoảng 45–75 phút. Đặt `SMOKE=1` để chạy thử trên CPU (3 000 người phụ, 25 % cặp thử, 400 file giọng người phụ, 40 bước học).

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình giữ nguyên của notebook 33 (danh sách encoder theo độ phủ, chín khối đầu vào của LPCA, số chiều giữ lại khi giảm chiều, số chiều chính tắc, mức điều chuẩn, cỡ các mẫu con) và thêm phần riêng của notebook này: mô hình ECAPA của SpeechBrain, công thức cố định của mạng hai tháp, số seed. Mục (ảnh mặt hoặc file giọng) được chia thành ba bảng: mục của người có nhãn (giọng tiếng Anh trước, giọng Hindi sau), mục của người phụ, và cặp thử OOF của notebook 09. Người phụ được chia cố định theo người như notebook 33: 90 % để học bộ khớp, 10 % giữ ra.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng mục và cặp thử", flush=True)
print("[boot] 34: FEATATLAS-02, kiểm các câu hỏi còn mở của bản đồ encoder", flush=True)

import os, glob, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr, norm, skew
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_curve, roc_auc_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

T0 = time.time()
SMOKE = os.environ.get("SMOKE", "0") == "1"
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT = WORK / "atlas2_out"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------- Cấu hình ----------------
LABELLED = ("btc_v4", "mavceleb_v1", "mavceleb_v2")
AUX = ("voxceleb2", "voxblink")
FACE_ALL = ["vggface", "imagebind", "clip", "farl16", "clipc5s"]                     # phủ mọi nguồn
VOICE_ALL = ["ecapa_btc", "whisper", "sam", "sam100p", "sam100f", "r221", "rn293", "ecapa1024"]
FACE_LAB = ["arcface", "adaface"]                                                    # chỉ người có nhãn
VOICE_LAB = ["imagebind", "imagebind_full", "imagebind_c1", "ecapa_sb192", "ecapa_sb6144"]
LPCA_FACE = ["clip", "imagebind", "clipc5s"]                                         # chín khối đầu vào của LPCA
LPCA_VOICE = ["sam", "r221", "ecapa_btc", "whisper", "rn293", "ecapa1024"]
EXTRA_A = ["face:vggface", "face:farl16", "voice:sam100p", "voice:sam100f"]          # khối chưa dùng, thử thêm ở chế độ A
SPEAKER = ["ecapa_btc", "sam", "sam100p", "sam100f", "r221", "rn293", "ecapa1024", "ecapa_sb192", "ecapa_sb6144"]
VISUAL = ["vggface", "imagebind", "clip", "farl16", "clipc5s", "arcface", "adaface"]
IN_SAMPLE_MAV = {"voice:imagebind_c1"}                                               # LoRA C1 đã học trên người MAV-Celeb train
ABL_H6 = {"face:clip": 0.13, "face:imagebind": 0.14, "face:clipc5s": 0.28, "voice:sam": 0.29, "voice:r221": 0.17,
          "voice:ecapa_btc": 0.09, "voice:whisper": 0.56, "voice:rn293": 0.24, "voice:ecapa1024": 0.31}  # ABL-01 §3.2, mức đầu H6
H7_OOF4 = 21.03
PCA_DIM, CCA_K, RIDGE = 128, 64, 0.1
N_PCA_FIT, N_GEOM, N_TWONN, N_CKA, N_PAIRS, N_PROBE = 30000, 10000, 5000, 3000, 20000, 8000
KNN_K, N_PERM, N_BOOT, N_AUX_KNN, N_AUX_TRIALS = 10, 200, 200, 3000, 20000
HOLD_FRACTION, SEED, SMOKE_AUX_PERSONS = 0.10, 0, 3000
if SMOKE:
    N_PCA_FIT, N_GEOM, N_TWONN, N_CKA, N_PAIRS, N_PROBE = 5000, 3000, 1500, 1000, 5000, 2000
    N_PERM, N_BOOT, N_AUX_KNN, N_AUX_TRIALS = 30, 30, 800, 4000
OOF4 = [("v4_en", "ng"), ("v4_en", "g"), ("en_ext", "ng"), ("en_ext", "g")]
EXTRA_CELLS = [("en_v2", "ng"), ("en_v2", "g"), ("hi_ext", "ng"), ("hi_ext", "g")]
# Riêng notebook 34
ECAPA_ID = "speechbrain/spkrec-ecapa-voxceleb"
NUM_WORKERS, SB_BATCH, SB_SMOKE_FILES = 4, 128, 400
SB_NAMES = ["ecapa_sb192", "ecapa_sb6144"]
AGE_GAP = 5.0                                                                        # chênh tuổi ước từ mặt tối đa trong tập khó
MLP_HIDDEN, MLP_OUT, MLP_DROPOUT, MLP_LR, MLP_BATCH, MLP_STEPS = 512, 128, 0.1, 1e-3, 1024, 3000
N_SEEDS_J9, N_SEEDS_LOBO = 3, 2
if SMOKE:
    MLP_STEPS, N_SEEDS_J9, N_SEEDS_LOBO = 40, 2, 1
# ------------------------------------------


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r and os.path.isdir(r)]


_FOUND = {}


def find_all(name):
    # Như notebook 20: mọi file tên `name` ở độ sâu nhỏ nhất có file đó (bản chính và bản Hindi của relay cùng độ sâu).
    if name not in _FOUND:
        _FOUND[name] = []
        for depth in range(8):
            hits = sorted({os.path.realpath(h) for root in search_roots() for h in glob.glob(os.path.join(root, *["*"] * depth, name))})
            if hits:
                _FOUND[name] = [Path(h) for h in hits]
                break
    return _FOUND[name]


def find_file(name):
    hits = find_all(name)
    if not hits:
        raise FileNotFoundError(f"không thấy {name}: hãy gắn các dataset ghi ở đầu notebook")
    return hits[0]


def video_of(relpath, source):
    parts = relpath.split("/")
    if source in ("mavceleb_v1", "mavceleb_v2"):
        return parts[5] if len(parts) > 5 else parts[-2]
    if source in AUX:
        return parts[4] if len(parts) > 4 else parts[-2]
    return parts[-1].rsplit(".", 1)[0]          # bản 4: mỗi đoạn là một video riêng


manifest = pd.read_csv(find_file("MANIFEST.csv"))
for extra in find_all("MANIFEST_hi.csv"):        # giọng Hindi của người MAV-Celeb v2 thuộc train, split "hindi", chỉ để chấm
    manifest = pd.concat([manifest, pd.read_csv(extra)], ignore_index=True)
manifest = manifest[manifest["kind"].isin(["face", "voice"])].drop_duplicates("relpath").reset_index(drop=True)
manifest["person"] = manifest["person"].astype(str)
manifest["pid"] = np.where(manifest["source"].isin(LABELLED), manifest["person"], manifest["source"] + "|" + manifest["person"])
manifest["video"] = [video_of(r, s) for r, s in zip(manifest["relpath"], manifest["source"])]

folds = pd.read_csv(find_file("folds.csv"))
folds["person"] = folds["person"].astype(str)
PERSONS = folds["person"].tolist()
P_INDEX = {p: i for i, p in enumerate(PERSONS)}
P_FOLD = folds["fold"].to_numpy()
P_MALE = (folds["gender"] == "M").to_numpy()
P_SOURCE = folds["source"].astype(str).to_numpy()
aux_g = pd.read_csv(find_file("aux_person_gender.csv"))
aux_gender_of = {f"{s}|{p}": g for s, p, g in zip(aux_g["source"], aux_g["person"].astype(str), aux_g["gender"])}

is_lab = (manifest["split"] == "train") & manifest["pid"].isin(P_INDEX)
is_aux = (manifest["split"] == "train") & manifest["source"].isin(AUX)
is_hi = (manifest["split"] == "hindi") & manifest["pid"].isin(P_INDEX)
aux_items = manifest[is_aux]
aux_persons = sorted(set(aux_items.loc[aux_items["kind"] == "face", "pid"]) & set(aux_items.loc[aux_items["kind"] == "voice", "pid"]))
rng = np.random.default_rng(SEED)
if SMOKE:
    aux_persons = sorted(rng.choice(aux_persons, min(SMOKE_AUX_PERSONS, len(aux_persons)), replace=False).tolist())
held_persons = set(rng.choice(aux_persons, int(round(HOLD_FRACTION * len(aux_persons))), replace=False).tolist())
AUX_P = {p: i for i, p in enumerate(aux_persons)}

FACE_ITEMS = manifest[is_lab & (manifest["kind"] == "face")].reset_index(drop=True)
VOICE_ITEMS = pd.concat([manifest[is_lab & (manifest["kind"] == "voice")].assign(is_hi=False),
                         manifest[is_hi & (manifest["kind"] == "voice")].assign(is_hi=True)], ignore_index=True)
N_EN = int((~VOICE_ITEMS["is_hi"]).sum())       # giọng tiếng Anh có nhãn đứng trước, giọng Hindi đứng sau
AUX_FACE = aux_items[(aux_items["kind"] == "face") & aux_items["pid"].isin(AUX_P)].reset_index(drop=True)
AUX_VOICE = aux_items[(aux_items["kind"] == "voice") & aux_items["pid"].isin(AUX_P)].reset_index(drop=True)
ITEMS = {"face": FACE_ITEMS, "voice": VOICE_ITEMS}
AUX_ITEMS = {"face": AUX_FACE, "voice": AUX_VOICE}
N_LAB = {"face": len(FACE_ITEMS), "voice": N_EN}
PIDX = {"face": FACE_ITEMS["pid"].map(P_INDEX).to_numpy(),
        "voice": VOICE_ITEMS["pid"].map(P_INDEX).fillna(-1).astype(int).to_numpy()}
AUX_PIDX = {"face": AUX_FACE["pid"].map(AUX_P).to_numpy(), "voice": AUX_VOICE["pid"].map(AUX_P).to_numpy()}
AUX_HELD = np.array([p in held_persons for p in aux_persons])
AUX_MALE = np.array([aux_gender_of.get(p, "U") == "M" for p in aux_persons])
AUX_HAS_GENDER = np.array([p in aux_gender_of for p in aux_persons])

rows_aux = pd.read_csv(find_file("rows_aux.csv"))
rows_aux["fi"] = rows_aux["face"].map(dict(zip(AUX_FACE["relpath"], range(len(AUX_FACE)))))
rows_aux["vi"] = rows_aux["voice"].map(dict(zip(AUX_VOICE["relpath"], range(len(AUX_VOICE)))))
rows_aux = rows_aux.dropna(subset=["fi", "vi"]).astype({"fi": int, "vi": int}).reset_index(drop=True)
rows_aux["held"] = rows_aux["id"].astype(str).isin(held_persons).to_numpy()
FACE_ROW = dict(zip(FACE_ITEMS["relpath"], range(len(FACE_ITEMS))))
VOICE_ROW = dict(zip(VOICE_ITEMS["relpath"], range(len(VOICE_ITEMS))))
rows_lab = pd.read_csv(find_file("rows_labelled.csv"))
rows_lab["fi"] = rows_lab["face"].map(FACE_ROW)
rows_lab["vi"] = rows_lab["voice"].map(VOICE_ROW)
rows_lab = rows_lab.dropna(subset=["fi", "vi"]).astype({"fi": int, "vi": int}).reset_index(drop=True)

trials = pd.read_csv(find_file("oof_trials.csv"))
for extra in find_all("oof_trials_hi.csv"):
    trials = pd.concat([trials, pd.read_csv(extra)], ignore_index=True)
v2 = (trials["cell"] == "en_ext") & trials["voice_person"].astype(str).str.startswith("mav_v2|")
trials = pd.concat([trials, trials[v2].assign(cell="en_v2", key=trials.loc[v2, "key"].astype(str) + "_v2")], ignore_index=True)
if SMOKE:
    trials = trials.groupby(["cell", "protocol", "fold"], group_keys=False).sample(frac=0.25, random_state=0)
trials["tf"] = trials["face"].map(FACE_ROW)
trials["tv"] = trials["voice"].map(VOICE_ROW)
n_unmapped = int(trials[["tf", "tv"]].isna().any(axis=1).sum())
trials = trials.dropna(subset=["tf", "tv"]).astype({"tf": int, "tv": int}).reset_index(drop=True)
TF, TV = trials["tf"].to_numpy(), trials["tv"].to_numpy()
LABEL = trials["label"].to_numpy().astype(int)
T_FOLD = trials["fold"].to_numpy()
T_FP = trials["face_person"].astype(str).map(P_INDEX).fillna(-1).astype(int).to_numpy()
T_VP = trials["voice_person"].astype(str).map(P_INDEX).fillna(-1).astype(int).to_numpy()
if "same_gender" not in trials.columns:
    trials["same_gender"] = ((T_FP >= 0) & (T_VP >= 0) & (P_MALE[T_FP] == P_MALE[T_VP])).astype(int)
CELL_IDX = {}
for c, p in OOF4 + EXTRA_CELLS:
    ix = np.flatnonzero(((trials["cell"] == c) & (trials["protocol"] == p)).to_numpy())
    if len(ix):
        CELL_IDX[(c, p)] = ix

print(f"người có nhãn {len(PERSONS)} | người phụ {len(aux_persons)} (giữ ra {len(held_persons)}) | SMOKE={SMOKE}")
print(f"mục có nhãn: mặt {len(FACE_ITEMS)}, giọng tiếng Anh {N_EN}, giọng Hindi {len(VOICE_ITEMS) - N_EN}")
print(f"mục người phụ: mặt {len(AUX_FACE)}, giọng {len(AUX_VOICE)} | hàng ghép người phụ {len(rows_aux)}, có nhãn {len(rows_lab)}")
print("cặp thử theo ô:", {f"{p}/{c}": len(ix) for (c, p), ix in CELL_IDX.items()}, "| không khớp mục:", n_unmapped, flush=True)

# %% [markdown]
# ## Cell 2. Công cụ
#
# Hàm dùng chung cho các cell sau:
#
# - EER theo ô và OOF4; khoảng tin cậy 95 % bằng rút lại người mặt theo phân phối Poisson, cùng một bộ mẫu cho mọi hệ nên hiệu giữa hai hệ là hiệu ghép cặp.
# - Đọc đặc trưng theo danh sách mục bằng ánh xạ bộ nhớ, gộp file của relay chính và relay Hindi theo đường dẫn.
# - Chuẩn hoá độ dài, phân tích thành phần chính (mỗi khối chia cho căn tổng phương sai giữ lại, nên tổng phương sai bằng 1), trung bình theo nhóm bằng ma trận thưa.
# - Tương quan chính tắc có điều chuẩn từ ma trận hiệp phương sai: chọn khối nào thì cắt khối đó trong ma trận chung, không phải tính lại trên dữ liệu.
# - Đặc điểm hình học, số chiều nội tại TwoNN, láng giềng chung và phép hoán vị, độ tương đồng hạt nhân tuyến tính không chệch, giá trị Shapley chính xác.

# %%
print("[cell] 2. công cụ: EER, đọc đặc trưng, giảm chiều, tương quan chính tắc, láng giềng, CKA, Shapley", flush=True)


def eer(score, label):
    ok = np.isfinite(score)
    if ok.sum() < 20 or len(np.unique(label[ok])) < 2:
        return np.nan
    fpr, tpr, _ = roc_curve(label[ok], score[ok])
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(100 * (fpr[i] + fnr[i]) / 2)


HARD_IDX = []


def oof4(score):
    return float(np.mean([eer(score[CELL_IDX[c]], LABEL[CELL_IDX[c]]) for c in OOF4]))


def cell_eers(score):
    out = {}
    for (c, p), ix in CELL_IDX.items():
        cover = float(np.isfinite(score[ix]).mean())
        out[f"{p}/{c}"] = eer(score[ix], LABEL[ix]) if cover >= 0.9 else np.nan
    out["OOF4"] = float(np.mean([out[f"{p}/{c}"] for c, p in OOF4]))
    if all(f"{p}/{c}" in out for c, p in EXTRA_CELLS):
        out["Hi-En(v2)"] = float(np.mean([out["ng/hi_ext"], out["g/hi_ext"]]) - np.mean([out["ng/en_v2"], out["g/en_v2"]]))
    out["HARD4"] = float(np.mean([eer(score[ix], LABEL[ix]) for ix in HARD_IDX])) if HARD_IDX else np.nan
    out["coverage"] = float(np.isfinite(score[np.concatenate([CELL_IDX[c] for c in OOF4])]).mean())
    return out


T_FP_CODES, _fp_uniq = pd.factorize(trials["face_person"].astype(str))
BOOT_W = np.random.default_rng(SEED + 1).poisson(1.0, size=(N_BOOT, len(_fp_uniq))).astype(np.float32)


def boot_eer(score, ix):
    ix = ix[np.isfinite(score[ix])]
    order = ix[np.argsort(-score[ix], kind="mergesort")]
    l = LABEL[order].astype(np.float32)
    w = BOOT_W[:, T_FP_CODES[order]]
    tp, fp = np.cumsum(w * l, 1), np.cumsum(w * (1 - l), 1)
    fnr = 1 - tp / np.maximum(tp[:, -1:], 1e-9)
    fpr = fp / np.maximum(fp[:, -1:], 1e-9)
    k = np.argmin(np.abs(fnr - fpr), 1)
    r = np.arange(len(k))
    return 100 * (fnr[r, k] + fpr[r, k]) / 2


def boot_oof4(score):
    return np.mean([boot_eer(score, CELL_IDX[c]) for c in OOF4], 0)


def delta_ci(score_a, score_b):
    d = boot_oof4(score_a) - boot_oof4(score_b)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def file_map(kind, name, relpaths):
    # Mỗi file `<kind>_<name>.npy` tìm thấy: (đường dẫn, dòng trong file, dòng trong bảng đích).
    want = pd.Series(np.arange(len(relpaths)), index=pd.Index(relpaths))
    out = []
    for path in find_all(f"{kind}_{name}.npy"):
        index = pd.read_csv(path.parent / f"{kind}s_index.csv", usecols=["relpath"])
        pos = index["relpath"].map(want).to_numpy(dtype=float)
        keep = np.flatnonzero(~np.isnan(pos))
        if len(keep):
            out.append((path, keep, pos[keep].astype(np.int64)))
    return out


def read_rows(fmap, n, transform=None, out_dim=None, chunk=20000):
    out = None
    for path, keep, rows in fmap:
        m = np.load(path, mmap_mode="r")
        if out is None:
            out = np.full((n, out_dim or m.shape[1]), np.nan, np.float32)
        for s in range(0, len(keep), chunk):
            x = np.asarray(m[keep[s:s + chunk]], dtype=np.float32)
            out[rows[s:s + chunk]] = x if transform is None else transform(x)
    return out


def unit_rows(x):
    ok = np.isfinite(x).all(1)
    u = np.zeros(x.shape, np.float32)
    u[ok] = x[ok] / np.maximum(np.linalg.norm(x[ok], axis=1, keepdims=True), 1e-8)
    return u, ok


def fit_pca(U, k=PCA_DIM):
    k = min(k, U.shape[1])
    mean = U.mean(0)
    total = float(((U - mean) ** 2).sum() / (len(U) - 1))
    p = PCA(n_components=k, svd_solver="randomized" if U.shape[1] > 1024 else "full", random_state=0).fit(U)
    w = p.explained_variance_
    return {"mean": p.mean_.astype(np.float32), "basis": (p.components_.T / np.sqrt(w.sum())).astype(np.float32),
            "kept": float(w.sum() / total)}


def unit_project(x, pca):
    u, ok = unit_rows(x)
    z = ((u - pca["mean"]) @ pca["basis"]).astype(np.float32)
    z[~ok] = np.nan
    return z


def group_mean(X, ok, gidx, n_groups):
    m = ok & (gidx >= 0)
    M = sparse.csr_matrix((np.ones(int(m.sum()), np.float32), (gidx[m], np.flatnonzero(m))), shape=(n_groups, len(X)))
    cnt = np.asarray(M.sum(1)).ravel()
    c = np.asarray(M @ np.nan_to_num(X)) / np.maximum(cnt, 1)[:, None]
    c[cnt == 0] = np.nan
    return c.astype(np.float32), cnt


def renorm(c):
    return c / np.maximum(np.linalg.norm(np.nan_to_num(c), axis=1, keepdims=True), 1e-8)


def inv_sqrt(M):
    w, V = np.linalg.eigh(M)
    return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


def cca_from_cov(C, mean, fj, vj, k=CCA_K, ridge=RIDGE):
    Cxx, Cyy, Cxy = C[np.ix_(fj, fj)], C[np.ix_(vj, vj)], C[np.ix_(fj, vj)]
    Cxx = Cxx + ridge * np.trace(Cxx) / len(fj) * np.eye(len(fj))
    Cyy = Cyy + ridge * np.trace(Cyy) / len(vj) * np.eye(len(vj))
    Wx, Wy = inv_sqrt(Cxx), inv_sqrt(Cyy)
    U, s, Vt = np.linalg.svd(Wx @ Cxy @ Wy, full_matrices=False)
    k = min(k, len(s))
    return {"A": (Wx @ U[:, :k]).astype(np.float32), "B": (Wy @ Vt[:k].T).astype(np.float32), "rho": s[:k],
            "mx": mean[fj].astype(np.float32), "my": mean[vj].astype(np.float32)}


class Layout:
    # Thứ tự cột của các khối mặt và khối giọng trong một ma trận chung [mặt | giọng].
    def __init__(self, fkeys, vkeys):
        self.fkeys, self.vkeys, self.fcol, self.vcol = list(fkeys), list(vkeys), {}, {}
        off = 0
        for k in self.fkeys:
            d = FEAT[k]["lab"].shape[1]
            self.fcol[k], off = np.arange(off, off + d), off + d
        self.nF, off = off, 0
        for k in self.vkeys:
            d = FEAT[k]["lab"].shape[1]
            self.vcol[k], off = np.arange(off, off + d), off + d
        self.nV = off

    def cols(self, fsel, vsel):
        fl = np.concatenate([self.fcol[k] for k in fsel])
        vl = np.concatenate([self.vcol[k] for k in vsel])
        return fl, vl

    def matrices(self, part):
        F = np.hstack([np.nan_to_num(FEAT[k][part]) for k in self.fkeys]).astype(np.float32)
        V = np.hstack([np.nan_to_num(FEAT[k][part]) for k in self.vkeys]).astype(np.float32)
        return F, V


def fit_cca(C, mean, layout, fsel, vsel, **kw):
    fl, vl = layout.cols(fsel, vsel)
    m = cca_from_cov(C, mean, fl, layout.nF + vl, **kw)
    m.update(fl=fl, vl=vl, fsel=list(fsel), vsel=list(vsel))
    return m


def cca_embed(m, F, V, rf, rv):
    # Chỉ chiếu các hàng rf (mặt) và rv (giọng) cần dùng, cắt đúng các cột của khối đã chọn.
    w = np.sqrt(np.clip(m["rho"], 0, None)).astype(np.float32)
    a = ((F[np.ix_(rf, m["fl"])] - m["mx"]) @ m["A"]) * w
    b = ((V[np.ix_(rv, m["vl"])] - m["my"]) @ m["B"]) * w
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
    return a, b


def raw_pair_scores(m, F, V, fi, vi):
    uf, jf = np.unique(fi, return_inverse=True)
    uv, jv = np.unique(vi, return_inverse=True)
    a, b = cca_embed(m, F, V, uf, uv)
    return np.einsum("ij,ij->i", a[jf], b[jv]).astype(np.float64)


def pair_scores(m, F, V, okF, okV, fi, vi):
    s = raw_pair_scores(m, F, V, fi, vi)
    fok = np.all([okF[k] for k in m["fsel"]], 0)
    vok = np.all([okV[k] for k in m["vsel"]], 0)
    s[~(fok[fi] & vok[vi])] = np.nan
    return s


def cov_sums(F, V, fi, vi, chunk=20000):
    d = F.shape[1] + V.shape[1]
    S, Q = np.zeros(d), np.zeros((d, d))
    for s in range(0, len(fi), chunk):
        Z = np.hstack([F[fi[s:s + chunk]], V[vi[s:s + chunk]]]).astype(np.float32)
        S += Z.sum(0, dtype=np.float64)
        Q += (Z.T @ Z).astype(np.float64)
    return len(fi), S, Q


def cov_from_sums(n, S, Q):
    mean = S / n
    return Q / n - np.outer(mean, mean), mean


def sample_pairs(T, n_pairs, rng):
    # Cặp trong cùng miền: cùng người khác video, cùng người cùng video, khác người cùng giới.
    pid = T["pid"].to_numpy()
    vid = (T["pid"] + "/" + T["video"].astype(str)).to_numpy()
    male = np.array([P_MALE[P_INDEX[p]] for p in pid])
    mav = T["source"].isin(["mavceleb_v1", "mavceleb_v2"]).to_numpy()
    groups = {p: np.flatnonzero(pid == p) for p in np.unique(pid)}
    out = {"diff_video": [], "same_video": []}
    for a in rng.integers(0, len(T), size=n_pairs * 6):
        cand = groups[pid[a]]
        b = cand[rng.integers(len(cand))]
        if b == a:
            continue
        key = "same_video" if vid[b] == vid[a] else "diff_video"
        if len(out[key]) < n_pairs:
            out[key].append((a, b))
        if len(out["diff_video"]) >= n_pairs and len(out["same_video"]) >= n_pairs:
            break
    neg = []
    pools = {g: np.flatnonzero(male == g) for g in (True, False)}
    while len(neg) < n_pairs:
        a = int(rng.integers(len(T)))
        pool = pools[male[a]]
        b = int(pool[rng.integers(len(pool))])
        if pid[b] != pid[a]:
            neg.append((a, b))
    out["neg"] = neg
    out = {k: np.array(v, dtype=np.int64).reshape(-1, 2) for k, v in out.items()}
    out["mav_dv"] = mav[out["diff_video"][:, 0]] if len(out["diff_video"]) else np.zeros(0, bool)
    return out


def identity_stats(U, ok, pairs):
    cos = {}
    for k in ("diff_video", "same_video", "neg"):
        p = pairs[k]
        m = ok[p[:, 0]] & ok[p[:, 1]] if len(p) else np.zeros(0, bool)
        cos[k] = np.einsum("ij,ij->i", U[p[m, 0]], U[p[m, 1]]) if len(p) else np.zeros(0)
        if k == "diff_video":
            mav_dv = pairs["mav_dv"][m]
    s = np.r_[cos["diff_video"], cos["neg"]]
    y = np.r_[np.ones(len(cos["diff_video"])), np.zeros(len(cos["neg"]))]
    sv = float(cos["same_video"].mean()) if len(cos["same_video"]) else np.nan
    dv_mav = float(cos["diff_video"][mav_dv].mean()) if mav_dv.any() else np.nan
    ng = float(cos["neg"].mean())
    return {"identity_eer": eer(s, y), "cos_same_video": sv, "cos_diff_video": float(cos["diff_video"].mean()),
            "cos_neg_same_gender": ng, "session_index": (sv - dv_mav) / (sv - ng) if np.isfinite(sv) else np.nan,
            "n_same_video": len(cos["same_video"]), "n_diff_video": len(cos["diff_video"])}


def twonn_hub(U, k=KNN_K):
    G = U @ U.T
    np.fill_diagonal(G, -np.inf)
    part = np.partition(-G, 1, axis=1)[:, :2]
    r1 = np.sqrt(np.maximum(2 + 2 * part[:, 0], 0))          # part = −cos: khoảng cách = căn(2 − 2 cos)
    r2 = np.sqrt(np.maximum(2 + 2 * part[:, 1], 0))
    good = r1 > 1e-6
    mu = np.sort(r2[good] / r1[good])
    mu = mu[: int(0.9 * len(mu))]
    logs = np.log(np.maximum(mu, 1.0)).sum()
    twonn = float(len(mu) / logs) if logs > 0 else np.nan
    nn = np.argpartition(-G, k, axis=1)[:, :k]
    occ = np.bincount(nn.ravel(), minlength=len(U))
    return twonn, float(skew(occ))


def geometry(U, norms, person, rng):
    n, d = U.shape
    m = U.mean(0)
    aniso = float((n * n * (m @ m) - n) / (n * (n - 1)))
    Xc = U - m
    G = (Xc.T @ Xc) if d <= n else (Xc @ Xc.T)
    lam = np.sort(np.clip(np.linalg.eigvalsh(G.astype(np.float64) / (n - 1)), 0, None))[::-1]
    p = lam / lam.sum()
    pz = p[p > 0]
    codes, uniq = pd.factorize(person)
    means, cnt = group_mean(U, np.ones(n, bool), codes, len(uniq))
    between = float((cnt * ((means - m) ** 2).sum(1)).sum())
    within = float(((U - means[codes]) ** 2).sum())
    twonn, hub = twonn_hub(U[rng.permutation(n)[:min(N_TWONN, n)]])
    return {"effective_rank": float(np.exp(-(pz * np.log(pz)).sum())), "participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum()),
            "pcs_90": int(np.searchsorted(np.cumsum(p), 0.90) + 1), "anisotropy": aniso, "twonn_dim": twonn,
            "hubness_skew": hub, "norm_cv": float(norms.std() / max(norms.mean(), 1e-12)),
            "fisher_ratio": float((between / (len(uniq) - 1)) / (within / (n - len(uniq))))}


def knn_sets(X, k, groups=None):
    S = (X @ X.T).astype(np.float32)
    np.fill_diagonal(S, -np.inf)
    if groups is not None:
        S[groups[:, None] != groups[None, :]] = -np.inf
    return np.argpartition(-S, k, axis=1)[:, :k]


def mknn(Nf, Nv):
    return float((Nf[:, :, None] == Nv[:, None, :]).any(2).sum(1).mean() / Nf.shape[1])


def mknn_null(Nf, Nv, groups, n_perm, rng):
    n, vals = len(Nf), []
    for _ in range(n_perm):
        if groups is None:
            pi = rng.permutation(n)
        else:
            pi = np.arange(n)
            for g in np.unique(groups):
                ix = np.flatnonzero(groups == g)
                pi[ix] = rng.permutation(ix)
        inv = np.empty(n, np.int64)
        inv[pi] = np.arange(n)
        vals.append(mknn(Nf, inv[Nv[pi]]))
    return np.array(vals)


def gram(X):
    K = (X @ X.T).astype(np.float32)
    np.fill_diagonal(K, 0.0)
    return K


def hsic1(K, L):
    n = K.shape[0]
    ks, ls = K.sum(0, dtype=np.float64), L.sum(0, dtype=np.float64)
    return float((np.sum(K * L, dtype=np.float64) + ks.sum() * ls.sum() / ((n - 1) * (n - 2)) - 2 * (ks @ ls) / (n - 2)) / (n * (n - 3)))


def cka_table(rows_g, cols_g):
    h = {k: hsic1(g, g) for k, g in {**rows_g, **cols_g}.items()}
    M = pd.DataFrame(index=list(rows_g), columns=list(cols_g), dtype=float)
    for a, ga in rows_g.items():
        for b, gb in cols_g.items():
            M.loc[a, b] = hsic1(ga, gb) / math.sqrt(max(h[a] * h[b], 1e-30))
    return M


def shapley(values, n):
    phi = np.zeros(n)
    for S, vS in values.items():
        s = bin(S).count("1")
        for i in range(n):
            if not S >> i & 1:
                w = math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
                phi[i] += w * (vS - values[S | 1 << i])
    return phi


def standardize_cols(X, ref):
    ok = np.isfinite(X).all(1)
    mu, sd = X[ref & ok].mean(0), X[ref & ok].std(0) + 1e-6
    Z = ((X - mu) / sd / np.sqrt(X.shape[1])).astype(np.float32)
    Z[~ok] = np.nan
    return Z, ok


def dprime(s, y):
    p, n = s[y == 1], s[y == 0]
    return float((p.mean() - n.mean()) / np.sqrt((p.var() + n.var()) / 2))


print("xong công cụ", flush=True)

# %% [markdown]
# ## Cell 3. ECAPA của SpeechBrain cho giọng người phụ
#
# FEATATLAS-01 chỉ có `ecapa_sb192` và `ecapa_sb6144` cho người có nhãn (notebook 06), nên chưa đo được hai khối này ở chế độ A. Cell này trích chúng cho mọi file giọng của người phụ trong bảng mục, đúng cách của notebook 06:
#
# - mô hình `speechbrain/spkrec-ecapa-voxceleb` đông cứng;
# - một kênh, 16 kHz; file của người phụ dùng nguyên (không cắt cửa sổ giữa như giọng MAV-Celeb ở notebook 06), file ngắn hơn một giây được lặp cho đủ;
# - vector 192 chiều, cộng đầu ra 6 144 chiều của lớp gộp thống kê có chú ý (lấy bằng một hook).
#
# File cùng độ dài được gộp thành lô. Mô hình ở chế độ suy luận và chuẩn hoá theo từng câu, nên kết quả không phụ thuộc lô. Đặc trưng ghi tạm vào `/tmp` (không vào output, vì VoxBlink cấm phân phối lại) dưới dạng float16, kèm bảng chỉ mục như notebook 06. Cell 4 nạp chúng cùng bản của người có nhãn.

# %%
print("[cell] 3. trích ECAPA SpeechBrain cho giọng người phụ", flush=True)
import subprocess, sys
try:
    import speechbrain  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "speechbrain"], check=True)
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
import torchaudio
import torchaudio.functional as AF
for _name, _f in [("list_audio_backends", lambda: ["soundfile"]), ("get_audio_backend", lambda: "soundfile"),
                  ("set_audio_backend", lambda *a, **k: None)]:
    if not hasattr(torchaudio, _name):
        setattr(torchaudio, _name, _f)
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("thiết bị:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)


def find_media_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


TRAIN_BASE = find_media_base("train")
av_rel = AUX_VOICE["relpath"].tolist()
print("file giọng người phụ đầu tiên:", TRAIN_BASE / av_rel[0], (TRAIN_BASE / av_rel[0]).exists(), flush=True)
assert (TRAIN_BASE / av_rel[0]).exists(), "không thấy file giọng của người phụ trong traindev-p"
todo = np.arange(len(av_rel)) if not SMOKE else np.arange(min(SB_SMOKE_FILES, len(av_rel)))

ecapa = EncoderClassifier.from_hparams(source=ECAPA_ID, savedir="/tmp/sb_ecapa", run_opts={"device": str(DEVICE)},
                                       local_strategy=LocalStrategy.COPY)
ecapa.mods.eval()
pooled = {}
ecapa.mods.embedding_model.asp.register_forward_hook(lambda module, inputs, output: pooled.__setitem__("x", output))


def load_wave(rel):
    try:
        wave, rate = sf.read(str(TRAIN_BASE / rel), dtype="float32", always_2d=True)
    except Exception:
        return None
    wave = wave.mean(1)
    if rate != 16000:
        wave = AF.resample(torch.from_numpy(wave), rate, 16000).numpy()
    if len(wave) == 0 or not np.isfinite(wave).all() or np.abs(wave).max() == 0:
        return None
    if len(wave) < 16000:
        wave = np.tile(wave, math.ceil(16000 / len(wave)))[:16000]
    return np.ascontiguousarray(wave, dtype=np.float32)


class AuxVoices(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        j = int(self.rows[i])
        return j, load_wave(av_rel[j])


E192 = np.full((len(av_rel), 192), np.nan, np.float16)
E6144 = np.full((len(av_rel), 6144), np.nan, np.float16)


def embed_batch(idx, waves):
    x = torch.from_numpy(np.stack(waves)).to(DEVICE)
    rel = torch.ones(len(waves), device=DEVICE)
    feats = ecapa.mods.mean_var_norm(ecapa.mods.compute_features(x), rel)
    e = ecapa.mods.embedding_model(feats, rel)
    E192[idx] = e.reshape(len(waves), -1).float().cpu().numpy()
    E6144[idx] = pooled["x"].reshape(len(waves), -1).float().cpu().numpy()


buckets, buffered, failed, t_sb = {}, 0, 0, time.time()
loader = torch.utils.data.DataLoader(AuxVoices(todo), batch_size=None, num_workers=NUM_WORKERS, shuffle=False,
                                     collate_fn=lambda s: s)
with torch.no_grad():
    for n, (j, wave) in enumerate(loader):
        if wave is None:
            failed += 1
        else:
            b = buckets.setdefault(len(wave), ([], []))
            b[0].append(j)
            b[1].append(wave)
            buffered += 1
            if len(b[0]) == SB_BATCH:
                embed_batch(np.array(b[0]), b[1])
                buffered -= len(b[0])
                del buckets[len(wave)]
            elif buffered > 8 * SB_BATCH:          # nhiều độ dài khác nhau: xả mọi lô dở để giới hạn bộ nhớ
                for ii, ww in buckets.values():
                    embed_batch(np.array(ii), ww)
                buckets, buffered = {}, 0
        if n % 10000 == 0:
            print(f"  ECAPA người phụ: {n}/{len(todo)}, hỏng {failed} [{time.time() - T0:.0f} s]", flush=True)
    for ii, ww in buckets.values():
        embed_batch(np.array(ii), ww)

SB_DIR = Path("/tmp/sb_aux")
for name, mat in (("ecapa_sb192", E192), ("ecapa_sb6144", E6144)):
    folder = SB_DIR / f"voice_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"voice_{name}.npy", mat)
    pd.DataFrame({"relpath": av_rel}).to_csv(folder / "voices_index.csv", index=False)
    _FOUND[f"voice_{name}.npy"] = find_all(f"voice_{name}.npy") + [folder / f"voice_{name}.npy"]
    print(f"  {name}: {mat.shape}, hợp lệ trong phần trích {np.isfinite(mat[todo, 0]).mean():.3f} -> {folder}", flush=True)
SB_STATS = {"files": int(len(todo)), "failed": int(failed), "seconds": round(time.time() - t_sb)}
print("trích xong:", SB_STATS, f"[{time.time() - T0:.0f} s]", flush=True)
del ecapa, E192, E6144, loader
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 4. Nạp đặc trưng, thuộc tính, tập khó
#
# Giống Cell 4 của notebook 33 nhưng chỉ giữ phần cần cho bốn câu hỏi:
#
# - 15 khối phủ mọi nguồn: 5 mặt, 8 giọng, 2 khối SpeechBrain vừa trích. Mỗi khối giảm còn 128 chiều, giảm chiều học trên 30 000 mục người phụ.
# - `imagebind` âm thanh: chỉ người có nhãn, dùng cho câu hỏi ngôn ngữ.
#
# Thuộc tính: tuổi và xác suất là nam từ mặt, tuổi và giới từ giọng. Từ đó có:
#
# - tập khó HARD4 của notebook 33: cặp sai cùng giới, chênh tuổi ước từ mặt dưới 5 năm;
# - tập khó mới HARDSRC: thêm điều kiện cùng nguồn dữ liệu;
# - đầu dò tuổi cho người phụ (ridge từ CLIP mặt sang tuổi ước từ mặt);
# - bộ khớp chỉ dùng thuộc tính, như notebook 33.

# %%
print("[cell] 4. nạp đặc trưng, thuộc tính, tập khó và bộ khớp chỉ dùng thuộc tính", flush=True)
rng = np.random.default_rng(SEED + 2)
for _n in (N_GEOM, N_CKA):          # rút như notebook 33 trước khi chọn mẫu giảm chiều, để mẫu giảm chiều trùng notebook 33
    _ = [rng.choice(N_LAB[k], min(_n, N_LAB[k]), replace=False) for k in ("face", "voice")]
PCA_FIT_IDX = {k: np.sort(rng.choice(len(AUX_ITEMS[k]), min(N_PCA_FIT, len(AUX_ITEMS[k])), replace=False)) for k in ("face", "voice")}
ENCODERS = ([("face", n, "all") for n in FACE_ALL] + [("voice", n, "all") for n in VOICE_ALL + SB_NAMES] +
            [("voice", "imagebind", "lab")])
FEAT, MISSING = {}, []
for kind, name, cover in ENCODERS:
    key, t = f"{kind}:{name}", time.time()
    items, nl = ITEMS[kind], N_LAB[kind]
    fmap = file_map(kind, name, items["relpath"].tolist())
    if not fmap:
        MISSING.append(key)
        print("  thiếu", key, flush=True)
        continue
    U, ok = unit_rows(read_rows(fmap, len(items)))
    if cover == "all":
        fit_rel = AUX_ITEMS[kind]["relpath"].iloc[PCA_FIT_IDX[kind]].tolist()
        Ufit, okfit = unit_rows(read_rows(file_map(kind, name, fit_rel), len(fit_rel)))
        fit_rows = Ufit[okfit]
        if len(fit_rows) < 4 * PCA_DIM:               # chỉ xảy ra ở chạy thử: thêm mục có nhãn cho đủ hàng
            fit_rows = np.vstack([fit_rows, U[:nl][ok[:nl]]])
        pca = fit_pca(fit_rows)
        del Ufit, fit_rows
    else:
        pca = fit_pca(U[:nl][ok[:nl]])
    Z = np.full((len(U), pca["basis"].shape[1]), np.nan, np.float32)
    Z[ok] = (U[ok] - pca["mean"]) @ pca["basis"]
    del U
    entry = {"lab": Z, "ok": ok, "kept": pca["kept"], "dim": len(pca["mean"]), "cover": cover}
    if cover == "all":
        za = read_rows(file_map(kind, name, AUX_ITEMS[kind]["relpath"].tolist()), len(AUX_ITEMS[kind]),
                       transform=lambda x: unit_project(x, pca), out_dim=pca["basis"].shape[1])
        entry["aux"], entry["aux_ok"] = za, np.isfinite(za).all(1)
    FEAT[key] = entry
    print(f"  {key}: {entry['dim']} chiều, hợp lệ {ok[:nl].mean():.3f}" +
          (f", Hindi {ok[nl:].mean():.3f}" if kind == "voice" and len(ok) > nl else "") +
          (f", người phụ {entry['aux_ok'].mean():.3f}" if cover == "all" else "") +
          f", PCA giữ {pca['kept']:.3f} [{time.time() - t:.0f} s, tổng {time.time() - T0:.0f} s]", flush=True)


def load_attr(kind, name):
    fmap = file_map(kind, name, ITEMS[kind]["relpath"].tolist())
    if not fmap:
        MISSING.append(f"{kind}:{name}")
        return None
    return read_rows(fmap, len(ITEMS[kind]))


face_age, face_pmale, voice_ag = load_attr("face", "age"), load_attr("face", "pmale"), load_attr("voice", "age_gender")
FACE_AGE_P = group_mean(face_age[:, :1], np.isfinite(face_age[:, 0]), PIDX["face"], len(PERSONS))[0][:, 0]
age_gap = np.abs(FACE_AGE_P[T_FP] - np.where(T_VP >= 0, FACE_AGE_P[np.maximum(T_VP, 0)], np.nan))
same_gender = trials["same_gender"].astype(bool).to_numpy()
src_f = np.where(T_FP >= 0, P_SOURCE[np.maximum(T_FP, 0)], "?")
src_v = np.where(T_VP >= 0, P_SOURCE[np.maximum(T_VP, 0)], "!")
same_source = src_f == src_v
HARD_IDX = [ix[(LABEL[ix] == 1) | (same_gender[ix] & (age_gap[ix] < AGE_GAP))] for ix in (CELL_IDX[c] for c in OOF4)]
HARDSRC_IDX = [ix[(LABEL[ix] == 1) | (same_gender[ix] & same_source[ix] & (age_gap[ix] < AGE_GAP))] for ix in (CELL_IDX[c] for c in OOF4)]


def subset_eer(score, idx_list):
    return float(np.mean([eer(score[ix], LABEL[ix]) for ix in idx_list]))


print("cặp sai còn lại mỗi ô: HARD4", [int((LABEL[h] == 0).sum()) for h in HARD_IDX],
      "| HARDSRC", [int((LABEL[h] == 0).sum()) for h in HARDSRC_IDX], "| thiếu:", MISSING, flush=True)


clip = FEAT["face:clip"]
oka = clip["ok"] & np.isfinite(face_age[:, 0])
sc_age = StandardScaler().fit(clip["lab"][oka])
age_model = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(sc_age.transform(clip["lab"][oka]), face_age[oka, 0])
aux_age_item = np.full(len(AUX_FACE), np.nan)
aux_age_item[clip["aux_ok"]] = age_model.predict(sc_age.transform(clip["aux"][clip["aux_ok"]]))
AUX_AGE_P = group_mean(aux_age_item[:, None], np.isfinite(aux_age_item), AUX_PIDX["face"], len(aux_persons))[0][:, 0]

pf, pv = face_pmale[TF, 0], voice_ag[TV, 2]
af, av = face_age[TF, 0], voice_ag[TV, 0]
X_att = np.c_[np.abs(pf - pv), np.abs(af - av), pf * pv + (1 - pf) * (1 - pv)]
ok_att = np.isfinite(X_att).all(1)
base_cells = trials["cell"].isin(["v4_en", "en_ext"]).to_numpy()
prot = trials["protocol"].to_numpy()
attr_score = np.full(len(trials), np.nan)
for p in ("ng", "g"):
    for f in np.unique(T_FOLD):
        tr = base_cells & ok_att & (prot == p) & (T_FOLD != f)
        te = ok_att & (prot == p) & (T_FOLD == f)
        if tr.sum() > 50 and te.sum():
            attr_score[te] = LogisticRegression(max_iter=2000).fit(X_att[tr], LABEL[tr]).decision_function(X_att[te])
print(f"bộ khớp chỉ thuộc tính: OOF4 {oof4(attr_score):.2f}, HARD4 {subset_eer(attr_score, HARD_IDX):.2f}, "
      f"HARDSRC {subset_eer(attr_score, HARDSRC_IDX):.2f} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 5. K2: ngôn ngữ hay phiên
#
# Trên 84 người MAV-Celeb v2 có cả giọng English và Hindi, lấy mẫu một lần (dùng chung cho mọi encoder) bốn loại cặp, mỗi loại tối đa 40 cặp mỗi người:
#
# | Ký hiệu | Cặp | Ngôn ngữ |
# |---|---|---|
# | d0 | cùng người, cùng video | English–English |
# | d_phiên | cùng người, khác video | English–English |
# | d_ngữ | cùng người | English–Hindi |
# | d_khác | khác người cùng giới | English–English |
#
# Khoảng cách là 1 − cosin trong không gian 128 chiều đã giảm chiều và đưa về tâm của từng encoder, trung bình theo người.
#
# - Chỉ số ngôn ngữ L = (d_ngữ − d_phiên) / (d_khác − d0): phần dịch chuyển do ngôn ngữ ngoài phần do đổi video, tính theo đơn vị khoảng cách giữa hai người.
# - Chỉ số phiên S = (d_phiên − d0) / (d_khác − d0).
# - Khoảng tin cậy: bootstrap theo người.

# %%
print("[cell] 5. K2: ngôn ngữ hay phiên", flush=True)
lrng = np.random.default_rng(SEED + 7)
pv_all = PIDX["voice"]
vid_all = VOICE_ITEMS["video"].astype(str).to_numpy()
hi_all = VOICE_ITEMS["is_hi"].to_numpy(bool)
src_all = VOICE_ITEMS["source"].astype(str).to_numpy()
en_v2_items = np.flatnonzero(~hi_all & (src_all == "mavceleb_v2") & (pv_all >= 0))
hi_v2_items = np.flatnonzero(hi_all & (pv_all >= 0))
persons_l = np.intersect1d(np.unique(pv_all[en_v2_items]), np.unique(pv_all[hi_v2_items]))
EN_OF = {p: en_v2_items[pv_all[en_v2_items] == p] for p in persons_l}
HI_OF = {p: hi_v2_items[pv_all[hi_v2_items] == p] for p in persons_l}
MAXP = 40


def take(pairs, n):
    return pairs[lrng.choice(len(pairs), n, replace=False)] if len(pairs) > n else pairs


PL = {"d0": [], "dsess": [], "dlang": [], "ddiff": []}
for p in persons_l:
    E, H = EN_OF[p], HI_OF[p]
    ii, jj = np.triu_indices(len(E), 1)
    same = vid_all[E][ii] == vid_all[E][jj]
    for name, m in (("d0", same), ("dsess", ~same)):
        pr = take(np.c_[E[ii[m]], E[jj[m]]], MAXP)
        PL[name].append(np.c_[pr, np.full(len(pr), p)])
    pr = take(np.c_[np.repeat(E, len(H)), np.tile(H, len(E))], MAXP)
    PL["dlang"].append(np.c_[pr, np.full(len(pr), p)])
    others = persons_l[(persons_l != p) & (P_MALE[persons_l] == P_MALE[p])]
    if len(others):
        q = lrng.choice(others, MAXP)
        e1 = lrng.choice(E, MAXP)
        e2 = np.array([lrng.choice(EN_OF[x]) for x in q])
        PL["ddiff"].append(np.c_[e1, e2, np.full(MAXP, p)])
PL = {k: np.vstack(v).astype(np.int64) if v else np.zeros((0, 3), np.int64) for k, v in PL.items()}
print(f"  {len(persons_l)} người có cả English và Hindi; số cặp:", {k: len(v) for k, v in PL.items()}, flush=True)

LANG = []
for key in [k for k in FEAT if k.startswith("voice:")]:
    e = FEAT[key]
    ok = e["ok"]
    if ok[hi_v2_items].sum() < 50:
        print(f"  {key}: không có giọng Hindi, bỏ qua", flush=True)
        continue
    Zc = np.nan_to_num(e["lab"])
    Zc = Zc / (np.linalg.norm(Zc, axis=1, keepdims=True) + 1e-9)
    sums, cnts = {}, {}
    for name, P in PL.items():
        good = ok[P[:, 0]] & ok[P[:, 1]]
        d = 1 - np.einsum("ij,ij->i", Zc[P[good, 0]], Zc[P[good, 1]])
        sums[name] = np.bincount(P[good, 2], weights=d, minlength=len(PERSONS))
        cnts[name] = np.bincount(P[good, 2], minlength=len(PERSONS))
    valid = np.flatnonzero(np.all([cnts[n] > 0 for n in PL], 0))
    M = {n: sums[n][valid] / cnts[n][valid] for n in PL}

    def lang_index(sel):
        den = (M["ddiff"][sel] - M["d0"][sel]).mean()
        return (M["dlang"][sel] - M["dsess"][sel]).mean() / den, (M["dsess"][sel] - M["d0"][sel]).mean() / den

    L, S = lang_index(np.arange(len(valid)))
    boot = np.array([lang_index(lrng.integers(0, len(valid), len(valid))) for _ in range(N_BOOT)])
    row = {"encoder": key, "n_persons": int(len(valid)), **{n: float(M[n].mean()) for n in PL},
           "L": float(L), "L_lo": float(np.percentile(boot[:, 0], 2.5)), "L_hi": float(np.percentile(boot[:, 0], 97.5)),
           "S": float(S), "S_lo": float(np.percentile(boot[:, 1], 2.5)), "S_hi": float(np.percentile(boot[:, 1], 97.5))}
    LANG.append(row)
    print(f"  {key}: L {L:.3f} [{row['L_lo']:.3f}, {row['L_hi']:.3f}], S {S:.3f} | d0 {row['d0']:.3f}, phiên {row['dsess']:.3f}, "
          f"ngữ {row['dlang']:.3f}, khác {row['ddiff']:.3f} ({len(valid)} người)", flush=True)
language = pd.DataFrame(LANG, columns=["encoder", "n_persons", "d0", "dsess", "dlang", "ddiff", "L", "L_lo", "L_hi", "S", "S_lo", "S_hi"])
language.to_csv(OUT / "k2_language.csv", index=False)

# %% [markdown]
# ## Cell 6. Bộ khớp tuyến tính, chế độ A
#
# Bộ khớp như notebook 33: tương quan chính tắc có điều chuẩn, học trên hàng ghép của người phụ đang học. Có hai tập hàng học:
#
# - tập "13" (đủ 13 khối của notebook 33): dùng cho mọi lượt không có khối SpeechBrain;
# - tập "15" (đủ thêm hai khối SpeechBrain): dùng cho mọi lượt có khối đó, kể cả J9 làm đối chứng ghép cặp.
#
# Các lượt:
#
# - J9;
# - bỏ từng khối của J9;
# - một thầy với cả miền kia (thầy mặt với 6 khối giọng J9, thầy giọng với 3 khối mặt J9);
# - lưới cặp đơn khối 5 × 10;
# - J9 cộng từng khối SpeechBrain.
#
# Mọi lượt ghi EER từng ô, OOF4, HARD4, HARDSRC; lượt có đối chứng ghi thêm Δ OOF4 và khoảng tin cậy bootstrap theo người mặt.

# %%
print("[cell] 6. bộ khớp tuyến tính, chế độ A", flush=True)
F9, V9 = [f"face:{n}" for n in LPCA_FACE], [f"voice:{n}" for n in LPCA_VOICE]
FACE_KEYS = [f"face:{n}" for n in FACE_ALL if f"face:{n}" in FEAT]
VOICE_KEYS = [f"voice:{n}" for n in VOICE_ALL if f"voice:{n}" in FEAT]
SB_KEYS = [f"voice:{n}" for n in SB_NAMES if f"voice:{n}" in FEAT and "aux" in FEAT[f"voice:{n}"]]
LA = Layout(FACE_KEYS, VOICE_KEYS + SB_KEYS)
AF, AV = LA.matrices("aux")
LF, LV = LA.matrices("lab")
AF_OK = {k: FEAT[k]["aux_ok"] for k in LA.fkeys}
AV_OK = {k: FEAT[k]["aux_ok"] for k in LA.vkeys}
LF_OK = {k: FEAT[k]["ok"] for k in LA.fkeys}
LV_OK = {k: FEAT[k]["ok"] for k in LA.vkeys}
ra = rows_aux[~rows_aux["held"]]
fiA, viA = ra["fi"].to_numpy(), ra["vi"].to_numpy()
pidA = AUX_PIDX["voice"][viA].astype(np.int64)
keep13 = np.all([AF_OK[k][fiA] for k in FACE_KEYS], 0) & np.all([AV_OK[k][viA] for k in VOICE_KEYS], 0)
KEEP_A = {"13": keep13, "15": keep13 & np.all([AV_OK[k][viA] for k in SB_KEYS], 0)}
SUMS_A = {p: cov_sums(AF, AV, fiA[m], viA[m]) for p, m in KEEP_A.items()}
COV_A = {p: cov_from_sums(*s) for p, s in SUMS_A.items()}
print(f"  hàng học: tập 13 {int(KEEP_A['13'].sum())}, tập 15 {int(KEEP_A['15'].sum())} / {len(fiA)} [{time.time() - T0:.0f} s]", flush=True)

RUNS, SC = [], {}


def record(matcher, regime, name, score, base=None, extra=None):
    row = {"matcher": matcher, "regime": regime, "run": name, **cell_eers(score), "HARDSRC": subset_eer(score, HARDSRC_IDX)}
    if base is not None:
        lo, hi = delta_ci(score, base)
        row.update(delta=oof4(score) - oof4(base), ci_lo=lo, ci_hi=hi)
    row.update(extra or {})
    RUNS.append(row)
    SC[(matcher, regime, name)] = score
    return row


def pool_of(vsel):
    return "15" if any(v in SB_KEYS for v in vsel) else "13"


def lin_A(fsel, vsel, pool=None):
    C, mean = COV_A[pool or pool_of(vsel)]
    m = fit_cca(C, mean, LA, fsel, vsel)
    return m, pair_scores(m, LF, LV, LF_OK, LV_OK, TF, TV)


TEACH_F = FACE_KEYS[:2] if SMOKE else FACE_KEYS
TEACH_V = (VOICE_KEYS[:2] if SMOKE else VOICE_KEYS) + SB_KEYS
record("thuộc tính", "-", "chỉ thuộc tính", attr_score)
mJ9, sJ9 = lin_A(F9, V9)
record("tuyến tính", "A", "J9", sJ9, extra={"kind": "J9"})
for k in F9 + V9:
    _, s = lin_A([x for x in F9 if x != k], [x for x in V9 if x != k])
    record("tuyến tính", "A", f"bỏ {k}", s, base=sJ9, extra={"kind": "lobo", "block": k})
for f in TEACH_F:
    _, s = lin_A([f], V9)
    record("tuyến tính", "A", f"thầy {f} + giọng J9", s, extra={"kind": "teacher", "block": f})
for v in TEACH_V:
    _, s = lin_A(F9, [v])
    record("tuyến tính", "A", f"thầy {v} + mặt J9", s, extra={"kind": "teacher", "block": v})
for f in TEACH_F:
    for v in TEACH_V:
        _, s = lin_A([f], [v])
        record("tuyến tính", "A", f"cặp {f} | {v}", s, extra={"kind": "pair", "face": f, "voice": v})
_, sJ9_15 = lin_A(F9, V9, "15")
record("tuyến tính", "A", "J9 (tập 15)", sJ9_15, extra={"kind": "J9_15"})
for v in SB_KEYS:
    _, s = lin_A(F9, V9 + [v])
    record("tuyến tính", "A", f"J9 + {v}", s, base=sJ9_15, extra={"kind": "add_sb", "block": v})
lin = pd.DataFrame(RUNS)
print(lin[lin["kind"].isin(["J9", "lobo", "J9_15", "add_sb"])][["run", "OOF4", "g/v4_en", "g/en_ext", "HARD4", "HARDSRC", "delta", "ci_lo", "ci_hi"]]
      .round(2).to_string(index=False), f"\n[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 7. K3: bộ khớp phi tuyến hai tháp, chế độ A
#
# Mỗi miền một tháp:
#
# - đầu vào là các khối 128 chiều nối nhau, đưa về tâm theo người phụ, nhân √128 để mỗi cột có phương sai trung bình 1;
# - tuyến tính 512, GELU, dropout 0.1, tuyến tính 128, chuẩn hoá độ dài.
#
# Cách học (công thức cố định, không chỉnh tham số):
#
# - InfoNCE đối xứng, nhiệt độ học được (khởi đầu 0.07);
# - lô 1 024 hàng lấy đều trong tập hàng học (như ma trận hiệp phương sai của bộ khớp tuyến tính); ô logit của hai hàng cùng người, ngoài đường chéo, bị che;
# - AdamW, tốc độ học 1e-3, suy giảm trọng số 1e-4, 3 000 bước.
#
# Điểm của một cặp thử là cosin giữa hai đầu ra. Các lượt như Cell 6, cộng số seed:
#
# - J9: 3 seed;
# - bỏ từng khối: 2 seed, so với trung bình hai seed đầu của J9;
# - một thầy với cả miền kia, lưới cặp: 1 seed;
# - J9 cộng khối SpeechBrain: 3 seed, ghép cặp theo seed với J9 trên tập 15.
#
# Lượt nhiều seed ghi cả từng seed và điểm trung bình các seed.

# %%
print("[cell] 7. K3: bộ khớp phi tuyến hai tháp, chế độ A", flush=True)
AUX_MU = {k: np.nanmean(np.where(FEAT[k]["aux_ok"][:, None], FEAT[k]["aux"], np.nan), 0) for k in LA.fkeys + LA.vkeys}


def block_tensor(key, part):
    X = FEAT[key][part]
    ok = FEAT[key]["aux_ok"] if part == "aux" else FEAT[key]["ok"]
    T = np.where(ok[:, None], (np.nan_to_num(X) - AUX_MU[key]) * math.sqrt(X.shape[1]), 0).astype(np.float32)
    return torch.from_numpy(T).to(DEVICE)


GPU_AUX = {k: block_tensor(k, "aux") for k in LA.fkeys + LA.vkeys}
GPU_LAB = {k: block_tensor(k, "lab") for k in LA.fkeys + LA.vkeys}


def cat(keys, store):
    return torch.cat([store[k] for k in keys], 1)


def item_ok(keys, part):
    return np.all([FEAT[k]["aux_ok"] if part == "aux" else FEAT[k]["ok"] for k in keys], 0)


class Tower(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, MLP_HIDDEN), nn.GELU(), nn.Dropout(MLP_DROPOUT), nn.Linear(MLP_HIDDEN, MLP_OUT))

    def forward(self, x):
        return Fnn.normalize(self.net(x), dim=1)


def fit_towers(Xf, Xv, fi, vi, pid, seed, steps=None):
    steps = steps or MLP_STEPS
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE.type)
    gen.manual_seed(seed)
    tf, tv = Tower(Xf.shape[1]).to(DEVICE), Tower(Xv.shape[1]).to(DEVICE)
    scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=DEVICE))
    opt = torch.optim.AdamW([*tf.parameters(), *tv.parameters(), scale], lr=MLP_LR, weight_decay=1e-4)
    fi_t, vi_t, pid_t = (torch.as_tensor(np.asarray(a), device=DEVICE) for a in (fi, vi, pid))
    n = len(fi)
    bs = min(MLP_BATCH, n)
    eye = torch.eye(bs, dtype=torch.bool, device=DEVICE)
    target = torch.arange(bs, device=DEVICE)
    tf.train()
    tv.train()
    for _ in range(steps):
        b = torch.randint(0, n, (bs,), generator=gen, device=DEVICE)
        zf, zv = tf(Xf[fi_t[b]]), tv(Xv[vi_t[b]])
        p = pid_t[b]
        logits = (scale.exp().clamp(max=100.0) * zf @ zv.T).masked_fill((p[:, None] == p[None, :]) & ~eye, float("-inf"))
        loss = 0.5 * (Fnn.cross_entropy(logits, target) + Fnn.cross_entropy(logits.T, target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    tf.eval()
    tv.eval()
    return tf, tv


@torch.no_grad()
def embed_items(tower, X):
    return torch.cat([tower(X[s:s + 16384]) for s in range(0, len(X), 16384)])


def tower_scores(tf, tv, Lf, Lv, okf, okv, rows=None, want_emb=False):
    ef, ev = embed_items(tf, Lf), embed_items(tv, Lv)
    rows = np.arange(len(TF)) if rows is None else rows
    s = np.full(len(TF), np.nan)
    a = torch.as_tensor(TF[rows], device=DEVICE)
    b = torch.as_tensor(TV[rows], device=DEVICE)
    s[rows] = (ef[a] * ev[b]).sum(1).double().cpu().numpy()
    bad = rows[~(okf[TF[rows]] & okv[TV[rows]])]
    s[bad] = np.nan
    return (s, ef.cpu().numpy(), ev.cpu().numpy()) if want_emb else s


def nl_A(fsel, vsel, seed, pool=None, want_emb=False):
    keep = KEEP_A[pool or pool_of(vsel)]
    tf, tv = fit_towers(cat(fsel, GPU_AUX), cat(vsel, GPU_AUX), fiA[keep], viA[keep], pidA[keep], seed)
    return tower_scores(tf, tv, cat(fsel, GPU_LAB), cat(vsel, GPU_LAB), item_ok(fsel, "lab"), item_ok(vsel, "lab"), want_emb=want_emb)


def nl_runs(name, fsel, vsel, seeds, base=None, extra=None, pool=None):
    scores = {}
    for sd in seeds:
        scores[sd] = nl_A(fsel, vsel, sd, pool)
        if len(seeds) > 1:
            record("phi tuyến", "A", f"{name} | seed {sd}", scores[sd], extra={**(extra or {}), "seed": sd, "per_seed": True})
    avg = np.mean([scores[sd] for sd in seeds], 0)
    record("phi tuyến", "A", name, avg, base=base, extra={**(extra or {}), "seed": "mean" if len(seeds) > 1 else seeds[0]})
    return avg, scores


t7 = time.time()
J9_SEEDS = list(range(N_SEEDS_J9))
EMB = {}
s0, ef0, ev0 = nl_A(F9, V9, 0, want_emb=True)
EMB["phi tuyến"] = (ef0, ev0, item_ok(F9, "lab"), item_ok(V9, "lab"))
sJ9n = {0: s0}
for sd in J9_SEEDS[1:]:
    sJ9n[sd] = nl_A(F9, V9, sd)
for sd in J9_SEEDS:
    record("phi tuyến", "A", f"J9 | seed {sd}", sJ9n[sd], extra={"kind": "J9", "seed": sd, "per_seed": True})
sJ9n_avg = np.mean([sJ9n[sd] for sd in J9_SEEDS], 0)
record("phi tuyến", "A", "J9", sJ9n_avg, extra={"kind": "J9", "seed": "mean"})
LOBO_SEEDS = list(range(N_SEEDS_LOBO))
sJ9n_lobo = np.mean([sJ9n[sd] for sd in LOBO_SEEDS], 0)
print(f"  J9 phi tuyến: OOF4 theo seed {[round(oof4(sJ9n[sd]), 2) for sd in J9_SEEDS]}, trung bình điểm {oof4(sJ9n_avg):.2f} "
      f"[{time.time() - t7:.0f} s]", flush=True)
for k in F9 + V9:
    nl_runs(f"bỏ {k}", [x for x in F9 if x != k], [x for x in V9 if x != k], LOBO_SEEDS, base=sJ9n_lobo,
            extra={"kind": "lobo", "block": k})
print(f"  xong bỏ từng khối [{time.time() - t7:.0f} s]", flush=True)
for f in TEACH_F:
    nl_runs(f"thầy {f} + giọng J9", [f], V9, [0], extra={"kind": "teacher", "block": f})
for v in TEACH_V:
    nl_runs(f"thầy {v} + mặt J9", F9, [v], [0], extra={"kind": "teacher", "block": v})
print(f"  xong một thầy với cả miền kia [{time.time() - t7:.0f} s]", flush=True)
for f in TEACH_F:
    for v in TEACH_V:
        nl_runs(f"cặp {f} | {v}", [f], [v], [0], extra={"kind": "pair", "face": f, "voice": v})
print(f"  xong lưới cặp [{time.time() - t7:.0f} s]", flush=True)
sJ9n15, _ = nl_runs("J9 (tập 15)", F9, V9, J9_SEEDS, extra={"kind": "J9_15"}, pool="15")
for v in SB_KEYS:
    nl_runs(f"J9 + {v}", F9, V9 + [v], J9_SEEDS, base=sJ9n15, extra={"kind": "add_sb", "block": v})
print(f"  xong khối SpeechBrain [{time.time() - t7:.0f} s, tổng {time.time() - T0:.0f} s]", flush=True)
runs_now = pd.DataFrame(RUNS)
show = runs_now[(runs_now["matcher"] == "phi tuyến") & runs_now["kind"].isin(["J9", "lobo", "J9_15", "add_sb"]) & (runs_now.get("per_seed") != True)]
print(show[["run", "OOF4", "g/v4_en", "g/en_ext", "HARD4", "HARDSRC", "delta", "ci_lo", "ci_hi"]].round(2).to_string(index=False), flush=True)

# %% [markdown]
# ## Cell 8. K1: danh tính ngoài giới, tuổi và nguồn
#
# - **(a) Định danh trong tầng** (thước đo chính của luật R1).
#   - Mỗi người có nhãn có một vector trung bình mặt và một vector trung bình giọng (chỉ giọng tiếng Anh), nhúng bằng J9 chế độ A. Người có nhãn chưa từng được học ở chế độ này.
#   - Với người p, ứng viên là người q ≠ p cùng giới, cùng nguồn, chênh tuổi ước từ mặt dưới 5 năm.
#   - AUC_p là tỉ lệ ứng viên có điểm thấp hơn điểm của chính p (hoà tính một nửa), trung bình hai chiều (mặt tìm giọng, giọng tìm mặt), rồi trung bình theo người.
#   - Khoảng tin cậy: bootstrap theo người.
#   - Phân phối ngẫu nhiên: hoán vị giọng trong từng tầng giới × nguồn × nhóm tuổi 5 năm.
#   - Hai biến thể để so: bỏ ràng buộc nguồn; không ràng buộc.
# - **(b) Tập khó cùng nguồn**: bảng HARDSRC ở Cell 6 và 7.
# - **(c) Tương quan chính tắc mức người** như Cell 7 của notebook 33 (học trên vector trung bình của người phụ, đo trên người có nhãn so với hoán vị), với ba cách trừ:
#   - không trừ;
#   - trừ giới và tuổi (như notebook 33: hệ số học trên người phụ, áp cho cả hai tập);
#   - trừ giới và tuổi như trên, rồi đưa về tâm trong từng nguồn của mỗi tập (VoxCeleb2 / VoxBlink ở người phụ; bản 4 / MAV-Celeb bản 1 / bản 2 ở người có nhãn).

# %%
print("[cell] 8. K1: danh tính ngoài giới, tuổi và nguồn", flush=True)
krng = np.random.default_rng(SEED + 9)
a_lin, b_lin = cca_embed(mJ9, LF, LV, np.arange(len(LF)), np.arange(len(LV)))
EMB["tuyến tính"] = (a_lin, b_lin, item_ok(F9, "lab"), item_ok(V9, "lab"))
AGE_BIN = np.floor(FACE_AGE_P / 5.0)


def person_centroids(ef, ev, okf, okv):
    cf = renorm(group_mean(ef, okf, PIDX["face"], len(PERSONS))[0])
    cv = renorm(group_mean(ev[:N_EN], okv[:N_EN], PIDX["voice"][:N_EN], len(PERSONS))[0])
    return cf, cv


def strat_auc(S, rule, valid_p):
    per = np.full((2, len(PERSONS)), np.nan)
    for d, M in enumerate((S, S.T)):
        for p in valid_p:
            c = valid_p[valid_p != p]
            if rule != "all":
                c = c[(P_MALE[c] == P_MALE[p]) & (np.abs(FACE_AGE_P[c] - FACE_AGE_P[p]) < AGE_GAP)]
            if rule == "src":
                c = c[P_SOURCE[c] == P_SOURCE[p]]
            if len(c):
                per[d, p] = np.mean((M[p, c] < M[p, p]) + 0.5 * (M[p, c] == M[p, p]))
    return np.nanmean(per, 0)


def n_candidates(rule, valid_p):
    out = []
    for p in valid_p:
        c = valid_p[valid_p != p]
        if rule != "all":
            c = c[(P_MALE[c] == P_MALE[p]) & (np.abs(FACE_AGE_P[c] - FACE_AGE_P[p]) < AGE_GAP)]
        if rule == "src":
            c = c[P_SOURCE[c] == P_SOURCE[p]]
        out.append(len(c))
    return np.array(out)


ID_ROWS = []
for matcher, (ef, ev, okf, okv) in EMB.items():
    cf, cv = person_centroids(ef, ev, okf, okv)
    valid_p = np.flatnonzero(np.isfinite(cf).all(1) & np.isfinite(cv).all(1) & np.isfinite(FACE_AGE_P))
    S = cf @ cv.T
    strata = {}
    for p in valid_p:
        strata.setdefault((bool(P_MALE[p]), P_SOURCE[p], AGE_BIN[p]), []).append(p)
    for rule in ("src", "age", "all"):
        per = strat_auc(S, rule, valid_p)
        have = np.flatnonzero(np.isfinite(per))
        boot = np.array([np.mean(per[krng.choice(have, len(have))]) for _ in range(N_BOOT)])
        row = {"matcher": matcher, "rule": rule, "auc": float(np.mean(per[have])), "ci_lo": float(np.percentile(boot, 2.5)),
               "ci_hi": float(np.percentile(boot, 97.5)), "n_persons": int(len(have)),
               "mean_candidates": float(n_candidates(rule, valid_p).mean())}
        if rule == "src":
            null = []
            for _ in range(N_PERM):
                pi = np.arange(len(PERSONS))
                for members in strata.values():
                    m = np.array(members)
                    pi[m] = krng.permutation(m)
                null.append(np.nanmean(strat_auc(S[:, pi], rule, valid_p)))
            null = np.array(null)
            row.update(null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)),
                       p_perm=float((np.sum(null >= row["auc"]) + 1) / (len(null) + 1)))
        ID_ROWS.append(row)
        print(f"  {matcher}, ràng buộc {rule}: AUC {row['auc']:.3f} [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}], "
              f"{row['n_persons']} người, trung bình {row['mean_candidates']:.1f} ứng viên" +
              (f", ngẫu nhiên {row['null_mean']:.3f} (p95 {row['null_p95']:.3f}, p {row['p_perm']:.3f})" if rule == "src" else ""), flush=True)
identity = pd.DataFrame(ID_ROWS)
identity.to_csv(OUT / "k1_identity.csv", index=False)

AUX_SRC = np.array([str(p).split("|")[0] for p in aux_persons])
all13 = FACE_KEYS + VOICE_KEYS
AUX_CENT = {k: group_mean(FEAT[k]["aux"], FEAT[k]["aux_ok"], AUX_PIDX[k.split(":")[0]], len(aux_persons))[0] for k in all13}
LAB_CENT = {k: group_mean(FEAT[k]["lab"][:N_LAB[k.split(":")[0]]], FEAT[k]["ok"][:N_LAB[k.split(":")[0]]],
                          PIDX[k.split(":")[0]][:N_LAB[k.split(":")[0]]], len(PERSONS))[0] for k in all13}
aux_valid = np.all([np.isfinite(AUX_CENT[k]).all(1) for k in all13], 0) & AUX_HAS_GENDER & np.isfinite(AUX_AGE_P)
learn_p = np.flatnonzero(aux_valid & ~AUX_HELD)
lab_valid = np.all([np.isfinite(LAB_CENT[k]).all(1) for k in all13], 0) & np.isfinite(FACE_AGE_P)


def design(male, age):
    a = (age - 35.0) / 10.0
    return np.c_[np.ones(len(a)), male.astype(float), a, male * a]


def demean_by(X, groups):
    X = X.copy()
    for g in np.unique(groups):
        X[groups == g] -= X[groups == g].mean(0)
    return X


def centroid_cca(fkeys, vkeys, mode, rng):
    Xa = np.hstack([AUX_CENT[k][learn_p] for k in fkeys])
    Ya = np.hstack([AUX_CENT[k][learn_p] for k in vkeys])
    Xl = np.hstack([LAB_CENT[k][lab_valid] for k in fkeys])
    Yl = np.hstack([LAB_CENT[k][lab_valid] for k in vkeys])
    if mode != "none":                  # như notebook 33: hệ số giới và tuổi học trên người phụ, áp cho cả hai tập
        Da, Dl = design(AUX_MALE[learn_p], AUX_AGE_P[learn_p]), design(P_MALE[lab_valid], FACE_AGE_P[lab_valid])
        Bx, By = np.linalg.lstsq(Da, Xa, rcond=None)[0], np.linalg.lstsq(Da, Ya, rcond=None)[0]
        Xa, Ya, Xl, Yl = Xa - Da @ Bx, Ya - Da @ By, Xl - Dl @ Bx, Yl - Dl @ By
    if mode == "gender_age_source":     # thêm: đưa về tâm trong từng nguồn của mỗi tập
        Xa, Ya = demean_by(Xa, AUX_SRC[learn_p]), demean_by(Ya, AUX_SRC[learn_p])
        Xl, Yl = demean_by(Xl, P_SOURCE[lab_valid]), demean_by(Yl, P_SOURCE[lab_valid])
    Zc = np.hstack([Xa, Ya]).astype(np.float64)
    m = cca_from_cov(np.cov(Zc, rowvar=False), Zc.mean(0), np.arange(Xa.shape[1]), Xa.shape[1] + np.arange(Ya.shape[1]))
    a = (Xl - m["mx"]) @ m["A"]
    b = (Yl - m["my"]) @ m["B"]
    a = (a - a.mean(0)) / (a.std(0) + 1e-9)
    b = (b - b.mean(0)) / (b.std(0) + 1e-9)
    r = (a * b).mean(0)
    null = np.array([(a * b[rng.permutation(len(b))]).mean(0) for _ in range(N_PERM)])
    thr = np.percentile(null, 95, axis=0)
    return {"n_sig": int((r > thr).sum()), "shared": float((r ** 2).sum()), "shared_null": float((null ** 2).sum(1).mean()),
            "held_r1": float(r[0]), "held_r_top5": float(np.mean(r[:5]))}


CCA_ROWS = []
for set_name, (fks, vks) in {"LPCA": (F9, V9), "ALL13": (FACE_KEYS, VOICE_KEYS)}.items():
    for mode in ("none", "gender_age", "gender_age_source"):
        res = centroid_cca(fks, vks, mode, krng)
        CCA_ROWS.append({"set": set_name, "mode": mode, **res, "excess_shared": res["shared"] - res["shared_null"]})
k1_cca = pd.DataFrame(CCA_ROWS)
k1_cca.to_csv(OUT / "k1_cca.csv", index=False)
print(k1_cca.round(3).to_string(index=False), f"\n[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 9. Chế độ B và C với hai bộ khớp
#
# J9 học trên người có nhãn (B) hoặc người phụ cộng người có nhãn (C), chéo theo fold của notebook 09: mỗi fold học trên các fold khác, chấm cặp thử của fold đó.
#
# - Bộ khớp tuyến tính: cộng tổng hiệp phương sai, như Cell 9 của notebook 33.
# - Bộ khớp phi tuyến: cùng công thức như Cell 7, 1 seed; thêm B với 500 bước để thấy mức học quá khớp.
# - Ở C, hàng của người phụ và người có nhãn được lấy đều theo hàng; mã người của người có nhãn được dời để không trùng mã người phụ.

# %%
print("[cell] 9. chế độ B và C với hai bộ khớp", flush=True)
fiB, viB, foldB = rows_lab["fi"].to_numpy(), rows_lab["vi"].to_numpy(), rows_lab["fold"].to_numpy()
pidB = PIDX["voice"][viB].astype(np.int64) + len(aux_persons)
keepB = item_ok(F9, "lab")[fiB] & item_ok(V9, "lab")[viB]
FOLDS = sorted(np.unique(foldB))
SUMS_B = {g: cov_sums(LF, LV, fiB[keepB & (foldB == g)], viB[keepB & (foldB == g)]) for g in FOLDS}
print(f"  hàng có nhãn đủ chín khối: {int(keepB.sum())}/{len(keepB)}", flush=True)


def lin_BC(with_aux):
    s = np.full(len(TF), np.nan)
    for g in FOLDS:
        n = sum(SUMS_B[f][0] for f in FOLDS if f != g)
        S_ = sum(SUMS_B[f][1] for f in FOLDS if f != g)
        Q = sum(SUMS_B[f][2] for f in FOLDS if f != g)
        if with_aux:
            n, S_, Q = n + SUMS_A["13"][0], S_ + SUMS_A["13"][1], Q + SUMS_A["13"][2]
        C, mean = cov_from_sums(n, S_, Q)
        m = fit_cca(C, mean, LA, F9, V9)
        te = np.flatnonzero(T_FOLD == g)
        s[te] = pair_scores(m, LF, LV, LF_OK, LV_OK, TF[te], TV[te])
    return s


def nl_BC(with_aux, steps=None, seed=0):
    s = np.full(len(TF), np.nan)
    Lf, Lv = cat(F9, GPU_LAB), cat(V9, GPU_LAB)
    okf, okv = item_ok(F9, "lab"), item_ok(V9, "lab")
    if with_aux:
        Af, Av = cat(F9, GPU_AUX), cat(V9, GPU_AUX)
        Xf, Xv, off_f, off_v = torch.cat([Af, Lf]), torch.cat([Av, Lv]), len(Af), len(Av)
        del Af, Av
    else:
        Xf, Xv, off_f, off_v = Lf, Lv, 0, 0
    for g in FOLDS:
        tr = keepB & (foldB != g)
        fi, vi, pid = fiB[tr] + off_f, viB[tr] + off_v, pidB[tr]
        if with_aux:
            k = KEEP_A["13"]
            fi, vi, pid = np.r_[fiA[k], fi], np.r_[viA[k], vi], np.r_[pidA[k], pid]
        tf, tv = fit_towers(Xf, Xv, fi, vi, pid, seed, steps)
        te = np.flatnonzero(T_FOLD == g)
        s[te] = tower_scores(tf, tv, Lf, Lv, okf, okv, rows=te)[te]
    return s


sB_lin, sC_lin = lin_BC(False), lin_BC(True)
record("tuyến tính", "B", "J9", sB_lin, base=sJ9, extra={"kind": "regime"})
record("tuyến tính", "C", "J9", sC_lin, base=sJ9, extra={"kind": "regime"})
record("phi tuyến", "B", "J9", nl_BC(False), base=sJ9n[0], extra={"kind": "regime"})
record("phi tuyến", "B", "J9, 500 bước", nl_BC(False, steps=max(MLP_STEPS // 6, 5)), base=sJ9n[0], extra={"kind": "regime"})
record("phi tuyến", "C", "J9", nl_BC(True), base=sJ9n[0], extra={"kind": "regime"})
runs_now = pd.DataFrame(RUNS)
print(runs_now[runs_now["kind"] == "regime"][["matcher", "regime", "run", "OOF4", "g/v4_en", "g/en_ext", "HARDSRC", "delta", "ci_lo", "ci_hi"]]
      .round(2).to_string(index=False), f"\n[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 10. Đọc theo luật ghi trước và lưu
#
# Mỗi luật R1–R4 và dự đoán P1–P8 của `Experiment/FEATATLAS-02/README.md` được tính tự động từ các bảng trên, rồi ghi vào `summary.json` cùng `runs.csv`.

# %%
print("[cell] 10. đọc theo luật ghi trước và lưu", flush=True)
runs = pd.DataFrame(RUNS)
runs.to_csv(OUT / "runs.csv", index=False)


def get(matcher, regime, name, col="OOF4"):
    r = runs[(runs["matcher"] == matcher) & (runs["regime"] == regime) & (runs["run"] == name)]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def spearman_of(kind, key_cols, value):
    a = runs[(runs["matcher"] == "tuyến tính") & (runs["kind"] == kind)].set_index(key_cols)[value]
    b = runs[(runs["matcher"] == "phi tuyến") & (runs["kind"] == kind) & (runs.get("per_seed") != True)].set_index(key_cols)[value]
    both = a.index.intersection(b.index)
    return float(spearmanr(a[both], b[both]).correlation) if len(both) > 2 else float("nan"), int(len(both))


rho_lobo, n_lobo = spearman_of("lobo", ["block"], "delta")
rho_pair, n_pair = spearman_of("pair", ["face", "voice"], "OOF4")
rho_teach, n_teach = spearman_of("teacher", ["block"], "OOF4")
nl_lobo = runs[(runs["matcher"] == "phi tuyến") & (runs["kind"] == "lobo") & (runs.get("per_seed") != True)].set_index("block")["delta"]
lin_lobo = runs[(runs["matcher"] == "tuyến tính") & (runs["kind"] == "lobo")].set_index("block")["delta"]
abl = pd.Series(ABL_H6)
rho_abl_nl = float(spearmanr(nl_lobo[abl.index], abl).correlation)
rho_abl_lin = float(spearmanr(lin_lobo[abl.index], abl).correlation)

id_src = identity[(identity["matcher"] == "tuyến tính") & (identity["rule"] == "src")].iloc[0]
id_age = identity[(identity["matcher"] == "tuyến tính") & (identity["rule"] == "age")].iloc[0]
cca_lp = k1_cca[k1_cca["set"] == "LPCA"].set_index("mode")["excess_shared"]
speak_lang = language[language["encoder"].str.split(":").str[1].isin(SPEAKER)]
whisper_L = language.loc[language["encoder"] == "voice:whisper", "L"]
teach_v = language[language["encoder"].isin(["voice:sam", "voice:ecapa1024", "voice:r221", "voice:rn293"])].set_index("encoder")
pos = lambda e: bool(e in teach_v.index and teach_v.loc[e, "L_lo"] > 0)
r2_majority = (pos("voice:sam") + pos("voice:ecapa1024") + (pos("voice:r221") or pos("voice:rn293"))) >= 2


def sb_row(matcher, name):
    r = runs[(runs["matcher"] == matcher) & (runs["run"] == name)]
    return r.iloc[0] if len(r) else None


sb_lin, sb_nl = sb_row("tuyến tính", "J9 + voice:ecapa_sb6144"), sb_row("phi tuyến", "J9 + voice:ecapa_sb6144")
passes = lambda r: r is not None and r["delta"] <= -0.3 and r["ci_hi"] < 0
r4 = "vào danh sách thầy" if passes(sb_lin) and passes(sb_nl) else ("ứng viên" if passes(sb_lin) or passes(sb_nl) else "bỏ")

J9n = get("phi tuyến", "A", "J9")
dB_nl, dC_nl = get("phi tuyến", "B", "J9") - get("phi tuyến", "A", "J9 | seed 0"), get("phi tuyến", "C", "J9") - get("phi tuyến", "A", "J9 | seed 0")
if not np.isfinite(dB_nl):      # chạy thử với một seed J9: không có dòng theo seed
    dB_nl, dC_nl = get("phi tuyến", "B", "J9") - J9n, get("phi tuyến", "C", "J9") - J9n
summary = {
    "smoke": SMOKE, "sb_extraction": SB_STATS, "seconds": round(time.time() - T0),
    "n_rows_A": {p: int(m.sum()) for p, m in KEEP_A.items()},
    "K1": {"auc_src_linear": float(id_src["auc"]), "ci": [float(id_src["ci_lo"]), float(id_src["ci_hi"])],
           "null_mean": float(id_src["null_mean"]), "p_perm": float(id_src["p_perm"]), "auc_age_linear": float(id_age["auc"]),
           "auc_src_nonlinear": float(identity[(identity["matcher"] == "phi tuyến") & (identity["rule"] == "src")]["auc"].iloc[0]),
           "HARDSRC": {"linear_J9": get("tuyến tính", "A", "J9", "HARDSRC"), "nonlinear_J9": get("phi tuyến", "A", "J9", "HARDSRC"),
                       "attributes": get("thuộc tính", "-", "chỉ thuộc tính", "HARDSRC")},
           "cca_LPCA_excess": cca_lp.to_dict()},
    "K2": language.set_index("encoder")[["L", "L_lo", "L_hi", "S"]].round(4).to_dict("index"),
    "K3": {"J9_nonlinear_OOF4_mean_score": J9n,
           "J9_nonlinear_OOF4_per_seed": [get("phi tuyến", "A", f"J9 | seed {sd}") for sd in J9_SEEDS],
           "J9_linear_OOF4": get("tuyến tính", "A", "J9"),
           "spearman_lobo": [rho_lobo, n_lobo], "spearman_pairs": [rho_pair, n_pair], "spearman_teacher": [rho_teach, n_teach],
           "spearman_lobo_vs_ABL01": {"nonlinear": rho_abl_nl, "linear": rho_abl_lin},
           "B_minus_A_nonlinear": dB_nl, "C_minus_A_nonlinear": dC_nl,
           "B_minus_A_linear": get("tuyến tính", "B", "J9") - get("tuyến tính", "A", "J9"),
           "C_minus_A_linear": get("tuyến tính", "C", "J9") - get("tuyến tính", "A", "J9")},
    "K4": {name: {m: (None if r is None else {"delta": float(r["delta"]), "ci": [float(r["ci_lo"]), float(r["ci_hi"])]})
                  for m, r in (("linear", sb_row("tuyến tính", f"J9 + voice:{name}")), ("nonlinear", sb_row("phi tuyến", f"J9 + voice:{name}")))}
           for name in SB_NAMES},
}
summary["rules"] = {
    "R1_identity_beyond_groups": bool(id_src["auc"] >= 0.55 and id_src["ci_lo"] > 0.5),
    "R2_language_objective_needed": bool(r2_majority),
    "R2_whisper_L_ge_0.5": bool(len(whisper_L) and float(whisper_L.iloc[0]) >= 0.5),
    "R3_teacher_list_stands": bool(rho_lobo >= 0.6 and rho_pair >= 0.6),
    "R4_ecapa_sb6144": r4,
}
L_sp = speak_lang["L"]
summary["predictions"] = {
    "P1_auc_0.60_0.65_ci_excl_0.5": bool(0.60 <= id_src["auc"] <= 0.65 and id_src["ci_lo"] > 0.5),
    "P1b_no_source_higher_by_0.01_0.04": bool(0.01 <= id_age["auc"] - id_src["auc"] <= 0.04),
    "P2_hardsrc_linear_43_46_attr_48_52": bool(43 <= summary["K1"]["HARDSRC"]["linear_J9"] <= 46 and 48 <= summary["K1"]["HARDSRC"]["attributes"] <= 52),
    "P3_source_drop_le_30pct_and_ge_9": bool(cca_lp.get("gender_age_source", np.nan) >= max(9.0, 0.7 * cca_lp.get("gender_age", np.nan))),
    "P4_speakers_L_0.1_0.3_whisper_ge_0.5": bool(len(L_sp) and L_sp.between(0.1, 0.3).all() and (speak_lang["L_lo"] > 0).all()
                                                 and len(whisper_L) and float(whisper_L.iloc[0]) >= 0.5),
    "P5_nonlinear_J9_25_27": bool(25 <= J9n <= 27),
    "P6_spearman_pairs_ge_0.7_lobo_0.5_0.8": bool(rho_pair >= 0.7 and 0.5 <= rho_lobo <= 0.8),
    "P7_B_worse_3_C_better_0.5_2": bool(dB_nl > 3 and -2 <= dC_nl <= -0.5),
    "P8_sb6144_linear_minus0.5_0_ci_incl_0_nl_same_sign": bool(sb_lin is not None and -0.5 <= sb_lin["delta"] <= 0 and sb_lin["ci_lo"] <= 0 <= sb_lin["ci_hi"]
                                                               and sb_nl is not None and np.sign(sb_nl["delta"]) == np.sign(sb_lin["delta"])),
}
json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(summary, ensure_ascii=False, indent=1, default=float), flush=True)
print("xong:", sorted(p.name for p in OUT.iterdir()), f"[{time.time() - T0:.0f} s]", flush=True)
