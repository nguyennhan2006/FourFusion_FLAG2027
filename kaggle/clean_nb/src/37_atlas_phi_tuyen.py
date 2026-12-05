# %% [markdown]
# # 37. ATLAS-03: thứ tự bỏ khối với bộ khớp phi tuyến đã chỉnh
#
# Notebook đo theo luật ghi trước ở `Experiment/ATLAS-03/README.md` (28/11). Notebook 34 (FEATATLAS-02) cho thấy thứ tự bỏ khối của mạng hai tháp không khớp thứ tự tuyến tính; tháp chạy công thức cố định, ít seed. Ở đây:
#
# - bước 1: chọn dropout, weight decay và số bước của tháp trên cặp thử của người phụ giữ ra (không nhìn người có nhãn);
# - bước 2: bỏ từng khối của J10 (chín khối LPCA cộng `sam100p`), mỗi lượt 5 seed, so với bộ khớp tuyến tính và bảng bỏ khối của hệ (ABL-01).
#
# Phần đầu (cấu hình, bảng mục, cặp thử, công cụ, nạp đặc trưng, bộ khớp tuyến tính) chép từ notebook 34, bỏ phần trích SpeechBrain. Không học gì cho hệ; chỉ dùng người train, không dùng dev hay dữ liệu Evaluation.
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`, `flag2027-r01-adapt-p`, `flag2027-r01-hindi-p`, `flag2027-r01-hindifeats-p`, `flag2027-r01-streams-p`. Một GPU T4. Đặt `SMOKE=1` để chạy thử trên CPU.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình giữ nguyên của notebook 33 (danh sách encoder theo độ phủ, chín khối đầu vào của LPCA, số chiều giữ lại khi giảm chiều, số chiều chính tắc, mức điều chuẩn, cỡ các mẫu con) và thêm phần riêng của notebook này: mô hình ECAPA của SpeechBrain, công thức cố định của mạng hai tháp, số seed. Mục (ảnh mặt hoặc file giọng) được chia thành ba bảng: mục của người có nhãn (giọng tiếng Anh trước, giọng Hindi sau), mục của người phụ, và cặp thử OOF của notebook 09. Người phụ được chia cố định theo người như notebook 33: 90 % để học bộ khớp, 10 % giữ ra.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng mục và cặp thử", flush=True)
print("[boot] 37: ATLAS-03, thứ tự bỏ khối với bộ khớp phi tuyến đã chỉnh", flush=True)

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
OUT = WORK / "atlas3_out"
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
SB_NAMES = []                       # notebook 37 không trích SpeechBrain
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
# ## Cell 3. Thư viện học sâu
#
# Chỉ nạp torch và chọn thiết bị; notebook này không trích đặc trưng mới.

# %%
print("[cell] 3. thư viện học sâu", flush=True)
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("thiết bị:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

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
# ## Cell 5. Bộ khớp tuyến tính, chế độ A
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
print("[cell] 5. bộ khớp tuyến tính, chế độ A", flush=True)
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




# %% [markdown]
# ## Cell 6. Bước 1: chọn điều chuẩn của tháp trên người phụ giữ ra
#
# Lưới dropout {0.1, 0.3, 0.5} × weight decay {1e-4, 5e-2} × số bước {1 000, 3 000}, 2 seed mỗi điểm, trên J10. Thước đo: EER trên cặp thử của người phụ giữ ra (dương: mặt và giọng của cùng người ở hai video khác nhau; sai: người giữ ra khác cùng giới khi có nhãn giới).

# %%
print("[cell] 6. bước 1: chọn điều chuẩn của tháp trên người phụ giữ ra", flush=True)
J10F, J10V = list(F9), list(V9) + ["voice:sam100p"]
J10 = J10F + J10V
assert all(k in FEAT and "aux" in FEAT[k] for k in J10), [k for k in J10 if k not in FEAT]
GRID = [(d, w, s) for d in (0.1, 0.3, 0.5) for w in (1e-4, 5e-2) for s in (1000, 3000)]
GRID_SEEDS, LOBO5 = [0, 1], [0, 1, 2, 3, 4]
if SMOKE:
    GRID = [(d, w, s // 50) for d, w, s in GRID]
    GRID_SEEDS, LOBO5 = [0], [0, 1]
AUX_MU = {k: np.nanmean(np.where(FEAT[k]["aux_ok"][:, None], FEAT[k]["aux"], np.nan), 0) for k in J10}


def block_tensor(key, part):
    X = FEAT[key][part]
    ok = FEAT[key]["aux_ok"] if part == "aux" else FEAT[key]["ok"]
    T = np.where(ok[:, None], (np.nan_to_num(X) - AUX_MU[key]) * math.sqrt(X.shape[1]), 0).astype(np.float32)
    return torch.from_numpy(T).to(DEVICE)


GPU_AUX = {k: block_tensor(k, "aux") for k in J10}
GPU_LAB = {k: block_tensor(k, "lab") for k in J10}


def cat(keys, store, rows=None):
    return torch.cat([store[k] if rows is None else store[k][rows] for k in keys], 1)


def item_ok(keys, part):
    return np.all([FEAT[k]["aux_ok"] if part == "aux" else FEAT[k]["ok"] for k in keys], 0)


class Tower(nn.Module):
    def __init__(self, d_in, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, MLP_HIDDEN), nn.GELU(), nn.Dropout(dropout), nn.Linear(MLP_HIDDEN, MLP_OUT))

    def forward(self, x):
        return Fnn.normalize(self.net(x), dim=1)


def fit_towers(fsel, vsel, seed, dropout, wd, steps):
    Xf, Xv = cat(fsel, GPU_AUX), cat(vsel, GPU_AUX)
    keep = KEEP_A["13"]
    fi, vi, pid = fiA[keep], viA[keep], pidA[keep]
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE.type)
    gen.manual_seed(seed)
    tf, tv = Tower(Xf.shape[1], dropout).to(DEVICE), Tower(Xv.shape[1], dropout).to(DEVICE)
    scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=DEVICE))
    opt = torch.optim.AdamW([*tf.parameters(), *tv.parameters(), scale], lr=MLP_LR, weight_decay=wd)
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
def embed(tower, X):
    return torch.cat([tower(X[s:s + 16384]) for s in range(0, len(X), 16384)])


def lab_scores(tf, tv, fsel, vsel):
    ef, ev = embed(tf, cat(fsel, GPU_LAB)), embed(tv, cat(vsel, GPU_LAB))
    s = (ef[torch.as_tensor(TF, device=DEVICE)] * ev[torch.as_tensor(TV, device=DEVICE)]).sum(1).double().cpu().numpy()
    s[~(item_ok(fsel, "lab")[TF] & item_ok(vsel, "lab")[TV])] = np.nan
    return s


# Cặp thử của người phụ giữ ra
hrng = np.random.default_rng(SEED + 37)
okf_aux, okv_aux = item_ok(J10F, "aux"), item_ok(J10V, "aux")
fv, vv = AUX_FACE["video"].astype(str).to_numpy(), AUX_VOICE["video"].astype(str).to_numpy()
FPV37, VPV37 = {}, {}
for i in np.flatnonzero(okf_aux & AUX_HELD[AUX_PIDX["face"]]):
    FPV37.setdefault(int(AUX_PIDX["face"][i]), {}).setdefault(fv[i], []).append(int(i))
for i in np.flatnonzero(okv_aux & AUX_HELD[AUX_PIDX["voice"]]):
    VPV37.setdefault(int(AUX_PIDX["voice"][i]), {}).setdefault(vv[i], []).append(int(i))
hp = np.array([p for p in FPV37 if p in VPV37])
HF, HV, HY = [], [], []
for p in hp:
    cross = [(a, b) for a in FPV37[p] for b in VPV37[p] if a != b]
    for _ in range(2 if cross else 0):
        a, b = cross[hrng.integers(len(cross))]
        HF.append(int(hrng.choice(FPV37[p][a])))
        HV.append(int(hrng.choice(VPV37[p][b])))
        HY.append(1)
    if cross:
        cand = hp[(hp != p) & ((AUX_MALE[hp] == AUX_MALE[p]) | ~AUX_HAS_GENDER[p] | ~AUX_HAS_GENDER[hp])]
        for q in hrng.choice(cand, 2, replace=False):
            HF.append(int(hrng.choice([i for v in FPV37[p].values() for i in v])))
            HV.append(int(hrng.choice([i for v in VPV37[q].values() for i in v])))
            HY.append(0)
HF, HV, HY = np.array(HF), np.array(HV), np.array(HY)
HF_t, HV_t = torch.as_tensor(HF, device=DEVICE), torch.as_tensor(HV, device=DEVICE)
print(f"cặp thử người phụ giữ ra: {len(HY)} ({HY.sum()} dương khác video, {len(hp)} người)", flush=True)


def held_eer(tf, tv, fsel, vsel):
    with torch.no_grad():
        ef = tf(cat(fsel, GPU_AUX, HF_t))
        ev = tv(cat(vsel, GPU_AUX, HV_t))
    return eer((ef * ev).sum(1).double().cpu().numpy(), HY)


t6 = time.time()
grid_rows = []
for d, w, st in GRID:
    for sd in GRID_SEEDS:
        tf, tv = fit_towers(J10F, J10V, sd, d, w, st)
        grid_rows.append({"dropout": d, "wd": w, "steps": st, "seed": sd, "held_EER": held_eer(tf, tv, J10F, J10V),
                          "OOF4_chi_mo_ta": oof4(lab_scores(tf, tv, J10F, J10V))})
    print(f"  dropout {d}, wd {w}, {st} bước: EER giữ ra {np.mean([r['held_EER'] for r in grid_rows[-len(GRID_SEEDS):]]):.2f} "
          f"[{time.time() - t6:.0f} s]", flush=True)
grid = pd.DataFrame(grid_rows)
grid.to_csv(OUT / "grid.csv", index=False)
g = grid.groupby(["dropout", "wd", "steps"], as_index=False)[["held_EER", "OOF4_chi_mo_ta"]].mean()
g = g.sort_values(["held_EER", "dropout", "wd", "steps"], ascending=[True, False, False, True]).reset_index(drop=True)
CHOSEN = dict(dropout=float(g.loc[0, "dropout"]), wd=float(g.loc[0, "wd"]), steps=int(g.loc[0, "steps"]))
print(g.round(3).to_string(index=False), "\nđiểm chọn:", CHOSEN, flush=True)

# %% [markdown]
# ## Cell 7. Bước 2: bỏ từng khối, 5 seed, so với bộ khớp tuyến tính
#
# J10 đầy đủ và mười lượt bỏ một khối với công thức đã chọn, mỗi lượt 5 seed; điểm của lượt là trung bình điểm 5 seed. Δ = OOF4(bỏ k) − OOF4(J10), dương nghĩa là khối có ích; khoảng tin cậy ghép cặp theo người mặt. Bộ khớp tuyến tính (tương quan chính tắc, chế độ A) làm cùng phép trên J10.

# %%
print("[cell] 7. bước 2: bỏ từng khối, 5 seed, so với bộ khớp tuyến tính", flush=True)
t7 = time.time()
PER_SEED = {}


def nl_lobo(name, fsel, vsel):
    PER_SEED[name] = {sd: lab_scores(*fit_towers(fsel, vsel, sd, **CHOSEN), fsel, vsel) for sd in LOBO5}
    return np.mean(list(PER_SEED[name].values()), 0)


sFull = nl_lobo("J10", J10F, J10V)
record("phi tuyến đã chỉnh", "A", "J10", sFull, extra={"kind": "J10"})
for k in J10:
    s = nl_lobo(f"bỏ {k}", [x for x in J10F if x != k], [x for x in J10V if x != k])
    r = record("phi tuyến đã chỉnh", "A", f"bỏ {k}", s, base=sFull, extra={"kind": "lobo", "block": k})
    dseed = [oof4(PER_SEED[f"bỏ {k}"][sd]) - oof4(PER_SEED["J10"][sd]) for sd in LOBO5]
    r["sd_delta_seed"] = float(np.std(dseed, ddof=1)) if len(dseed) > 1 else float("nan")
    print(f"  bỏ {k}: Δ {r['delta']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}], SD theo seed {r['sd_delta_seed']:.2f} "
          f"[{time.time() - t7:.0f} s]", flush=True)
_, sLin = lin_A(J10F, J10V)
record("tuyến tính", "A", "J10", sLin, extra={"kind": "J10"})
for k in J10:
    _, s = lin_A([x for x in J10F if x != k], [x for x in J10V if x != k])
    record("tuyến tính", "A", f"bỏ {k}", s, base=sLin, extra={"kind": "lobo", "block": k})
print(f"  J10 phi tuyến (trung bình {len(LOBO5)} seed) OOF4 {oof4(sFull):.2f}, theo seed "
      f"{[round(oof4(PER_SEED['J10'][sd]), 2) for sd in LOBO5]}; tuyến tính {oof4(sLin):.2f} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 8. So thứ tự, đối chiếu dự đoán và lưu
#
# Spearman trên chín khối LPCA: Δ phi tuyến với Δ tuyến tính (ρ_lin), với bảng ABL-01 mức đầu H6 (ρ_abl); kèm tuyến tính với ABL-01 và bản trên tập khó HARDSRC. Output chỉ có số gộp: `grid.csv`, `runs.csv`, `summary.json`.

# %%
print("[cell] 8. so thứ tự, đối chiếu dự đoán và lưu", flush=True)
runs = pd.DataFrame(RUNS)
runs.to_csv(OUT / "runs.csv", index=False)
lobo = runs[runs["kind"] == "lobo"]
nl = lobo[lobo["matcher"] == "phi tuyến đã chỉnh"].set_index("block")
li = lobo[lobo["matcher"] == "tuyến tính"].set_index("block")
B9 = list(ABL_H6)
full_nl = runs[(runs["matcher"] == "phi tuyến đã chỉnh") & (runs["kind"] == "J10")].iloc[0]
full_li = runs[(runs["matcher"] == "tuyến tính") & (runs["kind"] == "J10")].iloc[0]
hard_nl = nl.loc[B9, "HARDSRC"] - full_nl["HARDSRC"]
hard_li = li.loc[B9, "HARDSRC"] - full_li["HARDSRC"]
abl = pd.Series(ABL_H6)[B9]
RHO = {"rho_lin": float(spearmanr(nl.loc[B9, "delta"], li.loc[B9, "delta"])[0]),
       "rho_abl": float(spearmanr(nl.loc[B9, "delta"], abl)[0]),
       "rho_lin_voi_abl": float(spearmanr(li.loc[B9, "delta"], abl)[0]),
       "rho_hardsrc_lin": float(spearmanr(hard_nl, hard_li)[0])}
print({k: round(v, 3) for k, v in RHO.items()}, flush=True)
print(pd.DataFrame({"phi_tuyen": nl["delta"], "ci_lo": nl["ci_lo"], "ci_hi": nl["ci_hi"], "sd_seed": nl["sd_delta_seed"],
                    "tuyen_tinh": li["delta"], "ABL_H6": pd.Series(ABL_H6)}).round(2).to_string(), flush=True)
sp = "voice:sam100p"
P_CHECK = {
    "P1": CHOSEN["dropout"] >= 0.3 or CHOSEN["wd"] >= 5e-2,
    "P2": float(full_nl["OOF4"]) <= 25.72,
    "P3": RHO["rho_lin"] >= 0.6,
    "P4": RHO["rho_abl"] >= 0.5,
    "P5": int((nl["delta"] >= 0).sum()) >= 6,
    "P6": abs(float(nl.loc[sp, "delta"])) <= 0.3,
}
RULE = {"bang_thay_theo_phi_tuyen": RHO["rho_lin"] >= 0.6 and RHO["rho_abl"] >= 0.5,
        "sam100p_vao_ung_vien": bool(nl.loc[sp, "delta"] > 0.3 and nl.loc[sp, "ci_lo"] > 0 and li.loc[sp, "delta"] > 0.3 and li.loc[sp, "ci_lo"] > 0)}
SUMMARY = {"smoke": SMOKE, "chosen": CHOSEN, "grid": g.to_dict("records"), "J10_phi_tuyen_OOF4": float(full_nl["OOF4"]),
           "J10_phi_tuyen_OOF4_theo_seed": [oof4(PER_SEED["J10"][sd]) for sd in LOBO5], "J10_tuyen_tinh_OOF4": float(full_li["OOF4"]),
           "n_khoi_delta_khong_am": int((nl["delta"] >= 0).sum()), **RHO, "du_doan": {k: bool(v) for k, v in P_CHECK.items()},
           "luat": RULE, "thoi_gian_s": round(time.time() - T0)}
(OUT / "summary.json").write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({"du_doan": SUMMARY["du_doan"], "luat": RULE}, ensure_ascii=False), flush=True)
print(f"ALL CELLS OK [{time.time() - T0:.0f} s]", flush=True)
