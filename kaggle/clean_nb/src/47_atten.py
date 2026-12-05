# %% [markdown]
# # 36. MORPHPLS-01: hình dạng mặt (landmark, bỏ kích thước) có hiệp biến với giọng không
#
# Notebook đo theo luật ghi trước ở `Experiment/MORPHPLS-01/README.md` (28/11), chỉ trên người phụ VoxCeleb2 / VoxBlink (đã lọc giọng Bengali theo người), chia học / giữ ra như notebook 33 / 34:
#
# - landmark MediaPipe Face Mesh (478 điểm có mống mắt) trên tối đa 4 ảnh của một video; chồng Procrustes 3 chiều; bỏ tăng trưởng không đều trong từng giới;
# - giọng: trung bình đoạn giọng của người ở video khác, khối `sam` và `ecapa_btc`;
# - tương quan chính tắc có điều chuẩn (học / giữ ra), 2B-PLS và hệ số RV sửa đổi (Smilde 2009) với hoán vị trong tầng giới × nguồn; đối chứng dương là khối mặt CLIP.
#
# Notebook không suy ra chỉ số cơ thể, sức khoẻ hay dân tộc của ai. Không dùng dev hay dữ liệu Evaluation. Landmark và đặc trưng người phụ chỉ nằm trong bộ nhớ; output chỉ có thống kê gộp.
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`. CPU và Internet (cài MediaPipe). Đặt `SMOKE=1` để chạy thử.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình giữ nguyên của notebook 33 (danh sách encoder theo độ phủ, chín khối đầu vào của LPCA, số chiều giữ lại khi giảm chiều, số chiều chính tắc, mức điều chuẩn, cỡ các mẫu con) và thêm phần riêng của notebook này: mô hình ECAPA của SpeechBrain, công thức cố định của mạng hai tháp, số seed. Mục (ảnh mặt hoặc file giọng) được chia thành ba bảng: mục của người có nhãn (giọng tiếng Anh trước, giọng Hindi sau), mục của người phụ, và cặp thử OOF của notebook 09. Người phụ được chia cố định theo người như notebook 33: 90 % để học bộ khớp, 10 % giữ ra.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng mục và cặp thử", flush=True)
print("[boot] 47: ATTEN-01, độ tin cậy một lần quan sát và chuỗi dự đoán EER", flush=True)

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
OUT = WORK / "atten_out"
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
# ## Cell 3. Nạp khối đặc trưng của người phụ và tuổi ước
#
# Chín khối đầu vào của LPCA, mỗi khối chuẩn hoá độ dài rồi chiếu PCA 128 chiều học trên cùng mẫu người phụ như notebook 34. Tuổi người phụ ước từ CLIP mặt bằng hồi quy ridge học trên người có nhãn. Mọi mảng của người phụ chỉ nằm trong bộ nhớ.

# %%
print("[cell] 3. nạp khối đặc trưng người phụ và tuổi ước", flush=True)
rng = np.random.default_rng(SEED + 2)
for _n in (N_GEOM, N_CKA):          # rút như notebook 33 / 34 để mẫu giảm chiều trùng
    _ = [rng.choice(N_LAB[k], min(_n, N_LAB[k]), replace=False) for k in ("face", "voice")]
PCA_FIT_IDX = {k: np.sort(rng.choice(len(AUX_ITEMS[k]), min(N_PCA_FIT, len(AUX_ITEMS[k])), replace=False)) for k in ("face", "voice")}
LOAD_FACE, LOAD_VOICE = ["clip"], ["sam", "ecapa_btc"]      # notebook 36 chỉ cần ba khối
BLOCKS = [("face", n) for n in LOAD_FACE] + [("voice", n) for n in LOAD_VOICE]
FEAT = {}
for kind, name in BLOCKS:
    key, t = f"{kind}:{name}", time.time()
    fit_rel = AUX_ITEMS[kind]["relpath"].iloc[PCA_FIT_IDX[kind]].tolist()
    raw = read_rows(file_map(kind, name, fit_rel), len(fit_rel))
    fit_rows = unit_rows(raw)[0][np.isfinite(raw).all(1)] if raw is not None else None
    if fit_rows is None or len(fit_rows) < 4 * PCA_DIM:        # như notebook 34: chỉ xảy ra ở chạy thử, thêm mục có nhãn
        nl = N_LAB[kind]
        Ul, okl = unit_rows(read_rows(file_map(kind, name, ITEMS[kind]["relpath"].tolist()[:nl]), nl))
        fit_rows = Ul[okl] if fit_rows is None else np.vstack([fit_rows, Ul[okl]])
    Ufit = fit_rows
    pca = fit_pca(fit_rows, k=min(PCA_DIM, len(fit_rows) - 1))
    za = read_rows(file_map(kind, name, AUX_ITEMS[kind]["relpath"].tolist()), len(AUX_ITEMS[kind]),
                   transform=lambda x: unit_project(x, pca), out_dim=pca["basis"].shape[1])
    if za is None:
        za = np.full((len(AUX_ITEMS[kind]), pca["basis"].shape[1]), np.nan, np.float32)
    if not np.isfinite(za).all(1).any():                       # chỉ ở chạy thử: mẫu người phụ không có khối này
        print("  bỏ", key, "(không có mục người phụ)", flush=True)
        LOAD_FACE, LOAD_VOICE = [n for n in LOAD_FACE if key != f"face:{n}"], [n for n in LOAD_VOICE if key != f"voice:{n}"]
        continue
    FEAT[key] = {"aux": za, "aux_ok": np.isfinite(za).all(1), "pca": pca}
    print(f"  {key}: hợp lệ người phụ {FEAT[key]['aux_ok'].mean():.3f}, PCA giữ {pca['kept']:.3f} [{time.time() - t:.0f} s]", flush=True)
    del Ufit

clip_lab = read_rows(file_map("face", "clip", FACE_ITEMS["relpath"].tolist()), len(FACE_ITEMS),
                     transform=lambda x: unit_project(x, FEAT["face:clip"]["pca"]), out_dim=FEAT["face:clip"]["pca"]["basis"].shape[1])
face_age = read_rows(file_map("face", "age", FACE_ITEMS["relpath"].tolist()), len(FACE_ITEMS))
oka = np.isfinite(clip_lab).all(1) & np.isfinite(face_age[:, 0])
sc_age = StandardScaler().fit(clip_lab[oka])
age_model = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(sc_age.transform(clip_lab[oka]), face_age[oka, 0])
clip_aux = FEAT["face:clip"]
aux_age_item = np.full(len(AUX_FACE), np.nan)
aux_age_item[clip_aux["aux_ok"]] = age_model.predict(sc_age.transform(clip_aux["aux"][clip_aux["aux_ok"]]))
AUX_AGE_P = group_mean(aux_age_item[:, None], np.isfinite(aux_age_item), AUX_PIDX["face"], len(aux_persons))[0][:, 0]
AUX_SRC = np.array([p.split("|", 1)[0] for p in aux_persons])

FACE_KEYS = [f"face:{n}" for n in LOAD_FACE]
VOICE_KEYS = [f"voice:{n}" for n in LOAD_VOICE]


def stack(keys, rows):
    return np.concatenate([FEAT[k]["aux"][rows] for k in keys], 1)


FACE_OK = np.all([FEAT[k]["aux_ok"] for k in FACE_KEYS], 0)
VOICE_OK = np.all([FEAT[k]["aux_ok"] for k in VOICE_KEYS], 0)
AF_P, AF_V = AUX_PIDX["face"], AUX_FACE["video"].astype(str).to_numpy()
AV_P, AV_V = AUX_PIDX["voice"], AUX_VOICE["video"].astype(str).to_numpy()
print(f"mặt người phụ đủ khối {FACE_OK.mean():.3f}, giọng đủ khối {VOICE_OK.mean():.3f} | tuổi ước có ở "
      f"{np.isfinite(AUX_AGE_P).mean():.3f} người [{time.time() - T0:.0f} s]", flush=True)


def by_person_video(pidx, vid, ok):
    """{người: {video: [mục]}} cho các mục hợp lệ."""
    out = {}
    for i in np.flatnonzero(ok):
        out.setdefault(int(pidx[i]), {}).setdefault(vid[i], []).append(int(i))
    return out


FPV = by_person_video(AF_P, AF_V, FACE_OK)
VPV = by_person_video(AV_P, AV_V, VOICE_OK)


def inv_sqrt_sym(M):
    w, V = np.linalg.eigh(M)
    return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


def fit_rcca(F, V, k=CCA_K, ridge=RIDGE):
    mf, mv = F.mean(0), V.mean(0)
    F0, V0 = F - mf, V - mv
    n = len(F)
    Cff, Cvv, Cfv = F0.T @ F0 / n, V0.T @ V0 / n, F0.T @ V0 / n
    Cff = Cff + ridge * np.trace(Cff) / len(Cff) * np.eye(len(Cff))
    Cvv = Cvv + ridge * np.trace(Cvv) / len(Cvv) * np.eye(len(Cvv))
    Wf, Wv = inv_sqrt_sym(Cff), inv_sqrt_sym(Cvv)
    U, S, Vt = np.linalg.svd(Wf @ Cfv @ Wv)
    k = min(k, len(S))
    return {"mf": mf, "mv": mv, "A": Wf @ U[:, :k], "B": Wv @ Vt.T[:, :k], "rho_train": S[:k]}


def variates(m, F, V):
    return (F - m["mf"]) @ m["A"], (V - m["mv"]) @ m["B"]


def axis_r(u, v):
    u, v = u - u.mean(0), v - v.mean(0)
    return (u * v).sum(0) / np.sqrt((u ** 2).sum(0) * (v ** 2).sum(0))

# %% [markdown]
# ## Cell 4. Chọn người, video và trích landmark
#
# Mỗi người: video A là video có nhiều ảnh mặt nhất trong số video mà người đó còn đoạn giọng ở video khác. Tối đa 4 ảnh của video A đưa qua MediaPipe Face Mesh ở chế độ ảnh tĩnh, song song theo số lõi CPU.

# %%
print("[cell] 4. chọn người, video và trích landmark", flush=True)
import subprocess, sys
from concurrent.futures import ProcessPoolExecutor
try:
    import mediapipe as mp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "mediapipe"], check=True)
    import mediapipe as mp
LEGACY_MESH = hasattr(mp, "solutions")       # mediapipe bản mới chỉ còn API Tasks (FaceLandmarker, cùng 478 điểm)
FL_MODEL = WORK / "face_landmarker.task"
if not LEGACY_MESH and not FL_MODEL.exists():
    import urllib.request
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                               "face_landmarker.task", FL_MODEL)
print("mediapipe", mp.__version__, "API cũ" if LEGACY_MESH else "API Tasks", flush=True)
from PIL import Image
N_TRAIN36, N_HELD36, N_IMG, N_PC_SHAPE, N_PC_VOICE, N_BOOT36, N_PERM36 = 6000, 4000, 4, 40, 64, 1000, 1000
if SMOKE:
    N_TRAIN36, N_HELD36, N_BOOT36, N_PERM36 = 250, 150, 50, 50
VOICE36 = ["voice:sam", "voice:ecapa_btc"]
rng = np.random.default_rng(SEED + 36)


def find_media_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


TRAIN_BASE = find_media_base("train")
assert (TRAIN_BASE / AUX_FACE["relpath"].iloc[0]).exists(), "không thấy ảnh mặt người phụ trong traindev-p"
VOICE_OK36 = np.all([FEAT[k]["aux_ok"] for k in VOICE36], 0)


def pick(p):
    best = None
    for a, items in FPV.get(p, {}).items():
        others = [i for v, its in VPV.get(p, {}).items() if v != a for i in its if VOICE_OK36[i]]
        if others and (best is None or len(items) > len(best[1])):
            best = (a, items, others)
    return best


eligible = [p for p in FPV if AUX_HAS_GENDER[p] and p in VPV]
train_c = [p for p in eligible if not AUX_HELD[p]]
held_c = [p for p in eligible if AUX_HELD[p]]
SEL = {}
for group, cand, n in (("hoc", train_c, N_TRAIN36), ("do", held_c, N_HELD36)):
    out = []
    for p in rng.permutation(cand):
        b = pick(int(p))
        if b:
            out.append((int(p), b))
        if len(out) >= n:
            break
    SEL[group] = out
print("người chọn:", {g: len(v) for g, v in SEL.items()}, flush=True)

jobs = []                              # (nhóm, chỉ số người trong nhóm, đường dẫn ảnh)
for g, lst in SEL.items():
    for k, (p, (a, items, _)) in enumerate(lst):
        for i in rng.choice(items, min(N_IMG, len(items)), replace=False):
            jobs.append((g, k, str(TRAIN_BASE / AUX_FACE["relpath"].iloc[int(i)])))
_MESH = {}


def landmarks(path):
    if "m" not in _MESH:
        if LEGACY_MESH:
            _MESH["m"] = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                                                         min_detection_confidence=0.5)
        else:
            from mediapipe.tasks.python import BaseOptions, vision
            _MESH["m"] = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(FL_MODEL)), running_mode=vision.RunningMode.IMAGE,
                num_faces=1, min_face_detection_confidence=0.5))
    try:
        img = np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB")))
    except Exception:
        return None
    if LEGACY_MESH:
        res = _MESH["m"].process(img)
        pts = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
    else:
        res = _MESH["m"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        pts = res.face_landmarks[0] if res.face_landmarks else None
    if pts is None:
        return None
    h, w = img.shape[:2]
    return np.array([[q.x * w, q.y * h, q.z * w] for q in pts], np.float32)


t = time.time()
LM = []                       # tuần tự trong tiến trình chính: FaceLandmarker (API Tasks) có thể treo khi chạy trong tiến trình fork
for n_done, j in enumerate(jobs, 1):
    LM.append(landmarks(j[2]))
    if n_done % 2000 == 0:
        print(f"  landmark {n_done} / {len(jobs)}, trích được {np.mean([x is not None for x in LM]):.3f} [{time.time() - t:.0f} s]", flush=True)
DETECT = float(np.mean([x is not None for x in LM]))
print(f"landmark: {len(jobs)} ảnh, trích được {DETECT:.3f} [{time.time() - t:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 5. Chồng Procrustes, bỏ tăng trưởng không đều, giọng
#
# Chồng Procrustes tổng quát 3 chiều trên mọi ảnh trích được (đưa về tâm, chia kích thước tâm, xoay về hình trung bình, không cho phép phản xạ). Hình dạng của người là trung bình tọa độ Procrustes. Phần tăng trưởng không đều: hồi quy hình dạng trên log kích thước tâm trong từng giới (học trên phần học), giữ phần dư. PCA 40 thành phần cho hình dạng, PCA 64 cho giọng (`sam` ‖ `ecapa_btc`, trung bình đoạn giọng ở video khác), đều học trên phần học.

# %%
print("[cell] 5. chồng Procrustes, bỏ tăng trưởng không đều, giọng", flush=True)
ok_img = [i for i, x in enumerate(LM) if x is not None]
X = np.stack([LM[i] for i in ok_img]).astype(np.float64)
X -= X.mean(1, keepdims=True)
CS = np.sqrt((X ** 2).sum((1, 2)))
X /= CS[:, None, None]


def rotate_to(A, M):
    U, _, Vt = np.linalg.svd(A.T @ M)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    return A @ (U @ D @ Vt)


mean_shape = X[0]
for _ in range(6):
    X = np.stack([rotate_to(x, mean_shape) for x in X])
    new = X.mean(0)
    new /= np.sqrt((new ** 2).sum())
    shift = np.sqrt(((new - mean_shape) ** 2).sum())
    mean_shape = new
    if shift < 1e-7:
        break
IRIS = []                              # đường kính mống mắt / khoảng hai tâm mống mắt, chỉ để mô tả
for i in ok_img:
    L = LM[i]
    iod = np.linalg.norm(L[468, :2] - L[473, :2])
    IRIS.append((np.linalg.norm(L[469, :2] - L[471, :2]) + np.linalg.norm(L[474, :2] - L[476, :2])) / 2 / max(iod, 1e-6))

img_group = [(jobs[i][0], jobs[i][1]) for i in ok_img]
PERSON = {}
for g, lst in SEL.items():
    for k, (p, (a, items, others)) in enumerate(lst):
        PERSON[(g, k)] = {"p": p, "a": a, "items": items, "voice": others, "shapes": [], "lcs": [], "iris": []}
for j, key in enumerate(img_group):
    PERSON[key]["shapes"].append(X[j].ravel())
    PERSON[key]["lcs"].append(np.log(CS[j]))
    PERSON[key]["iris"].append(IRIS[j])


def table(g):
    keys = [k for k in PERSON if k[0] == g and PERSON[k]["shapes"]]
    P = np.array([PERSON[k]["p"] for k in keys])
    S = np.stack([np.mean(PERSON[k]["shapes"], 0) for k in keys])
    L = np.array([np.mean(PERSON[k]["lcs"]) for k in keys])
    IR = np.array([np.mean(PERSON[k]["iris"]) for k in keys])
    V = np.stack([np.concatenate([np.nanmean(FEAT[b]["aux"][PERSON[k]["voice"]], 0) for b in VOICE36]) for k in keys])
    C = np.stack([np.nanmean(FEAT["face:clip"]["aux"][[i for i in PERSON[k]["items"] if FEAT["face:clip"]["aux_ok"][i]] or PERSON[k]["items"]], 0)
                  for k in keys])
    ok = np.isfinite(V).all(1) & np.isfinite(C).all(1)
    return {"p": P[ok], "shape": S[ok], "lcs": L[ok], "iris": IR[ok], "voice": V[ok], "clip": C[ok], "male": AUX_MALE[P[ok]],
            "src": AUX_SRC[P[ok]]}


BETA47, PCA47 = {}, {}
TR, HE = table("hoc"), table("do")
for g in (True, False):                 # bỏ tăng trưởng không đều trong từng giới, hệ số học trên phần học
    mt, mh = TR["male"] == g, HE["male"] == g
    A = np.c_[np.ones(mt.sum()), TR["lcs"][mt]]
    beta = np.linalg.lstsq(A, TR["shape"][mt], rcond=None)[0]
    BETA47[g] = beta
    TR["shape"][mt] -= A @ beta
    HE["shape"][mh] -= np.c_[np.ones(mh.sum()), HE["lcs"][mh]] @ beta
for name, k in (("shape", N_PC_SHAPE), ("voice", N_PC_VOICE), ("clip", N_PC_SHAPE)):
    pca = PCA(n_components=min(k, len(TR[name]) - 1), random_state=0).fit(TR[name])
    PCA47[name] = pca
    TR[name + "_z"], HE[name + "_z"] = pca.transform(TR[name]), pca.transform(HE[name])
    print(f"  PCA {name}: {pca.n_components_} thành phần, giữ {pca.explained_variance_ratio_.sum():.3f}", flush=True)
iris_desc = {("nam" if g else "nu"): {"tb": float(np.mean(np.r_[TR["iris"][TR["male"] == g], HE["iris"][HE["male"] == g]])),
                                       "dlc": float(np.std(np.r_[TR["iris"][TR["male"] == g], HE["iris"][HE["male"] == g]]))}
             for g in (True, False)}
print(f"người có landmark: học {len(TR['p'])}, đo {len(HE['p'])} | tỉ lệ mống mắt {iris_desc} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 6. Tương quan chính tắc giữ ra, 2B-PLS và hệ số RV
#
# Mọi phép làm trong từng giới. CCA có điều chuẩn (ridge 0.1) học trên phần học, đo r của trục 1 và trung bình 5 trục đầu trên phần đo, khoảng tin cậy bằng rút lại người. 2B-PLS và RV sửa đổi trên phần đo sau khi trừ trung bình trong từng tầng giới × nguồn, hoán vị người giọng trong tầng đó. Cùng quy trình với khối mặt CLIP làm đối chứng dương.

# %%
print("[cell] 6. tương quan chính tắc giữ ra, 2B-PLS và hệ số RV", flush=True)


def cca_held(xname):
    out, rs = {}, {}
    brng = np.random.default_rng(SEED + 361)
    for g in (True, False):
        mt, mh = TR["male"] == g, HE["male"] == g
        m = fit_rcca(TR[xname][mt], TR["voice_z"][mt], k=5)
        u, v = variates(m, HE[xname][mh], HE["voice_z"][mh])
        r = axis_r(u, v)
        boots = []
        for _ in range(N_BOOT36):
            ix = brng.integers(0, len(u), len(u))
            boots.append(axis_r(u[ix], v[ix]))
        boots = np.array(boots)
        rs[g] = (r, boots, int(mh.sum()))
        out["nam" if g else "nu"] = {"n_do": int(mh.sum()), "n_hoc": int(mt.sum()), "r_truc1": float(r[0]),
                                     "ci_truc1": np.percentile(boots[:, 0], [2.5, 97.5]).round(4).tolist(),
                                     "r_5truc": np.round(r, 4).tolist(), "rho_hoc": np.round(m["rho_train"], 4).tolist()}
    n = np.array([rs[g][2] for g in (True, False)], float)
    pooled = (rs[True][1][:, 0] * n[0] + rs[False][1][:, 0] * n[1]) / n.sum()
    out["gop"] = {"r_truc1": float((rs[True][0][0] * n[0] + rs[False][0][0] * n[1]) / n.sum()),
                  "ci_truc1": np.percentile(pooled, [2.5, 97.5]).round(4).tolist(),
                  "r_5truc_tb": float(np.mean([(rs[True][0][j] * n[0] + rs[False][0][j] * n[1]) / n.sum() for j in range(5)]))}
    return out


strata = np.array([f"{m}|{s}" for m, s in zip(HE["male"], HE["src"])])


def demean(Z):
    Z = Z.copy()
    for s in np.unique(strata):
        Z[strata == s] -= Z[strata == s].mean(0)
    return Z


def pls1(Xd, Yd):
    U, S, Vt = np.linalg.svd(Xd.T @ Yd / (len(Xd) - 1), full_matrices=False)
    return S[0], float(np.corrcoef(Xd @ U[:, 0], Yd @ Vt[0])[0, 1])


def rv_mod(Xd, Yd):
    # RV sửa đổi: tích vô hướng của XXᵀ và YYᵀ đã bỏ đường chéo, tính qua tích chéo để khỏi dựng ma trận n × n
    nx, ny = (Xd ** 2).sum(1), (Yd ** 2).sum(1)
    ab = (np.linalg.norm(Xd.T @ Yd) ** 2) - (nx * ny).sum()
    aa = (np.linalg.norm(Xd.T @ Xd) ** 2) - (nx ** 2).sum()
    bb = (np.linalg.norm(Yd.T @ Yd) ** 2) - (ny ** 2).sum()
    return float(ab / np.sqrt(aa * bb))


def perm_tests(xname):
    Xd, Yd = demean(HE[xname]), demean(HE["voice_z"])
    s1, rsc = pls1(Xd, Yd)
    rv = rv_mod(Xd, Yd)
    prng = np.random.default_rng(SEED + 362)
    idx_by = {s: np.flatnonzero(strata == s) for s in np.unique(strata)}
    ns, nr = [], []
    for _ in range(N_PERM36):
        perm = np.arange(len(Yd))
        for ix in idx_by.values():
            perm[ix] = prng.permutation(ix)
        a, _ = pls1(Xd, Yd[perm])
        ns.append(a)
        nr.append(rv_mod(Xd, Yd[perm]))
    ns, nr = np.array(ns), np.array(nr)
    return {"pls_sv1": float(s1), "pls_r_diem": rsc, "pls_p": float((1 + (ns >= s1).sum()) / (1 + len(ns))),
            "pls_sv1_null_tb": float(ns.mean()), "rv_mod": rv, "rv_p": float((1 + (nr >= rv).sum()) / (1 + len(nr))),
            "rv_null_tb": float(nr.mean())}


RES36 = {}
for xname, label in (("shape_z", "hinh_dang"), ("clip_z", "doi_chung_clip")):
    RES36[label] = {"cca": cca_held(xname), "hoan_vi": perm_tests(xname)}
    c, h = RES36[label]["cca"]["gop"], RES36[label]["hoan_vi"]
    print(f"  {label}: r trục 1 giữ ra {c['r_truc1']:.3f} {c['ci_truc1']}, 5 trục {c['r_5truc_tb']:.3f} | PLS sv1 {h['pls_sv1']:.4g} "
          f"p {h['pls_p']:.4f}, r điểm {h['pls_r_diem']:.3f} | RV sửa đổi {h['rv_mod']:.4f} p {h['rv_p']:.4f}", flush=True)

# %% [markdown]
# ## Cell 6b. MORPHCTL-01: bỏ nguồn và tuổi, CCA trong từng tầng, phép thử theo cặp
#
# Luật ghi trước ở `Experiment/MORPHCTL-01/README.md`. Mọi hiệu chỉnh học trên phần học (trong từng giới) rồi áp cho phần đo:
# R0 như cell 6; R1 bỏ nguồn (biến giả VoxCeleb2 / VoxBlink); R2 bỏ nguồn + tuổi ước (tuổi, tuổi²) ở cả hai phía; R3 bỏ tuổi rồi
# học và đo CCA trong từng tầng giới × nguồn. Phép thử theo cặp: trên phần đo,
# cặp đúng = hình dạng / CLIP của người với giọng của chính người đó (video khác), cặp sai = giọng của 10 người khác cùng giới; điểm = cos
# giữa 5 biến chính tắc; EER của hình dạng, CLIP và tổng hai cos, CI theo người.

# %%
print("[cell] 6b. MORPHCTL-01: bỏ nguồn và tuổi", flush=True)
SRCS = sorted(set(TR["src"]))


def fill_age(T):
    a = AUX_AGE_P[T["p"]].astype(np.float64)
    for g in (True, False):
        m = T["male"] == g
        ref = np.nanmean(AUX_AGE_P[TR["p"][TR["male"] == g]])
        a[m & ~np.isfinite(a)] = ref
    return a


AGE_T, AGE_H = fill_age(TR), fill_age(HE)
print(f"  tuổi ước: phần học thiếu {np.mean(~np.isfinite(AUX_AGE_P[TR['p']])):.3f}, phần đo thiếu "
      f"{np.mean(~np.isfinite(AUX_AGE_P[HE['p']])):.3f}; nguồn {SRCS}", flush=True)


def covars(T, age, use_src, use_age):
    cols = [np.ones(len(T["p"]))]
    if use_src:
        cols += [(T["src"] == s).astype(float) for s in SRCS[1:]]
    if use_age:
        a = (age - 45.0) / 15.0
        cols += [a, a ** 2]
    return np.stack(cols, 1)


def residual(name, use_src, use_age):
    """{giới: (học, đo)} phần dư của khối `name` sau khi hồi quy trên biến hiệu chỉnh (hệ số học trên phần học)."""
    out = {}
    for g in (True, False):
        mt, mh = TR["male"] == g, HE["male"] == g
        At, Ah = covars(TR, AGE_T, use_src, use_age)[mt], covars(HE, AGE_H, use_src, use_age)[mh]
        beta = np.linalg.lstsq(At, TR[name][mt], rcond=None)[0]
        out[g] = (TR[name][mt] - At @ beta, HE[name][mh] - Ah @ beta)
    return out


def pooled_cca(X, V, seed):
    """X, V: {khoá tầng: (học, đo)}; CCA k = 5 học và đo trong từng tầng; r gộp theo cỡ phần đo, CI rút lại người trong tầng."""
    brng = np.random.default_rng(seed)
    rs, boots, ns, models = [], [], [], {}
    for key in X:
        (xt, xh), (vt, vh) = X[key], V[key]
        m = fit_rcca(xt, vt, k=5)
        u, v = variates(m, xh, vh)
        rs.append(axis_r(u, v))
        boots.append(np.array([axis_r(u[ix], v[ix]) for ix in (brng.integers(0, len(u), len(u)) for _ in range(N_BOOT36))]))
        ns.append(len(u))
        models[key] = (m, u, v)
    n = np.array(ns, float)
    r = np.sum([r_ * w for r_, w in zip(rs, n)], 0) / n.sum()
    b = np.sum([b_[:, 0] * w for b_, w in zip(boots, n)], 0) / n.sum()
    return {"r_truc1": float(r[0]), "ci_truc1": np.percentile(b, [2.5, 97.5]).round(4).tolist(), "r_5truc_tb": float(r.mean()),
            "n_do": int(n.sum()), "tang": {str(k): {"n_do": int(w), "r_truc1": float(r_[0])} for k, r_, w in zip(X, rs, n)}}, models


RES43 = {"arms": {}}
MIN_TR3, MIN_HE3 = (20, 10) if SMOKE else (200, 50)     # cỡ tối thiểu của một tầng giới × nguồn (luật: 200 / 50)
VAR = {"R0": (False, False), "R1": (True, False), "R2": (True, True)}
MODELS = {}
for xname, label in (("shape_z", "hinh_dang"), ("clip_z", "doi_chung_clip")):
    for arm, (us, ua) in VAR.items():
        X, V = residual(xname, us, ua), residual("voice_z", us, ua)
        res, models = pooled_cca(X, V, SEED + 431)
        RES43["arms"][f"{label}|{arm}"] = res
        MODELS[(label, arm)] = models
        print(f"  {label} {arm}: r trục 1 {res['r_truc1']:.3f} {res['ci_truc1']}, 5 trục {res['r_5truc_tb']:.3f}", flush=True)
    # R3: bỏ tuổi rồi CCA trong từng tầng giới × nguồn (tầng có ít nhất 200 người học và 50 người đo)
    Xa, Va = residual(xname, False, True), residual("voice_z", False, True)
    X3, V3 = {}, {}
    for g in (True, False):
        st, sh = TR["src"][TR["male"] == g], HE["src"][HE["male"] == g]
        for s in SRCS:
            it, ih = st == s, sh == s
            if it.sum() >= MIN_TR3 and ih.sum() >= MIN_HE3:
                X3[(g, s)] = (Xa[g][0][it], Xa[g][1][ih])
                V3[(g, s)] = (Va[g][0][it], Va[g][1][ih])
    if not X3:
        RES43["arms"][f"{label}|R3"] = {"r_truc1": float("nan"), "ci_truc1": [float("nan")] * 2, "r_5truc_tb": float("nan"), "tang": {}}
        print(f"  {label} R3: không tầng nào đủ người", flush=True)
        continue
    res, _ = pooled_cca(X3, V3, SEED + 432)
    RES43["arms"][f"{label}|R3"] = res
    print(f"  {label} R3 (trong tầng giới × nguồn, đã bỏ tuổi): r trục 1 {res['r_truc1']:.3f} {res['ci_truc1']}, "
          f"tầng {list(res['tang'])}", flush=True)


def pair_eer(arm):
    """EER theo cặp trên phần đo cho hình dạng, CLIP, tổng; CI 95 % rút lại người."""
    prng = np.random.default_rng(SEED + 433)
    rows = []
    for g in (True, False):
        ms, _, _ = MODELS[("hinh_dang", arm)][g]
        mc, _, _ = MODELS[("doi_chung_clip", arm)][g]
        Xs, Vs = residual("shape_z", *VAR[arm]), residual("voice_z", *VAR[arm])
        Xc = residual("clip_z", *VAR[arm])
        us, vs = variates(ms, Xs[g][1], Vs[g][1])
        uc, vc = variates(mc, Xc[g][1], Vs[g][1])
        nrm = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
        us, vs, uc, vc = nrm(us), nrm(vs), nrm(uc), nrm(vc)
        n = len(us)
        base = int(g) * 100000
        for i in range(n):
            js = [i] + list(prng.choice(np.delete(np.arange(n), i), size=min(10, n - 1), replace=False))
            for j in js:
                rows.append((base + i, int(i == j), float(us[i] @ vs[j]), float(uc[i] @ vc[j])))
    T = np.array(rows)
    pid, y, ss, sc = T[:, 0].astype(int), T[:, 1], T[:, 2], T[:, 3]
    scores = {"hinh_dang": ss, "clip": sc, "tong": ss + sc}
    up, inv = np.unique(pid, return_inverse=True)
    brng = np.random.default_rng(SEED + 434)
    W = brng.multinomial(len(up), np.full(len(up), 1 / len(up)), size=N_BOOT36)

    def eer_w(s, w):
        o = np.argsort(-s, kind="stable")
        yy, ww = y[o], w[o]
        tp = np.cumsum(ww * yy) / (ww * yy).sum()
        fp = np.cumsum(ww * (1 - yy)) / (ww * (1 - yy)).sum()
        k = np.argmin(np.abs((1 - tp) - fp))
        return 100 * ((1 - tp[k]) + fp[k]) / 2

    out = {k: float(eer_w(s, np.ones_like(y))) for k, s in scores.items()}
    d = np.array([eer_w(scores["clip"], W[b, inv]) - eer_w(scores["tong"], W[b, inv]) for b in range(N_BOOT36)])
    out["loi_tong_so_clip"] = out["clip"] - out["tong"]
    out["ci_loi"] = np.percentile(d, [2.5, 97.5]).round(3).tolist()
    out["n_cap"] = int(len(y))
    return out


RES43["cap"] = {arm: pair_eer(arm) for arm in ("R0", "R2")}
for arm, c in RES43["cap"].items():
    print(f"  theo cặp {arm}: EER hình dạng {c['hinh_dang']:.2f}, CLIP {c['clip']:.2f}, tổng {c['tong']:.2f}, "
          f"lợi tổng so với CLIP {c['loi_tong_so_clip']:+.2f} {c['ci_loi']}", flush=True)

A = RES43["arms"]
R2s = A["hinh_dang|R2"]
if R2s["r_truc1"] >= 0.25 and R2s["ci_truc1"][0] > 0.20:
    RULE43 = "liên hệ hình dạng–giọng còn sau khi bỏ nguồn và tuổi → được ghi luật cổng 2 cho đặc trưng hình dạng"
elif R2s["r_truc1"] < 0.15:
    RULE43 = "liên hệ chủ yếu qua nguồn / tuổi → đóng hướng đặc trưng hình dạng"
else:
    RULE43 = "chưa kết luận"
cap0 = RES43["cap"]["R0"]
P43 = {
    "P1": abs(A["hinh_dang|R0"]["r_truc1"] - 0.533) <= 0.01,
    "P2": A["hinh_dang|R0"]["r_truc1"] - A["hinh_dang|R1"]["r_truc1"] <= 0.10,
    "P3": 0.30 <= R2s["r_truc1"] <= 0.45,
    "P4": A["hinh_dang|R3"]["r_truc1"] >= 0.30,
    "P5": A["doi_chung_clip|R2"]["r_truc1"] >= 0.60,
    "P6": cap0["loi_tong_so_clip"] >= 0.5,
}
RES43["luat"] = RULE43
RES43["du_doan"] = {k: bool(v) for k, v in P43.items()}
print("  luật:", RULE43, "| dự đoán:", RES43["du_doan"], flush=True)

# %% [markdown]
# ## Cell 6c. ATTEN-01: độ tin cậy của một lần quan sát và chuỗi dự đoán EER
#
# Luật ghi trước ở `Experiment/ATTEN-01/README.md`. Trên người phần đo, mỗi ảnh (video A của cell 4, thêm tối đa 4 ảnh của một
# video B khác) và mỗi đoạn giọng (các video khác A) được chiếu lên 5 trục chính tắc đã học ở cell 6 (học trên trung bình người
# của phần học, trong từng giới). Phân rã phương sai lồng người > video > lần quan sát cho từng trục, rồi so ba mức: tương quan
# của người thật (bỏ hết sai số quan sát), của trung bình người như MORPHCTL-01 đo, và của một ảnh với một đoạn giọng.
# EER dự đoán bằng mô hình Gauss (cùng phép chấm cos 5 trục, 10 người sai cùng giới) và EER đo trực tiếp ở mức một lần quan sát.

# %%
print("[cell] 6c. ATTEN-01: độ tin cậy một lần quan sát", flush=True)
N_BOOT47, N_DRAW47, N_SIM47, N_NEG47 = (20, 2, 3, 10) if SMOKE else (300, 5, 20, 10)
arng = np.random.default_rng(SEED + 47)
VOICE_FEAT47 = lambda items: np.concatenate([FEAT[b]["aux"][items] for b in VOICE36], 1)

# 1. Ảnh video B của người phần đo (video có nhiều ảnh nhất trong các video khác A).
key_of = {g: {PERSON[k]["p"]: k for k in PERSON if k[0] == g} for g in ("hoc", "do")}
jobs_b = []
for k in [k for k in PERSON if k[0] == "do"]:
    P = PERSON[k]
    vids = {v: its for v, its in FPV.get(P["p"], {}).items() if v != P["a"]}
    if vids:
        b = max(vids, key=lambda v: len(vids[v]))
        P["b"], P["items_b"] = b, vids[b]
        for i in arng.choice(vids[b], min(N_IMG, len(vids[b])), replace=False):
            jobs_b.append((k, str(TRAIN_BASE / AUX_FACE["relpath"].iloc[int(i)])))
t = time.time()
for n_done, (k, path) in enumerate(jobs_b, 1):
    L = landmarks(path)
    if L is not None:
        x = L.astype(np.float64) - L.mean(0)
        cs = np.sqrt((x ** 2).sum())
        PERSON[k].setdefault("shapes_b", []).append(rotate_to(x / cs, mean_shape).ravel())
        PERSON[k].setdefault("lcs_b", []).append(np.log(cs))
    if n_done % 2000 == 0:
        print(f"  landmark video B {n_done} / {len(jobs_b)} [{time.time() - t:.0f} s]", flush=True)
print(f"video B: {len(jobs_b)} ảnh, người có ảnh B {sum(bool(PERSON[k].get('shapes_b')) for k in PERSON if k[0] == 'do')} "
      f"[{time.time() - t:.0f} s]", flush=True)


def shape_z(shapes, lcs, male):
    S = np.asarray(shapes) - np.c_[np.ones(len(lcs)), lcs] @ BETA47[male]
    return PCA47["shape"].transform(S)


def observations(T, group, block):
    """Quan sát đơn của từng người trong bảng T: mặt (khối `block`) và giọng, kèm chỉ số người và mã video."""
    face, voice = [], []
    for row, p in enumerate(T["p"]):
        P = PERSON[key_of[group][p]]
        male = bool(T["male"][row])
        if block == "shape":
            for vid, sh, lc in ((P["a"], P["shapes"], P["lcs"]), (P.get("b"), P.get("shapes_b", []), P.get("lcs_b", []))):
                if len(sh):
                    for z in shape_z(sh, lc, male):
                        face.append((row, vid, z))
        else:
            for vid, its in ((P["a"], P["items"]), (P.get("b"), P.get("items_b", []))):
                its = [i for i in its if FEAT["face:clip"]["aux_ok"][i]]
                if its:
                    its = list(arng.choice(its, min(8, len(its)), replace=False))
                    for z in PCA47["clip"].transform(FEAT["face:clip"]["aux"][its]):
                        face.append((row, vid, z))
        its = P["voice"]
        for i, z in zip(its, PCA47["voice"].transform(VOICE_FEAT47(its))):
            voice.append((row, AV_V[i], z))
    pack = lambda obs: (np.array([o[0] for o in obs]), np.array([str(o[1]) for o in obs]), np.stack([o[2] for o in obs]))
    return pack(face), pack(voice)


def nested(x, person, video, n_persons):
    """Ước lượng moment không cân bằng cho người > video > quan sát, mỗi cột của x. Trả về σ²P, σ²V, σ²E và bảng nhóm."""
    pv = pd.Series(person).astype(str) + "|" + pd.Series(video)
    codes, uniq = pd.factorize(pv)
    n_v = np.bincount(codes).astype(float)
    p_of_v = pd.Series(person).groupby(codes).first().to_numpy()
    mean_v = np.stack([np.bincount(codes, weights=x[:, j]) / n_v for j in range(x.shape[1])], 1)
    sE = ((x - mean_v[codes]) ** 2).sum(0) / max((n_v - 1).sum(), 1)
    m_p = np.bincount(p_of_v, minlength=n_persons).astype(float)
    inv_n_p = np.bincount(p_of_v, weights=1 / n_v, minlength=n_persons)
    mean_p = np.stack([np.bincount(p_of_v, weights=mean_v[:, j], minlength=n_persons) for j in range(x.shape[1])], 1) / np.maximum(m_p, 1)[:, None]
    multi = m_p[p_of_v] >= 2
    ss_v = ((mean_v - mean_p[p_of_v]) ** 2)[multi].sum(0)
    has = m_p >= 2
    sV = (ss_v - sE * ((1 - 1 / m_p[has]) * inv_n_p[has]).sum()) / max((m_p[has] - 1).sum(), 1)
    ok = m_p >= 1
    err_p = sV[None, :] / m_p[ok][:, None] + sE[None, :] * (inv_n_p[ok] / m_p[ok] ** 2)[:, None]
    sP = mean_p[ok].var(0, ddof=1) - err_p.mean(0)
    return {"sP": sP, "sV": sV, "sE": sE, "codes": codes, "n_v": n_v, "p_of_v": p_of_v, "m_p": m_p}


def mean_error(sV, sE, groups):
    """Sai số trung bình (theo người) của trung bình mà MORPHCTL-01 dùng: groups = danh sách số quan sát theo từng video."""
    return np.mean([sV * np.sum((np.array(n) / np.sum(n)) ** 2) + sE / np.sum(n) for n in groups], 0)


def weighted_r(fu, vu, f_person, v_person, n_persons):
    """Tương quan Pearson trên mọi cặp (ảnh, giọng) cùng người, mỗi người nặng như nhau."""
    nf, nv = np.bincount(f_person, minlength=n_persons), np.bincount(v_person, minlength=n_persons)
    ok = (nf > 0) & (nv > 0)
    sf = np.stack([np.bincount(f_person, weights=fu[:, j], minlength=n_persons) for j in range(fu.shape[1])], 1)
    sv = np.stack([np.bincount(v_person, weights=vu[:, j], minlength=n_persons) for j in range(vu.shape[1])], 1)
    w_f, w_v = 1 / np.maximum(nf, 1), 1 / np.maximum(nv, 1)
    mf = (sf[ok] * w_f[ok, None]).mean(0)            # trung bình có trọng số (mỗi người một phiếu)
    mv = (sv[ok] * w_v[ok, None]).mean(0)
    qf = np.stack([np.bincount(f_person, weights=(fu[:, j] - mf[j]) ** 2, minlength=n_persons) for j in range(fu.shape[1])], 1)
    qv = np.stack([np.bincount(v_person, weights=(vu[:, j] - mv[j]) ** 2, minlength=n_persons) for j in range(vu.shape[1])], 1)
    cov = ((sf[ok] * w_f[ok, None] - mf) * (sv[ok] * w_v[ok, None] - mv)).mean(0)
    return cov / np.sqrt((qf[ok] * w_f[ok, None]).mean(0) * (qv[ok] * w_v[ok, None]).mean(0))


def others(rng, n, i):
    """N_NEG47 chỉ số khác i trong range(n), không lặp."""
    j = rng.choice(n - 1, N_NEG47, replace=False)
    return j + (j >= i)


def sim_eer(r_by_gender, rng):
    """Mô hình Gauss: 5 trục độc lập, tương quan r, chấm cos, 10 người sai cùng giới; EER gộp hai giới."""
    out = []
    for rep in range(N_SIM47):
        ys, sc = [], []
        for r, n in r_by_gender:
            r = np.clip(np.asarray(r, float), -0.999, 0.999)
            u = rng.standard_normal((n, len(r)))
            v = r * u + np.sqrt(1 - r ** 2) * rng.standard_normal((n, len(r)))
            un, vn = unit_rows(u)[0], unit_rows(v)[0]
            for i in range(n):
                js = np.r_[i, others(rng, n, i)]
                ys += [1] + [0] * N_NEG47
                sc += list(vn[js] @ un[i])
        out.append(eer(np.array(sc), np.array(ys)))
    return float(np.mean(out)), float(np.std(out))


def pair_eer_mean(fz, vz, male, rng):
    ys, sc = [], []
    for g in (True, False):
        idx = np.flatnonzero(male == g)
        fu, vu = unit_rows(fz[idx])[0], unit_rows(vz[idx])[0]
        for a in range(len(idx)):
            js = np.r_[a, others(rng, len(idx), a)]
            ys += [1] + [0] * N_NEG47
            sc += list(vu[js] @ fu[a])
    return eer(np.array(sc), np.array(ys))


def pair_eer_single(F, V, male, rng):
    """Mỗi người N_DRAW47 lần: một quan sát mặt, một đoạn giọng của chính người đó ở video khác, mỗi người sai một đoạn ngẫu nhiên."""
    (fp, fv, fz), (vp, vv, vz) = F, V
    f_by = pd.Series(np.arange(len(fp))).groupby(fp).apply(np.asarray).to_dict()
    v_by = pd.Series(np.arange(len(vp))).groupby(vp).apply(np.asarray).to_dict()
    fu, vu = unit_rows(fz)[0], unit_rows(vz)[0]
    ys, sc = [], []
    for g in (True, False):
        people = np.array([p for p in np.flatnonzero(male == g) if p in f_by and p in v_by])
        for pos, p in enumerate(people):
            for _ in range(N_DRAW47):
                i = rng.choice(f_by[p])
                own = [j for j in v_by[p] if vv[j] != fv[i]]
                if not own:
                    continue
                negs = people[others(rng, len(people), pos)]
                js = [rng.choice(own)] + [rng.choice(v_by[q]) for q in negs]
                ys += [1] + [0] * N_NEG47
                sc += list(vu[js] @ fu[i])
    return eer(np.array(sc), np.array(ys))


RES47 = {"video_b": {"anh": len(jobs_b)}, "khoi": {}}
for xname, block in (("shape_z", "shape"), ("clip_z", "clip")):
    (fp, fv, fz), (vp, vv, vz) = observations(HE, "do", block)
    (tfp, _, tfz), (tvp, _, tvz) = observations(TR, "hoc", block)
    per_g, Fstd, Vstd = {}, [], []
    r_lists = {k: [] for k in ("mean", "true", "single_pred", "single_obs", "face_perfect", "voice_perfect")}
    um, vm = np.zeros((len(HE["p"]), 5)), np.zeros((len(HE["p"]), 5))
    for g in (True, False):
        mt, mh = TR["male"] == g, HE["male"] == g
        m = fit_rcca(TR[xname][mt], TR["voice_z"][mt], k=5)
        rows = np.flatnonzero(mh)
        n = len(rows)
        u_mean, v_mean = variates(m, HE[xname][mh], HE["voice_z"][mh])
        um[mh], vm[mh] = u_mean, v_mean
        remap = -np.ones(len(HE["p"]), int)
        remap[rows] = np.arange(n)
        kf, kv = remap[fp] >= 0, remap[vp] >= 0
        fpg, fvg, fu = remap[fp[kf]], fv[kf], (fz[kf] - m["mf"]) @ m["A"]
        vpg, vvg, vu = remap[vp[kv]], vv[kv], (vz[kv] - m["mv"]) @ m["B"]
        # độ lệch chuẩn của biến chính tắc ở mức một quan sát, đo trên người phần học (chuẩn hoá điểm cos mức đơn)
        tg_f, tg_v = TR["male"][tfp] == g, TR["male"][tvp] == g
        sd_f, sd_v = ((tfz[tg_f] - m["mf"]) @ m["A"]).std(0), ((tvz[tg_v] - m["mv"]) @ m["B"]).std(0)
        Fstd.append((fp[kf], fv[kf], fu / sd_f))
        Vstd.append((vp[kv], vv[kv], vu / sd_v))
        # theo từng người: chỉ số quan sát, số quan sát của video A trong trung bình người (cell 5), số đoạn giọng theo video
        f_by = pd.Series(np.arange(len(fpg))).groupby(fpg).apply(np.asarray).to_dict()
        v_by = pd.Series(np.arange(len(vpg))).groupby(vpg).apply(np.asarray).to_dict()
        Ps = [PERSON[key_of["do"][HE["p"][r]]] for r in rows]
        if block == "shape":
            nA = np.array([len(P["shapes"]) for P in Ps])
        else:
            nA = np.array([max(1, int(FEAT["face:clip"]["aux_ok"][P["items"]].sum())) for P in Ps])
        gv_p = [list(pd.Series(AV_V[P["voice"]]).value_counts().to_numpy()) for P in Ps]
        a_of = np.array([str(P["a"]) for P in Ps])
        empty = np.array([], int)

        def chain(sel):
            """Mọi đại lượng của chuỗi trên danh sách người `sel` (có thể lặp khi rút lại; mỗi bản sao là một người mới)."""
            fi = [f_by.get(p, empty) for p in sel]
            vi = [v_by.get(p, empty) for p in sel]
            fsel, vsel = np.concatenate(fi), np.concatenate(vi)
            fpn = np.repeat(np.arange(len(sel)), [len(x) for x in fi])
            vpn = np.repeat(np.arange(len(sel)), [len(x) for x in vi])
            Af = nested(fu[fsel], fpn, fvg[fsel], len(sel))
            Av = nested(vu[vsel], vpn, vvg[vsel], len(sel))
            rho1_f = Af["sP"] / (Af["sP"] + Af["sV"] + Af["sE"])
            rho1_v = Av["sP"] / (Av["sP"] + Av["sV"] + Av["sE"])
            rho_mf = Af["sP"] / (Af["sP"] + mean_error(Af["sV"], Af["sE"], [[nA[p]] for p in sel]))
            rho_mv = Av["sP"] / (Av["sP"] + mean_error(Av["sV"], Av["sE"], [gv_p[p] for p in sel]))
            r_m = axis_r(u_mean[sel], v_mean[sel])
            r_true = r_m / np.sqrt(np.clip(rho_mf * rho_mv, 1e-6, None))
            return dict(rho1_f=rho1_f, rho1_v=rho1_v, rho_mean_f=rho_mf, rho_mean_v=rho_mv, r_mean=r_m, r_true=r_true,
                        r_single_pred=r_true * np.sqrt(np.clip(rho1_f * rho1_v, 0, None)),
                        r_single_obs=weighted_r(fu[fsel], vu[vsel], fpn, vpn, len(sel)),
                        face_perfect=r_true * np.sqrt(np.clip(rho1_v, 0, None)), voice_perfect=r_true * np.sqrt(np.clip(rho1_f, 0, None)),
                        sP_f=Af["sP"], sV_f=Af["sV"], sE_f=Af["sE"], sP_v=Av["sP"], sV_v=Av["sV"], sE_v=Av["sE"])

        point = chain(np.arange(n))
        boots = [chain(arng.integers(0, n, n)) for _ in range(N_BOOT47)]
        diff = np.array([b["r_single_obs"].mean() - b["r_single_pred"].mean() for b in boots])
        has_b = np.zeros(n, bool)
        has_b[np.unique(fpg[fvg != a_of[fpg]])] = True
        per_g["nam" if g else "nu"] = {
            "n_do": int(n), "n_anh_mat": int(len(fpg)), "n_doan_giong": int(len(vpg)), "nguoi_co_video_B": int(has_b.sum()),
            **{k: np.round(v, 4).tolist() for k, v in point.items()},
            "ci95": {k: np.percentile([b[k] for b in boots], [2.5, 97.5], axis=0).round(4).tolist()
                     for k in ("rho1_f", "rho1_v", "r_true", "r_single_obs", "r_single_pred")},
            "diff_obs_pred_5truc": float(point["r_single_obs"].mean() - point["r_single_pred"].mean()),
            "diff_ci95": np.percentile(diff, [2.5, 97.5]).round(4).tolist()}
        for k in r_lists:
            r_lists[k].append((point[{"mean": "r_mean", "true": "r_true", "single_pred": "r_single_pred", "single_obs": "r_single_obs"}.get(k, k)], n))
    srng, prng = np.random.default_rng(SEED + 471), np.random.default_rng(SEED + 472)
    eers = {"sim_" + k: sim_eer(v, srng) for k, v in r_lists.items()}
    eers["obs_mean"] = pair_eer_mean(um, vm, HE["male"], prng)          # như MORPHCTL-01 (cos 5 biến của trung bình người)
    F_all = tuple(np.concatenate([f[i] for f in Fstd]) for i in range(3))
    V_all = tuple(np.concatenate([v[i] for v in Vstd]) for i in range(3))
    eers["obs_single"] = float(np.mean([pair_eer_single(F_all, V_all, HE["male"], prng) for _ in range(1 if SMOKE else 3)]))
    gap_true, gap_single = 50 - eers["sim_true"][0], 50 - eers["obs_single"]
    RES47["khoi"][block] = {"gioi": per_g, "eer": eers, "giu_lai": float(gap_single / gap_true) if gap_true > 0 else None}
    print(f"  {block}: EER trung bình người đo {eers['obs_mean']:.2f} / dự đoán {eers['sim_mean'][0]:.2f}; một lần quan sát đo "
          f"{eers['obs_single']:.2f} / dự đoán từ r đo {eers['sim_single_obs'][0]:.2f}, từ suy giảm {eers['sim_single_pred'][0]:.2f}; "
          f"người thật {eers['sim_true'][0]:.2f}; mặt hoàn hảo {eers['sim_face_perfect'][0]:.2f}, giọng hoàn hảo "
          f"{eers['sim_voice_perfect'][0]:.2f}; giữ lại {RES47['khoi'][block]['giu_lai']}", flush=True)
    for gname, d in per_g.items():
        print(f"    {gname}: ρ1 mặt {d['rho1_f']}, ρ1 giọng {d['rho1_v']}, r trung bình {d['r_mean']}, r thật {d['r_true']}, "
              f"r đơn đo {d['r_single_obs']} / dự đoán {d['r_single_pred']}; chênh {d['diff_obs_pred_5truc']:+.4f} {d['diff_ci95']}", flush=True)

A47 = RES47["khoi"]
RES47["luat"] = {
    "A1_chuoi_gauss_muc_don": {b: abs(A47[b]["eer"]["obs_single"] - A47[b]["eer"]["sim_single_obs"][0]) <= 2.0 for b in A47},
    "A2_cong_thuc_suy_giam": {b: all(abs(d["diff_obs_pred_5truc"]) <= 0.03 or d["diff_ci95"][0] <= 0 <= d["diff_ci95"][1]
                                     for d in A47[b]["gioi"].values()) for b in A47},
    "A3_giu_lai": {b: A47[b]["giu_lai"] for b in A47}}
print("luật:", RES47["luat"], flush=True)
json.dump(RES47, open(OUT / "atten_results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print(f"[done] ATTEN-01 [{time.time() - T0:.0f} s]", flush=True)
