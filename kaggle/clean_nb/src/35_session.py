# %% [markdown]
# # 35. SESSION-01: khớp mặt–giọng là người hay là phiên ghi
#
# Notebook đo theo luật ghi trước ở `Experiment/SESSION-01/README.md` (28/11), chỉ trên người phụ VoxCeleb2 / VoxBlink (đã lọc giọng Bengali theo người), chia 90 % học / 10 % giữ ra như notebook 33 / 34:
#
# - bộ khớp tương quan chính tắc có điều chuẩn trên chín khối đầu vào của LPCA, học trên cặp cùng video (`M_cung`) hoặc cặp khác video (`M_khac`);
# - bảng 2 × 2: cặp dương cùng video / khác video, cặp sai không khớp / khớp giới, nguồn và tuổi ước;
# - eGeMAPS (openSMILE) trên đoạn giọng của người giữ ra: độ tin cậy giữa hai video và phần dự đoán được từ mặt.
#
# Không học gì cho hệ, không dùng dev hay dữ liệu Evaluation. Đặc trưng người phụ chỉ nằm trong bộ nhớ; output chỉ có thống kê gộp (VoxBlink cấm phân phối lại).
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`. CPU và Internet (cài openSMILE). Đặt `SMOKE=1` để chạy thử (3 000 người phụ).

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình giữ nguyên của notebook 33 (danh sách encoder theo độ phủ, chín khối đầu vào của LPCA, số chiều giữ lại khi giảm chiều, số chiều chính tắc, mức điều chuẩn, cỡ các mẫu con) và thêm phần riêng của notebook này: mô hình ECAPA của SpeechBrain, công thức cố định của mạng hai tháp, số seed. Mục (ảnh mặt hoặc file giọng) được chia thành ba bảng: mục của người có nhãn (giọng tiếng Anh trước, giọng Hindi sau), mục của người phụ, và cặp thử OOF của notebook 09. Người phụ được chia cố định theo người như notebook 33: 90 % để học bộ khớp, 10 % giữ ra.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng mục và cặp thử", flush=True)
print("[boot] 35: SESSION-01, khớp mặt–giọng là người hay phiên", flush=True)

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
OUT = WORK / "session_out"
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
LOAD_FACE, LOAD_VOICE = LPCA_FACE, LPCA_VOICE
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
# ## Cell 4. Cặp học, cặp thử và bộ khớp
#
# Hai bộ khớp học trên cùng các mục mặt và cùng người của phần học; chỉ khác đoạn giọng ghép với ảnh: cùng video (`M_cung`) hoặc video khác của cùng người (`M_khac`). Ba cách chấm trên biến chính tắc đã chuẩn hoá theo phần học: cos, tích có trọng số ρ, và LLR Gauss theo từng trục.

# %%
print("[cell] 4. cặp học, cặp thử và bộ khớp", flush=True)
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
N_TRAIN, N_POS, N_NEG, MATCH_AGE, N_BOOT35, N_NULL = 150000, 4, 4, 5.0, 500, 200
if SMOKE:
    N_TRAIN, N_BOOT35, N_NULL = 20000, 50, 30
rng = np.random.default_rng(SEED + 35)


def other_video_voice(p, video):
    vids = [v for v in VPV.get(p, {}) if v != video]
    if not vids:
        return -1
    return int(rng.choice(VPV[p][vids[rng.integers(len(vids))]]))


ra = rows_aux[~rows_aux["held"].to_numpy()]
ra = ra[FACE_OK[ra["fi"].to_numpy()] & VOICE_OK[ra["vi"].to_numpy()]]
ra = ra.iloc[rng.permutation(len(ra))[: 3 * N_TRAIN]]
fi_tr, vi_same = ra["fi"].to_numpy(), ra["vi"].to_numpy()
vi_cross = np.array([other_video_voice(int(AF_P[f]), AF_V[f]) for f in fi_tr])
keep = np.flatnonzero(vi_cross >= 0)[:N_TRAIN]
fi_tr, vi_same, vi_cross = fi_tr[keep], vi_same[keep], vi_cross[keep]
F_tr = stack(FACE_KEYS, fi_tr)
print(f"cặp học: {len(fi_tr)} (cùng ảnh mặt cho hai bộ khớp), người {len(np.unique(AF_P[fi_tr]))}", flush=True)


def fit_matcher(V_tr):
    m = fit_rcca(F_tr, V_tr)
    u, v = variates(m, F_tr, V_tr)
    m["su"], m["sv"] = u.std(0), v.std(0)
    m["rho"] = np.clip(axis_r(u, v), -0.99, 0.99)
    return m


MATCHERS = {"M_cung": fit_matcher(stack(VOICE_KEYS, vi_same)), "M_khac": fit_matcher(stack(VOICE_KEYS, vi_cross))}
for k, m in MATCHERS.items():
    print(f"  {k}: ρ học trục 1–5 {np.round(m['rho'][:5], 3).tolist()}", flush=True)
del F_tr


def score_all(m, fi, vi):
    u, v = variates(m, stack(FACE_KEYS, fi), stack(VOICE_KEYS, vi))
    u, v, r = u / m["su"], v / m["sv"], m["rho"]
    cos = (u * v).sum(1) / np.sqrt((u ** 2).sum(1) * (v ** 2).sum(1))
    prod = (u * v * r).sum(1)
    llr = (-0.5 * np.log(1 - r ** 2) - (r ** 2 * (u ** 2 + v ** 2) - 2 * r * u * v) / (2 * (1 - r ** 2))).sum(1)
    return {"cos": cos, "tich": prod, "llr": llr}


# Cặp thử trên người giữ ra có ít nhất hai video
held_ok = [p for p in FPV if AUX_HELD[p] and p in VPV and len(set(FPV[p]) | set(VPV[p])) >= 2]
T = []                                # (mặt, giọng, người mặt, loại)
for p in held_ok:
    same_v = [v for v in FPV[p] if v in VPV[p]]
    for j in range(N_POS if same_v else 0):
        v = same_v[j % len(same_v)]
        T.append((int(rng.choice(FPV[p][v])), int(rng.choice(VPV[p][v])), p, "duong_cung"))
    pairs = [(a, b) for a in FPV[p] for b in VPV[p] if a != b]
    for j in range(N_POS if pairs else 0):
        a, b = pairs[rng.integers(len(pairs))]
        T.append((int(rng.choice(FPV[p][a])), int(rng.choice(VPV[p][b])), p, "duong_khac"))
held_arr = np.array(held_ok)
for p in held_ok:
    face_items = [i for v in FPV[p].values() for i in v]
    for q in rng.choice(held_arr[held_arr != p], N_NEG, replace=False):
        T.append((int(rng.choice(face_items)), int(rng.choice([i for v in VPV[q].values() for i in v])), p, "sai_khong_khop"))
    if AUX_HAS_GENDER[p] and np.isfinite(AUX_AGE_P[p]):
        cand = held_arr[(held_arr != p) & AUX_HAS_GENDER[held_arr] & (AUX_MALE[held_arr] == AUX_MALE[p]) &
                        (AUX_SRC[held_arr] == AUX_SRC[p]) & (np.abs(AUX_AGE_P[held_arr] - AUX_AGE_P[p]) <= MATCH_AGE)]
        for q in rng.choice(cand, min(N_NEG, len(cand)), replace=False):
            T.append((int(rng.choice(face_items)), int(rng.choice([i for v in VPV[q].values() for i in v])), p, "sai_khop"))
T = pd.DataFrame(T, columns=["fi", "vi", "p", "kind"])
KIND = T["kind"].to_numpy()
TP = T["p"].to_numpy()
SC = {m: score_all(MATCHERS[m], T["fi"].to_numpy(), T["vi"].to_numpy()) for m in MATCHERS}
print(f"người giữ ra dùng được {len(held_ok)} | cặp thử:", T["kind"].value_counts().to_dict(), f"[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 5. Bảng 2 × 2, khoảng tin cậy và phép hoán vị
#
# EER và AUC của từng ô {dương cùng / khác video} × {sai không khớp / khớp}. Hiệu giữa các ô tính khoảng tin cậy 95 % bằng rút lại người mặt (trọng số Poisson, 500 lần, cùng bộ mẫu cho mọi hiệu). Ô khó nhất (dương khác video, sai khớp) so với null: thay giọng của cặp dương bằng giọng của một người giữ ra khác cùng nguồn, giới, nhóm tuổi 10 năm.

# %%
print("[cell] 5. bảng 2 × 2, khoảng tin cậy và phép hoán vị", flush=True)


def sel(pos, neg):
    return np.flatnonzero((KIND == pos) | (KIND == neg))


def w_eer(s, y, w):
    o = np.argsort(-s)
    s, y, w = s[o], y[o], w[o]
    tp, fp = np.cumsum(w * y), np.cumsum(w * (1 - y))
    tpr, fpr = tp / tp[-1], fp / fp[-1]
    i = np.argmin(np.abs((1 - tpr) - fpr))
    return 100 * float(((1 - tpr[i]) + fpr[i]) / 2)


CELLS = [(a, b) for a in ("duong_cung", "duong_khac") for b in ("sai_khong_khop", "sai_khop")]
rows = []
for mname in MATCHERS:
    for sname in ("cos", "tich", "llr"):
        for pos, neg in CELLS:
            ix = sel(pos, neg)
            y = (KIND[ix] == pos).astype(int)
            rows.append({"bo_khop": mname, "cach_cham": sname, "duong": pos, "sai": neg, "n": len(ix),
                         "EER": eer(SC[mname][sname][ix], y), "AUC": float(roc_auc_score(y, SC[mname][sname][ix]))})
TABLE = pd.DataFrame(rows)
TABLE.to_csv(OUT / "session_2x2.csv", index=False)
print(TABLE.pivot_table(index=["bo_khop", "cach_cham"], columns=["duong", "sai"], values="EER").round(2).to_string(), flush=True)

CONTRASTS = {     # tên: (ô A, ô B), hiệu = EER(A) − EER(B); ô = (bộ khớp, cách chấm, dương, sai)
    "P1_khac_tru_cung_Mcung_llr": (("M_cung", "llr", "duong_khac", "sai_khong_khop"), ("M_cung", "llr", "duong_cung", "sai_khong_khop")),
    "P1_khac_tru_cung_Mkhac_llr": (("M_khac", "llr", "duong_khac", "sai_khong_khop"), ("M_khac", "llr", "duong_cung", "sai_khong_khop")),
    "P2_Mkhac_tru_Mcung_duongkhac": (("M_khac", "llr", "duong_khac", "sai_khong_khop"), ("M_cung", "llr", "duong_khac", "sai_khong_khop")),
    "P2_Mkhac_tru_Mcung_kho": (("M_khac", "llr", "duong_khac", "sai_khop"), ("M_cung", "llr", "duong_khac", "sai_khop")),
    "P3_khop_tru_khongkhop_Mcung": (("M_cung", "llr", "duong_khac", "sai_khop"), ("M_cung", "llr", "duong_khac", "sai_khong_khop")),
    "P3_khop_tru_khongkhop_Mkhac": (("M_khac", "llr", "duong_khac", "sai_khop"), ("M_khac", "llr", "duong_khac", "sai_khong_khop")),
    "P6_llr_tru_tich": (("M_cung", "llr", "duong_cung", "sai_khong_khop"), ("M_cung", "tich", "duong_cung", "sai_khong_khop")),
    "P6_tich_tru_cos": (("M_cung", "tich", "duong_cung", "sai_khong_khop"), ("M_cung", "cos", "duong_cung", "sai_khong_khop")),
    "P6_llr_tru_cos": (("M_cung", "llr", "duong_cung", "sai_khong_khop"), ("M_cung", "cos", "duong_cung", "sai_khong_khop")),
}


def cell_eer_w(c, w_person):
    m, s, pos, neg = c
    ix = sel(pos, neg)
    return w_eer(SC[m][s][ix], (KIND[ix] == pos).astype(float), w_person[TP[ix]])


ones = np.ones(len(aux_persons))
point = {k: cell_eer_w(a, ones) - cell_eer_w(b, ones) for k, (a, b) in CONTRASTS.items()}
boot = {k: [] for k in CONTRASTS}
brng = np.random.default_rng(SEED + 351)
for _ in range(N_BOOT35):
    w = brng.poisson(1.0, len(aux_persons)).astype(float)
    for k, (a, b) in CONTRASTS.items():
        boot[k].append(cell_eer_w(a, w) - cell_eer_w(b, w))
CI = {k: {"diem": point[k], "ci_duoi": float(np.percentile(boot[k], 2.5)), "ci_tren": float(np.percentile(boot[k], 97.5))}
      for k in CONTRASTS}
for k, v in CI.items():
    print(f"  {k}: {v['diem']:+.2f} [{v['ci_duoi']:+.2f}, {v['ci_tren']:+.2f}]", flush=True)

# Null cho ô dương khác video × sai khớp
pos_ix = np.flatnonzero(KIND == "duong_khac")
neg_ix = np.flatnonzero(KIND == "sai_khop")
age_bin = np.where(np.isfinite(AUX_AGE_P), np.floor(np.nan_to_num(AUX_AGE_P) / 10), -1)
stratum = {p: (AUX_SRC[p], bool(AUX_MALE[p]) if AUX_HAS_GENDER[p] else None, age_bin[p]) for p in held_ok}
by_stratum = {}
for p, st in stratum.items():
    by_stratum.setdefault(st, []).append(p)
voice_any = {p: [i for v in VPV[p].values() for i in v] for p in held_ok}
NULL = {}
for mname in MATCHERS:
    s_neg = SC[mname]["llr"][neg_ix]
    real = float(roc_auc_score(np.r_[np.ones(len(pos_ix)), np.zeros(len(neg_ix))], np.r_[SC[mname]["llr"][pos_ix], s_neg]))
    nrng = np.random.default_rng(SEED + 352)
    vals = []
    for _ in range(N_NULL):
        perm = {}
        for st, ps in by_stratum.items():
            for p, q in zip(ps, nrng.permutation(ps)):
                perm[p] = q
        vi_null = np.array([int(nrng.choice(voice_any[perm[p]])) for p in TP[pos_ix]])
        s_pos = score_all(MATCHERS[mname], T["fi"].to_numpy()[pos_ix], vi_null)["llr"]
        vals.append(roc_auc_score(np.r_[np.ones(len(pos_ix)), np.zeros(len(neg_ix))], np.r_[s_pos, s_neg]))
    vals = np.array(vals)
    NULL[mname] = {"auc_that": real, "auc_null_tb": float(vals.mean()), "auc_null_p95": float(np.percentile(vals, 95)),
                   "p": float((1 + (vals >= real).sum()) / (1 + len(vals)))}
    print(f"  null {mname}: AUC thật {real:.4f}, null trung bình {vals.mean():.4f}, p {NULL[mname]['p']:.4f}", flush=True)
print(f"[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 6. eGeMAPS: độ tin cậy giữa hai video và phần dự đoán được từ mặt
#
# openSMILE eGeMAPSv02 (88 chiều mức câu nói) trên 2 video × 2 đoạn giọng của tối đa 2 000 người giữ ra. ICC(1) giữa trung bình của hai video, từng chiều. Mặt → eGeMAPS: ridge từ ba khối mặt (trung bình ảnh của video a) tới 10 thành phần chính của eGeMAPS, 5 phần theo người; đích là đoạn giọng cùng video a hoặc video b.

# %%
print("[cell] 6. eGeMAPS: độ tin cậy giữa hai video và phần dự đoán được từ mặt", flush=True)
import subprocess, sys
from concurrent.futures import ProcessPoolExecutor
try:
    import opensmile
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "opensmile"], check=True)
    import opensmile
import soundfile as sf
N_EG_PERSONS = 100 if SMOKE else 2000
F0_NAME = "F0semitoneFrom27.5Hz_sma3nz_amean"


def find_media_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


TRAIN_BASE = find_media_base("train")
_SMILE = {}


def egemaps(rel):
    if "s" not in _SMILE:
        _SMILE["s"] = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    try:
        wave, rate = sf.read(str(TRAIN_BASE / rel), dtype="float32", always_2d=True)
        wave = wave.mean(1)
        if len(wave) < rate // 2 or not np.isfinite(wave).all():
            return None
        return _SMILE["s"].process_signal(wave, rate).to_numpy()[0].astype(np.float32)
    except Exception:
        return None


erng = np.random.default_rng(SEED + 353)
eg_persons = [p for p in held_ok if len(VPV[p]) >= 2]
eg_persons = [eg_persons[i] for i in np.sort(erng.choice(len(eg_persons), min(N_EG_PERSONS, len(eg_persons)), replace=False))]
plan = []                              # (người, video a, video b, [đoạn a], [đoạn b])
for p in eg_persons:
    vids = sorted(VPV[p], key=lambda v: (-(v in FPV[p]), -len(VPV[p][v]), v))[:2]
    a, b = vids
    plan.append((p, a, b, list(erng.choice(VPV[p][a], min(2, len(VPV[p][a])), replace=False)),
                 list(erng.choice(VPV[p][b], min(2, len(VPV[p][b])), replace=False))))
clips = sorted({int(i) for row in plan for i in row[3] + row[4]})
rels = AUX_VOICE["relpath"].iloc[clips].tolist()
t = time.time()
with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
    feats = list(ex.map(egemaps, rels, chunksize=16))
EG_NAMES = list(opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                feature_level=opensmile.FeatureLevel.Functionals).feature_names)
EG = {c: f for c, f in zip(clips, feats) if f is not None}
print(f"eGeMAPS: {len(EG)}/{len(clips)} đoạn trích được, {len(EG_NAMES)} chiều [{time.time() - t:.0f} s]", flush=True)

allx = np.stack(list(EG.values()))
eg_mu, eg_sd = allx.mean(0), allx.std(0) + 1e-6


def vmean(items):
    x = [EG[int(i)] for i in items if int(i) in EG]
    return (np.mean(x, 0) - eg_mu) / eg_sd if x else None


pairs_ab = [(p, a, b, vmean(ia), vmean(ib)) for p, a, b, ia, ib in plan]
pairs_ab = [r for r in pairs_ab if r[3] is not None and r[4] is not None]
XA, XB = np.stack([r[3] for r in pairs_ab]), np.stack([r[4] for r in pairs_ab])
rowm = (XA + XB) / 2
msb = 2 * rowm.var(0, ddof=1)
msw = ((XA - rowm) ** 2 + (XB - rowm) ** 2).sum(0) / len(XA)
ICC = (msb - msw) / (msb + msw)
icc_df = pd.DataFrame({"chieu": EG_NAMES, "icc1": ICC}).sort_values("icc1", ascending=False)
icc_df.to_csv(OUT / "egemaps_icc.csv", index=False)
f0_icc = float(ICC[EG_NAMES.index(F0_NAME)])
print(f"ICC(1) giữa hai video trên {len(XA)} người: trung vị {np.median(ICC):.3f}, F0 trung bình {f0_icc:.3f}", flush=True)
print(icc_df.head(8).round(3).to_string(index=False), flush=True)

# Mặt → eGeMAPS
pca_eg = PCA(n_components=10, random_state=0).fit(allx / eg_sd - eg_mu / eg_sd)
rows_face = [(p, a, ya, yb) for p, a, b, ya, yb in pairs_ab if a in FPV[p]]
Xf = np.stack([stack(FACE_KEYS, np.array(FPV[p][a])).mean(0) for p, a, _, _ in rows_face])
Ya = pca_eg.transform(np.stack([r[2] for r in rows_face]))
Yb = pca_eg.transform(np.stack([r[3] for r in rows_face]))
kf = KFold(5, shuffle=True, random_state=0)
R2 = {}
for name, Y in (("cung_video", Ya), ("khac_video", Yb)):
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-1, 5, 13)), StandardScaler().fit_transform(Xf), Y, cv=kf)
    per = np.array([r2_score(Y[:, j], pred[:, j]) for j in range(Y.shape[1])])
    R2[name] = {"r2_tb": float(per.mean()), "r2_theo_phuong_sai": float(r2_score(Y, pred, multioutput="variance_weighted")),
                "r2_tung_thanh_phan": np.round(per, 4).tolist()}
    print(f"  mặt → eGeMAPS {name}: R² trung bình {per.mean():.4f}, theo phương sai {R2[name]['r2_theo_phuong_sai']:.4f}", flush=True)
print(f"người có ảnh ở video a: {len(rows_face)} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 7. Ghi kết quả và đối chiếu dự đoán
#
# Output chỉ có số gộp: bảng 2 × 2, các hiệu kèm khoảng tin cậy, null, ICC từng chiều eGeMAPS (không có giá trị của từng người), R² mặt → eGeMAPS.

# %%
print("[cell] 7. ghi kết quả và đối chiếu dự đoán", flush=True)
P_CHECK = {
    "P1": CI["P1_khac_tru_cung_Mcung_llr"]["diem"] >= 1.0 and CI["P1_khac_tru_cung_Mcung_llr"]["ci_duoi"] > 0,
    "P2": 0 < -CI["P2_Mkhac_tru_Mcung_duongkhac"]["diem"] < 1.0,
    "P3": CI["P3_khop_tru_khongkhop_Mcung"]["diem"] >= 8 and NULL["M_cung"]["auc_that"] > 0.5 and NULL["M_cung"]["p"] < 0.005,
    "P4": float(np.median(ICC)) < 0.5 and f0_icc > 0.6,
    "P5": R2["khac_video"]["r2_tb"] < R2["cung_video"]["r2_tb"] and R2["khac_video"]["r2_tb"] <= 0.08,
    "P6": abs(CI["P6_llr_tru_tich"]["diem"]) <= 0.3 and CI["P6_tich_tru_cos"]["diem"] < 0 and CI["P6_llr_tru_cos"]["diem"] < 0,
}
RES = {"smoke": SMOKE, "n_cap_hoc": int(len(fi_tr)), "n_nguoi_giu_ra": len(held_ok), "cap_thu": T["kind"].value_counts().to_dict(),
       "rho_hoc": {k: np.round(m["rho"][:10], 4).tolist() for k, m in MATCHERS.items()},
       "bang_2x2": TABLE.to_dict("records"), "hieu": CI, "null_o_kho": NULL,
       "egemaps": {"n_nguoi": int(len(XA)), "n_doan": len(EG), "icc_trung_vi": float(np.median(ICC)), "icc_f0_tb": f0_icc,
                   "icc_tu_phan_vi": np.percentile(ICC, [10, 25, 50, 75, 90]).round(4).tolist(),
                   "mat_sang_egemaps": R2, "n_nguoi_co_anh": len(rows_face)},
       "du_doan": {k: bool(v) for k, v in P_CHECK.items()}, "thoi_gian_s": round(time.time() - T0)}
(OUT / "session_results.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps(RES["du_doan"], ensure_ascii=False), flush=True)
print(f"ALL CELLS OK [{time.time() - T0:.0f} s]", flush=True)
