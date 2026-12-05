# %% [markdown]
# # 33. FEATATLAS-01: bản đồ đặc trưng của mọi encoder
#
# Notebook này mô tả 22 encoder mặt và giọng của dự án theo bốn mặt: nguồn gốc, đặc điểm của không gian đặc trưng, thuộc tính chứa trong đặc trưng, và đóng góp vào việc khớp mặt với giọng. Sau đó nó đo xem ghép nhiều encoder có lợi vì các encoder bù nhau hay vì lấy trung bình nhiễu của cùng một thông tin. Luật ghi trước: `Experiment/FEATATLAS-01/README.md` (28/11). Notebook không học encoder nào và chỉ dùng người train: 196 người có nhãn theo fold của notebook 09, người phụ VoxCeleb2 và VoxBlink, giọng Hindi của người MAV-Celeb v2 thuộc train.
#
# Bộ khớp dùng trong mọi phép đo đóng góp là tương quan chính tắc có điều chuẩn (ridge canonical correlation analysis), bản tuyến tính có lời giải đóng của bộ chiếu cặp LPCA. Vì vậy "đóng góp" ở đây là đóng góp tuyến tính.
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`, `flag2027-r01-adapt-p`, `flag2027-r01-hindi-p`, `flag2027-r01-hindifeats-p`, `flag2027-r01-streams-p`. CPU, khoảng 45–90 phút. Đặt `SMOKE=1` để chạy thử nhanh (3 000 người phụ, 25 % cặp thử).

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình ghi danh sách encoder theo độ phủ (phủ mọi nguồn hay chỉ người có nhãn), chín khối đầu vào của LPCA, số chiều giữ lại khi giảm chiều, số chiều chính tắc, mức điều chuẩn và cỡ các mẫu con. Mục (ảnh mặt hoặc file giọng) được chia thành ba bảng: mục của người có nhãn (giọng tiếng Anh trước, giọng Hindi sau), mục của người phụ, và cặp thử OOF của notebook 09. Người phụ được chia cố định theo người: 90 % để học bộ khớp, 10 % giữ ra để ước hằng số chuẩn hoá điểm.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng mục và cặp thử", flush=True)
print("[boot] 33: FEATATLAS-01, bản đồ đặc trưng encoder", flush=True)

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
OUT = WORK / "atlas_out"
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
# ## Cell 3. Nguồn gốc
#
# Bảng tĩnh, lấy từ notebook 01–06 và `Experiment/REPRO-01/SPEC_PRODUCTION.md`: mô hình và phiên bản, kiến trúc, dữ liệu học trước, mục tiêu học, lớp lấy ra và tiền xử lý, số chiều, ai học phần nào. Cột "tiếng Bengali" chỉ nói dữ liệu học trước có thể chứa tiếng Bengali hay không; mọi phần do ta học đều dùng dữ liệu đã lọc. Mục đánh dấu "cần kiểm" là chỗ hai nguồn ghi khác nhau.

# %%
print("[cell] 3. nguồn gốc của từng encoder", flush=True)
ORIGIN = [
    ("face:vggface", "VGG-Face (vgg_face_dag)", "VGG-16", "VGGFace: 2,6 triệu ảnh, 2 622 người", "phân loại danh tính (softmax)", "fc7 sau ReLU", 4096, "không áp dụng", "đông cứng"),
    ("face:imagebind", "ImageBind-huge nhánh ảnh (bản sao HF PKU @40c7e2ad)", "ViT-H/14", "OpenCLIP ViT-H (LAION-2B), giữ đông cứng trong ImageBind", "đối chiếu ảnh–văn bản", "vector sau lớp chiếu", 1024, "không áp dụng", "đông cứng"),
    ("face:clip", "CLIP openai/clip-vit-large-patch14 @32bd6428", "ViT-L/14", "WIT: 400 triệu cặp ảnh–văn bản", "đối chiếu ảnh–văn bản", "vector ảnh sau lớp chiếu", 768, "không áp dụng", "đông cứng"),
    ("face:farl16", "FaRL-Base-Patch16-LAIONFace20M ep16", "ViT-B/16", "LAION-Face: 20 triệu cặp ảnh mặt–văn bản", "đối chiếu ảnh–văn bản + khôi phục ảnh bị che", "vector ảnh", 512, "không áp dụng", "đông cứng"),
    ("face:clipc5s", "CLIP-L + adapter LoRA C5s (notebook 04)", "ViT-L/14, LoRA hạng 16 ở khối 12–23", "người phụ VoxCeleb2 + VoxBlink (đã lọc)", "InfoNCE nhiều dương mặt → giọng [sam100p ‖ sam100f] + 0,5 × số hạng trong cùng giới, 4 600 bước", "vector ảnh", 768, "không (dữ liệu đã lọc)", "ta học adapter"),
    ("face:arcface", "insightface buffalo_l (notebook 06)", "ResNet (notebook 06 ghi ResNet-100; model zoo insightface ghi buffalo_l = ResNet-50 @ WebFace600K: cần kiểm)", "WebFace600K", "ArcFace (biên góc cộng)", "vector nhận dạng, ảnh căn 112 × 112 bằng SCRFD", 512, "không áp dụng", "đông cứng"),
    ("face:adaface", "AdaFace minchul/cvlface_adaface_ir101_webface12m", "IR-101", "WebFace12M", "AdaFace (biên thích nghi theo chất lượng ảnh)", "vector nhận dạng, ảnh căn 112 × 112", 512, "không áp dụng", "đông cứng"),
    ("face:age", "nateraw/vit-age-classifier @4b5acc34", "ViT-B/16", "FairFace (9 nhóm tuổi)", "phân loại nhóm tuổi", "[tuổi kỳ vọng, 9 xác suất]", 10, "không áp dụng", "đông cứng"),
    ("face:pmale", "hồi quy logistic trên ImageBind mặt (notebook 01)", "tuyến tính", "người train có nhãn", "phân loại giới", "xác suất là nam", 1, "không áp dụng", "ta học"),
    ("voice:ecapa_btc", "yangwang825/ecapa-tdnn-vox2 (Ban tổ chức)", "ECAPA-TDNN", "VoxCeleb2", "phân loại người nói biên góc cộng", "vector người nói", 192, "có thể", "đông cứng"),
    ("voice:whisper", "openai/whisper-large-v3 @06f233fe, encoder", "Transformer 32 lớp", "khoảng 5 triệu giờ đa ngôn ngữ (1 triệu giờ nhãn yếu + 4 triệu giờ nhãn giả)", "nhận dạng tiếng nói và dịch", "trung bình theo thời gian, 30 s đầu", 1280, "có", "đông cứng"),
    ("voice:sam", "MCplayer/voxblink2_samresnet100_ft (Hugging Face)", "SimAM-ResNet100", "VoxBlink2 rồi tinh chỉnh VoxCeleb2", "phân loại người nói biên lớn", "vector người nói, 60 s đầu", 256, "có thể", "đông cứng"),
    ("voice:sam100p", "WeSpeaker voxblink2_samresnet100 (ModelScope)", "SimAM-ResNet100", "VoxBlink2", "phân loại người nói biên lớn", "vector người nói", 256, "có thể", "đông cứng"),
    ("voice:sam100f", "WeSpeaker voxblink2_samresnet100_ft (ModelScope)", "SimAM-ResNet100", "VoxBlink2 rồi tinh chỉnh VoxCeleb2 (cùng tên mô hình với `sam`)", "phân loại người nói biên lớn", "vector người nói", 256, "có thể", "đông cứng"),
    ("voice:r221", "Wespeaker/wespeaker-voxceleb-resnet221-LM", "ResNet221", "VoxCeleb2, tinh chỉnh biên lớn", "phân loại người nói biên lớn", "vector người nói", 256, "có thể", "đông cứng"),
    ("voice:rn293", "WeSpeaker voxceleb_resnet293_LM (ModelScope)", "ResNet293", "VoxCeleb2, tinh chỉnh biên lớn", "phân loại người nói biên lớn", "vector người nói", 256, "có thể", "đông cứng"),
    ("voice:ecapa1024", "WeSpeaker voxceleb_ECAPA1024_LM (ModelScope)", "ECAPA-TDNN 1 024 kênh", "VoxCeleb2, tinh chỉnh biên lớn", "phân loại người nói biên lớn", "vector người nói", 192, "có thể", "đông cứng"),
    ("voice:imagebind", "ImageBind-huge nhánh âm thanh", "ViT trên phổ mel 128 × 204 (đoạn 2 s)", "AudioSet (cặp âm thanh–khung hình video)", "InfoNCE âm thanh–ảnh", "trung bình 3 đoạn", 1024, "có thể", "đông cứng"),
    ("voice:imagebind_full", "ImageBind-huge nhánh âm thanh", "như trên", "như trên", "như trên", "trung bình mọi đoạn 2 s", 1024, "có thể", "đông cứng"),
    ("voice:imagebind_c1", "ImageBind âm thanh + LoRA C1 (notebook 05)", "LoRA hạng 8 ở lớp chú ý", "VoxCeleb2 + MAV-Celeb v1 / v2 train (đã lọc)", "InfoNCE đối xứng với ImageBind mặt trung bình theo người, 1 200 bước", "trung bình 3 đoạn", 1024, "không (dữ liệu đã lọc)", "ta học LoRA"),
    ("voice:ecapa_sb192", "speechbrain/spkrec-ecapa-voxceleb", "ECAPA-TDNN", "VoxCeleb1 + VoxCeleb2", "phân loại người nói biên góc cộng", "vector người nói", 192, "có thể", "đông cứng"),
    ("voice:ecapa_sb6144", "speechbrain/spkrec-ecapa-voxceleb", "ECAPA-TDNN", "VoxCeleb1 + VoxCeleb2", "phân loại người nói biên góc cộng", "đầu ra lớp gộp thống kê có chú ý (trung bình ‖ độ lệch chuẩn)", 6144, "có thể", "đông cứng"),
    ("voice:age_gender", "audeering/wav2vec2-large-robust-24-ft-age-gender @bad2737f", "wav2vec2-large-robust, 24 lớp", "học trước tự giám sát (Libri-Light, CommonVoice, Switchboard, Fisher); tinh chỉnh tuổi, giới (theo thẻ mô hình)", "hồi quy tuổi + phân loại giới", "[100 × tuổi, p(nữ), p(nam), p(trẻ em)]", 4, "có thể", "đông cứng"),
]
origin = pd.DataFrame(ORIGIN, columns=["encoder", "model", "architecture", "pretraining_data", "objective", "output", "dim", "bengali_in_pretraining", "who_trained"])
origin.to_csv(OUT / "origin.csv", index=False)
print(origin[["encoder", "architecture", "dim", "who_trained"]].to_string(index=False), flush=True)

# %% [markdown]
# ## Cell 4. Nạp đặc trưng từng encoder
#
# Mỗi encoder được nạp một lần, rồi làm ngay các việc cần đặc trưng thô trước khi giảm chiều:
#
# - Đặc điểm hình học trên 10 000 mục người có nhãn (giọng tiếng Anh).
# - Danh tính trong cùng miền: EER giữa cặp cùng người khác video và cặp khác người cùng giới; chỉ số phiên trên người MAV-Celeb.
# - Vector trung bình theo người (đặc trưng thô, chuẩn hoá lại độ dài) cho láng giềng chung và CKA giữa hai miền.
# - Mẫu 3 000 mục cho CKA trong cùng miền.
#
# Sau đó giảm chiều xuống 128: encoder phủ mọi nguồn học phân tích thành phần chính trên 30 000 mục người phụ, encoder chỉ có trên người có nhãn học trên mục có nhãn (không dùng nhãn). Đặc trưng thuộc tính (tuổi mặt, xác suất nam từ mặt, tuổi và giới từ giọng) được chuẩn hoá theo cột.

# %%
print("[cell] 4. nạp đặc trưng từng encoder: đặc điểm, danh tính trong miền, giảm chiều", flush=True)
rng = np.random.default_rng(SEED + 2)
GEOM_IDX = {k: np.sort(rng.choice(N_LAB[k], min(N_GEOM, N_LAB[k]), replace=False)) for k in ("face", "voice")}
CKA_IDX = {k: np.sort(rng.choice(N_LAB[k], min(N_CKA, N_LAB[k]), replace=False)) for k in ("face", "voice")}
PCA_FIT_IDX = {k: np.sort(rng.choice(len(AUX_ITEMS[k]), min(N_PCA_FIT, len(AUX_ITEMS[k])), replace=False)) for k in ("face", "voice")}
PAIRS = {k: sample_pairs(ITEMS[k].iloc[:N_LAB[k]].reset_index(drop=True), N_PAIRS, rng) for k in ("face", "voice")}
print("cặp trong miền:", {k: {n: len(v) for n, v in p.items() if n != "mav_dv"} for k, p in PAIRS.items()}, flush=True)

ENCODERS = ([("face", n, "all") for n in FACE_ALL] + [("face", n, "lab") for n in FACE_LAB] +
            [("voice", n, "all") for n in VOICE_ALL] + [("voice", n, "lab") for n in VOICE_LAB])
FEAT, GEOM, IDENT, CENT_RAW, CKA_RAW, MISSING = {}, [], [], {}, {}, []
geo_rng = np.random.default_rng(SEED + 3)
for kind, name, cover in ENCODERS:
    key, t = f"{kind}:{name}", time.time()
    items, nl, pidx = ITEMS[kind], N_LAB[kind], PIDX[kind]
    fmap = file_map(kind, name, items["relpath"].tolist())
    if not fmap:
        MISSING.append(key)
        print("  thiếu", key, flush=True)
        continue
    raw = read_rows(fmap, len(items))
    norms = np.linalg.norm(np.nan_to_num(raw), axis=1)
    U, ok = unit_rows(raw)
    del raw
    g = GEOM_IDX[kind][ok[GEOM_IDX[kind]]]
    GEOM.append({"encoder": key, "dim": U.shape[1], "valid": float(ok[:nl].mean()), **geometry(U[g], norms[g], pidx[g], geo_rng)})
    IDENT.append({"encoder": key, **identity_stats(U[:nl], ok[:nl], PAIRS[kind])})
    CENT_RAW[key] = renorm(group_mean(U[:nl], ok[:nl], pidx[:nl], len(PERSONS))[0])
    ci = CKA_IDX[kind]
    CKA_RAW[key] = np.where(ok[ci][:, None], U[ci], np.nan).astype(np.float32)
    if cover == "all":
        fit_rel = AUX_ITEMS[kind]["relpath"].iloc[PCA_FIT_IDX[kind]].tolist()
        Ufit, okfit = unit_rows(read_rows(file_map(kind, name, fit_rel), len(fit_rel)))
        pca = fit_pca(Ufit[okfit])
        del Ufit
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
    print(f"  {key}: {entry['dim']} chiều, hợp lệ {ok[:nl].mean():.3f}" + (f", Hindi {ok[nl:].mean():.3f}" if kind == "voice" and len(ok) > nl else "") +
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
VOICE_AGE_P = group_mean(voice_ag[:N_EN, :1], np.isfinite(voice_ag[:N_EN, 0]), PIDX["voice"][:N_EN], len(PERSONS))[0][:, 0]
ref_f, ref_v = np.ones(len(FACE_ITEMS), bool), np.arange(len(VOICE_ITEMS)) < N_EN
for key, X, ref in (("face:age", face_age, ref_f), ("voice:age_gender", voice_ag, ref_v)):
    Z, ok = standardize_cols(X, ref)
    FEAT[key] = {"lab": Z, "ok": ok, "kept": 1.0, "dim": X.shape[1], "cover": "lab", "attr": True}

# Tập khó: cặp sai cùng giới và chênh tuổi ước từ mặt dưới 5 năm; cặp dương giữ nguyên.
age_gap = np.abs(FACE_AGE_P[T_FP] - np.where(T_VP >= 0, FACE_AGE_P[np.maximum(T_VP, 0)], np.nan))
same_gender = trials["same_gender"].astype(bool).to_numpy()
HARD_IDX = [ix[(LABEL[ix] == 1) | (same_gender[ix] & (age_gap[ix] < 5))] for ix in (CELL_IDX[c] for c in OOF4)]
pd.DataFrame(GEOM).merge(pd.DataFrame(IDENT), on="encoder").to_csv(OUT / "geometry.csv", index=False)
print("tập khó (cặp còn lại mỗi ô):", [len(h) for h in HARD_IDX], "| thiếu:", MISSING, f"| {time.time() - T0:.0f} s", flush=True)
print(pd.DataFrame(GEOM).merge(pd.DataFrame(IDENT), on="encoder")[["encoder", "effective_rank", "anisotropy", "twonn_dim", "fisher_ratio", "identity_eer", "session_index"]].round(3).to_string(index=False), flush=True)

# %% [markdown]
# ## Cell 5. Thuộc tính
#
# Mọi đầu dò học chéo theo fold của notebook 09 (một người chỉ nằm trong một fold), đặc trưng đã giảm chiều và chuẩn hoá theo cột:
#
# - Giới: hồi quy logistic trên mục (tối đa 8 000 mục), AUC.
# - Tuổi: hồi quy ridge trên vector trung bình theo người, học và chấm riêng trong từng giới (vì ô "g" so người cùng giới), R² ngoài mẫu trung bình hai giới. Hai đích: tuổi ước từ mặt và tuổi ước từ giọng. Đích "chéo miền" (giọng đoán tuổi mặt, mặt đoán tuổi giọng) là phần liên quan tới việc khớp.
# - Nguồn dữ liệu: logistic nhiều lớp, độ chính xác cân bằng; 3 lớp cho mọi encoder, 5 lớp (thêm người phụ VoxCeleb2, VoxBlink) cho encoder phủ mọi nguồn.
# - Ngôn ngữ (giọng): tiếng Anh và tiếng Hindi của cùng người MAV-Celeb v2, AUC.
#
# Cuối cell là đầu dò tuổi cho người phụ (ridge từ CLIP mặt sang tuổi ước từ mặt, dùng ở Cell 7) và bộ khớp chỉ dùng thuộc tính.

# %%
print("[cell] 5. thuộc tính: giới, tuổi, nguồn, ngôn ngữ; bộ khớp chỉ dùng thuộc tính", flush=True)


def cv_predict(X, y, fold, kind):
    pred = np.full(len(y), np.nan) if kind != "multi" else np.empty(len(y), dtype=object)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        if len(np.unique(y[tr])) < 2 or te.sum() == 0:
            continue
        sc = StandardScaler().fit(X[tr])
        if kind == "ridge":
            pred[te] = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        else:
            m = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
            pred[te] = m.predict_proba(sc.transform(X[te]))[:, 1] if kind == "binary" else m.predict(sc.transform(X[te]))
    return pred


def r2(y, p):
    ok = np.isfinite(p) & np.isfinite(y)
    return float(1 - np.sum((y[ok] - p[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)) if ok.sum() > 5 else np.nan


def within_gender_r2(C, target):
    vals = []
    for male in (True, False):
        m = (P_MALE == male) & np.isfinite(C).all(1) & np.isfinite(target)
        vals.append(r2(target[m], cv_predict(C[m], target[m], P_FOLD[m], "ridge")))
    return float(np.mean(vals))


prng = np.random.default_rng(SEED + 4)
PROBE_IDX = {k: np.sort(prng.choice(N_LAB[k], min(N_PROBE, N_LAB[k]), replace=False)) for k in ("face", "voice")}
FOLD_VALUES = np.unique(P_FOLD)
AUX_FOLD = FOLD_VALUES[np.arange(len(aux_persons)) % len(FOLD_VALUES)]   # người phụ chia vòng tròn vào cùng các fold
v2_en = np.flatnonzero((VOICE_ITEMS["source"].iloc[:N_EN] == "mavceleb_v2").to_numpy())
hi_rows = np.arange(N_EN, len(VOICE_ITEMS))
ATTR = []
for key, e in FEAT.items():
    if e.get("attr"):
        continue
    kind = key.split(":")[0]
    Z, ok, pidx = e["lab"], e["ok"], PIDX[kind]
    row = {"encoder": key}
    ix = PROBE_IDX[kind][ok[PROBE_IDX[kind]]]
    row["gender_auc"] = float(roc_auc_score(P_MALE[pidx[ix]], cv_predict(Z[ix], P_MALE[pidx[ix]].astype(int), P_FOLD[pidx[ix]], "binary")))
    src = P_SOURCE[pidx[ix]]
    row["source3_bacc"] = float(balanced_accuracy_score(src, cv_predict(Z[ix], src, P_FOLD[pidx[ix]], "multi").astype(str)))
    C = group_mean(Z[:N_LAB[kind]], ok[:N_LAB[kind]], pidx[:N_LAB[kind]], len(PERSONS))[0]
    row["face_age_r2_within_gender"] = within_gender_r2(C, FACE_AGE_P)
    row["voice_age_r2_within_gender"] = within_gender_r2(C, VOICE_AGE_P)
    if e["cover"] == "all":
        Xs, ys, fs = [Z[ix]], [src], [P_FOLD[pidx[ix]]]
        for s in AUX:
            cand = np.flatnonzero((AUX_ITEMS[kind]["source"] == s).to_numpy() & e["aux_ok"])
            pick = prng.choice(cand, min(len(cand), N_PROBE // 2), replace=False)
            Xs.append(e["aux"][pick]); ys.append(np.full(len(pick), s)); fs.append(AUX_FOLD[AUX_PIDX[kind][pick]])
        X5, y5, f5 = np.vstack(Xs), np.concatenate(ys), np.concatenate(fs)
        row["source5_bacc"] = float(balanced_accuracy_score(y5, cv_predict(X5, y5, f5, "multi").astype(str)))
    if kind == "voice":
        en = v2_en[ok[v2_en]]
        hi = hi_rows[ok[hi_rows]]
        if len(hi) > 50:
            en = prng.choice(en, min(len(en), N_PROBE // 2), replace=False)
            hi = prng.choice(hi, min(len(hi), N_PROBE // 2), replace=False)
            rows_l = np.r_[en, hi]
            yl = np.r_[np.zeros(len(en)), np.ones(len(hi))].astype(int)
            row["language_auc"] = float(roc_auc_score(yl, cv_predict(Z[rows_l], yl, P_FOLD[pidx[rows_l]], "binary")))
    ATTR.append(row)
    print(f"  {key}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "encoder"), flush=True)
attributes = pd.DataFrame(ATTR)
attributes.to_csv(OUT / "attributes.csv", index=False)

# Đầu dò tuổi cho người phụ: ridge từ CLIP mặt (đã giảm chiều) sang tuổi ước từ mặt, học trên mục có nhãn.
clip = FEAT["face:clip"]
oka = clip["ok"] & np.isfinite(face_age[:, 0])
AGE_PROBE_R2 = r2(face_age[oka, 0], cv_predict(clip["lab"][oka], face_age[oka, 0], P_FOLD[PIDX["face"][oka]], "ridge"))
sc_age = StandardScaler().fit(clip["lab"][oka])
age_model = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(sc_age.transform(clip["lab"][oka]), face_age[oka, 0])
aux_age_item = np.full(len(AUX_FACE), np.nan)
aux_age_item[clip["aux_ok"]] = age_model.predict(sc_age.transform(clip["aux"][clip["aux_ok"]]))
AUX_AGE_P = group_mean(aux_age_item[:, None], np.isfinite(aux_age_item), AUX_PIDX["face"], len(aux_persons))[0][:, 0]

# Bộ khớp chỉ dùng thuộc tính: chính các điều kiện của bộ trộn, học chéo theo fold, riêng từng protocol.
pf, pv = face_pmale[TF, 0], voice_ag[TV, 2]
af, av = face_age[TF, 0], voice_ag[TV, 0]
X_att = np.c_[np.abs(pf - pv), np.abs(af - av), pf * pv + (1 - pf) * (1 - pv)]
ok_att = np.isfinite(X_att).all(1)
base = trials["cell"].isin(["v4_en", "en_ext"]).to_numpy()
prot = trials["protocol"].to_numpy()
attr_score = np.full(len(trials), np.nan)
for p in ("ng", "g"):
    for f in np.unique(T_FOLD):
        tr = base & ok_att & (prot == p) & (T_FOLD != f)
        te = ok_att & (prot == p) & (T_FOLD == f)
        if tr.sum() > 50 and te.sum():
            attr_score[te] = LogisticRegression(max_iter=2000).fit(X_att[tr], LABEL[tr]).decision_function(X_att[te])
ATTR_ONLY = cell_eers(attr_score)
print(f"đầu dò tuổi CLIP → tuổi mặt: R² {AGE_PROBE_R2:.3f} | bộ khớp chỉ thuộc tính: OOF4 {ATTR_ONLY['OOF4']:.2f}, HARD4 {ATTR_ONLY['HARD4']:.2f}",
      {k: round(v, 2) for k, v in ATTR_ONLY.items() if "/" in k}, f"| {time.time() - T0:.0f} s", flush=True)

# %% [markdown]
# ## Cell 6. Dư thừa giữa các encoder
#
# - CKA trong cùng miền: độ tương đồng hạt nhân tuyến tính không chệch trên 3 000 mục có đủ mọi encoder của miền (đặc trưng thô), kể cả đặc trưng thuộc tính tuổi.
# - CKA giữa hai miền: trên 196 vector trung bình theo người, mỗi encoder mặt với mỗi encoder giọng, thêm ba cột tham chiếu: giới (mã một nóng), tuổi ước từ mặt, tuổi ước từ giọng.
# - Phần riêng: 1 − R² khi dự đoán 64 thành phần đầu của một encoder từ 32 thành phần đầu của mọi encoder khác cùng miền (ridge, chéo theo fold).

# %%
print("[cell] 6. dư thừa: CKA trong miền, CKA giữa hai miền, phần riêng", flush=True)
for kind in ("face", "voice"):
    keys = [k for k in CKA_RAW if k.startswith(kind + ":")]
    attr = face_age[CKA_IDX[kind]] if kind == "face" else voice_ag[CKA_IDX[kind]]
    valid = np.all([np.isfinite(CKA_RAW[k]).all(1) for k in keys], 0) & np.isfinite(attr).all(1)
    grams = {k.split(":")[1]: gram(CKA_RAW[k][valid]) for k in keys}
    a = attr[valid]
    grams["age" if kind == "face" else "age_gender"] = gram((a - a.mean(0)) / (a.std(0) + 1e-6))
    M = cka_table(grams, grams)
    M.to_csv(OUT / f"cka_{kind}.csv")
    del grams
    print(f"  CKA {kind} trên {int(valid.sum())} mục:\n" + M.round(2).to_string(), flush=True)

fk = [k for k in CENT_RAW if k.startswith("face:")]
vk = [k for k in CENT_RAW if k.startswith("voice:")]
vp = np.all([np.isfinite(CENT_RAW[k]).all(1) for k in fk + vk], 0) & np.isfinite(FACE_AGE_P) & np.isfinite(VOICE_AGE_P)
ref = {"gioi": np.c_[P_MALE[vp], ~P_MALE[vp]].astype(np.float32), "tuoi_mat": ((FACE_AGE_P[vp] - FACE_AGE_P[vp].mean()) / FACE_AGE_P[vp].std())[:, None],
       "tuoi_giong": ((VOICE_AGE_P[vp] - VOICE_AGE_P[vp].mean()) / VOICE_AGE_P[vp].std())[:, None]}
rows_g = {k: gram(CENT_RAW[k][vp]) for k in fk} | {r: gram(ref[r]) for r in ("gioi", "tuoi_mat")}
cols_g = {k: gram(CENT_RAW[k][vp]) for k in vk} | {r: gram(ref[r]) for r in ("gioi", "tuoi_giong")}
CKA_CROSS = cka_table(rows_g, cols_g)
CKA_CROSS.to_csv(OUT / "cka_cross.csv")
print(f"  CKA giữa hai miền trên {int(vp.sum())} người:\n" + CKA_CROSS.round(3).to_string(), flush=True)

UNIQUE = []
for kind in ("face", "voice"):
    keys = [k for k in FEAT if k.startswith(kind + ":") and not FEAT[k].get("attr")]
    ci = CKA_IDX[kind]
    valid = np.all([FEAT[k]["ok"][ci] for k in keys], 0)
    rows_u = ci[valid]
    fold_u = P_FOLD[PIDX[kind][rows_u]]
    for k in keys:
        y = FEAT[k]["lab"][rows_u][:, :64]
        X = np.hstack([FEAT[o]["lab"][rows_u][:, :32] for o in keys if o != k])
        pred = np.full(y.shape, np.nan)
        for f in np.unique(fold_u):
            tr, te = fold_u != f, fold_u == f
            sc = StandardScaler().fit(X[tr])
            pred[te] = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        UNIQUE.append({"encoder": k, "r2_from_others": float(1 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()),
                       "unique": float(((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())})
unique = pd.DataFrame(UNIQUE)
unique.to_csv(OUT / "unique.csv", index=False)
print(unique.round(3).to_string(index=False), f"\n[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 7. Cấu trúc chung giữa mặt và giọng
#
# Câu hỏi Q5: mặt và giọng chung nhau bao nhiêu thông tin ở mức người, và còn bao nhiêu sau khi bỏ giới và tuổi.
#
# - Láng giềng chung: với mỗi người, 10 người gần nhất trong không gian mặt và 10 người gần nhất trong không gian giọng; điểm là tỉ lệ trùng trung bình. Mức ngẫu nhiên ước bằng 200 hoán vị người (hoán vị trong cùng giới với bản tìm láng giềng trong cùng giới). Làm trên 196 người có nhãn (đặc trưng thô) và trên 3 000 người phụ đang học (đặc trưng giảm chiều; với `clipc5s` là trong mẫu vì adapter học trên người phụ).
# - Tương quan chính tắc trên vector trung bình theo người: học trên người phụ đang học, đo tương quan từng chiều trên 196 người có nhãn. Chiều có nghĩa khi vượt phân vị 95 % của 200 hoán vị. Làm trước và sau khi bỏ phần tuyến tính theo [giới, tuổi, giới × tuổi].

# %%
print("[cell] 7. cấu trúc chung mặt-giọng: láng giềng chung, tương quan chính tắc mức người", flush=True)
knn_rng = np.random.default_rng(SEED + 5)
MK = []
face_keys = [k for k in CENT_RAW if k.startswith("face:")]
voice_keys = [k for k in CENT_RAW if k.startswith("voice:")]
vpl = np.all([np.isfinite(CENT_RAW[k]).all(1) for k in face_keys + voice_keys], 0)
gl = P_MALE[vpl].astype(int)
NB = {k: (knn_sets(CENT_RAW[k][vpl], KNN_K), knn_sets(CENT_RAW[k][vpl], KNN_K, gl)) for k in face_keys + voice_keys}
for f in face_keys:
    for v in voice_keys:
        for variant, gi, j in (("all", None, 0), ("same_gender", gl, 1)):
            obs = mknn(NB[f][j], NB[v][j])
            null = mknn_null(NB[f][j], NB[v][j], gi, N_PERM, knn_rng)
            MK.append({"set": "labelled", "face": f, "voice": v, "variant": variant, "mknn": obs, "null_mean": float(null.mean()),
                       "null_p95": float(np.percentile(null, 95)), "ratio": obs / max(null.mean(), 1e-9),
                       "p": float((np.sum(null >= obs) + 1) / (len(null) + 1))})

all_keys = [f"face:{n}" for n in FACE_ALL if f"face:{n}" in FEAT] + [f"voice:{n}" for n in VOICE_ALL if f"voice:{n}" in FEAT]
AUX_CENT = {k: group_mean(FEAT[k]["aux"], FEAT[k]["aux_ok"], AUX_PIDX[k.split(":")[0]], len(aux_persons))[0] for k in all_keys}
LAB_CENT = {k: group_mean(FEAT[k]["lab"][:N_LAB[k.split(":")[0]]], FEAT[k]["ok"][:N_LAB[k.split(":")[0]]],
                          PIDX[k.split(":")[0]][:N_LAB[k.split(":")[0]]], len(PERSONS))[0] for k in all_keys}
aux_valid = np.all([np.isfinite(AUX_CENT[k]).all(1) for k in all_keys], 0) & AUX_HAS_GENDER & np.isfinite(AUX_AGE_P)
pool = np.flatnonzero(aux_valid & ~AUX_HELD)
samp = np.sort(knn_rng.choice(pool, min(N_AUX_KNN, len(pool)), replace=False))
ga = AUX_MALE[samp].astype(int)
NBA = {k: (knn_sets(renorm(AUX_CENT[k][samp]), KNN_K), knn_sets(renorm(AUX_CENT[k][samp]), KNN_K, ga)) for k in all_keys}
for f in [k for k in all_keys if k.startswith("face:")]:
    for v in [k for k in all_keys if k.startswith("voice:")]:
        for variant, gi, j in (("all", None, 0), ("same_gender", ga, 1)):
            obs = mknn(NBA[f][j], NBA[v][j])
            null = mknn_null(NBA[f][j], NBA[v][j], gi, max(20, N_PERM // 4), knn_rng)
            MK.append({"set": "aux", "face": f, "voice": v, "variant": variant, "mknn": obs, "null_mean": float(null.mean()),
                       "null_p95": float(np.percentile(null, 95)), "ratio": obs / max(null.mean(), 1e-9),
                       "p": float((np.sum(null >= obs) + 1) / (len(null) + 1))})
mutual = pd.DataFrame(MK)
mutual.to_csv(OUT / "mutual_knn.csv", index=False)
print(mutual.groupby(["set", "variant"])["ratio"].describe().round(2).to_string(), flush=True)
print("cặp có tỉ lệ cao nhất (người có nhãn, trong cùng giới):\n" +
      mutual[(mutual["set"] == "labelled") & (mutual["variant"] == "same_gender")].nlargest(8, "ratio")[["face", "voice", "mknn", "ratio", "p"]].round(3).to_string(index=False), flush=True)

lab_valid = np.all([np.isfinite(LAB_CENT[k]).all(1) for k in all_keys], 0) & np.isfinite(FACE_AGE_P)
learn_p = np.flatnonzero(aux_valid & ~AUX_HELD)


def design(male, age):
    a = (age - 35.0) / 10.0
    return np.c_[np.ones(len(a)), male.astype(float), a, male * a]


def centroid_cca(fkeys, vkeys, resid, rng):
    Xa = np.hstack([AUX_CENT[k][learn_p] for k in fkeys]); Ya = np.hstack([AUX_CENT[k][learn_p] for k in vkeys])
    Xl = np.hstack([LAB_CENT[k][lab_valid] for k in fkeys]); Yl = np.hstack([LAB_CENT[k][lab_valid] for k in vkeys])
    if resid:
        Da, Dl = design(AUX_MALE[learn_p], AUX_AGE_P[learn_p]), design(P_MALE[lab_valid], FACE_AGE_P[lab_valid])
        Bx, By = np.linalg.lstsq(Da, Xa, rcond=None)[0], np.linalg.lstsq(Da, Ya, rcond=None)[0]
        Xa, Ya, Xl, Yl = Xa - Da @ Bx, Ya - Da @ By, Xl - Dl @ Bx, Yl - Dl @ By
    Z = np.hstack([Xa, Ya]).astype(np.float64)
    mean = Z.mean(0)
    C = np.cov(Z, rowvar=False)
    m = cca_from_cov(C, mean, np.arange(Xa.shape[1]), Xa.shape[1] + np.arange(Ya.shape[1]))
    a = (Xl - m["mx"]) @ m["A"]
    b = (Yl - m["my"]) @ m["B"]
    a = (a - a.mean(0)) / (a.std(0) + 1e-9)          # tương quan từng chiều đo trên 196 người có nhãn
    b = (b - b.mean(0)) / (b.std(0) + 1e-9)
    r = (a * b).mean(0)
    null = np.array([(a * b[rng.permutation(len(b))]).mean(0) for _ in range(N_PERM)])
    thr = np.percentile(null, 95, axis=0)
    return {"n_sig": int((r > thr).sum()), "shared": float((r ** 2).sum()), "shared_null": float((null ** 2).sum(1).mean()),
            "train_rho1": float(m["rho"][0]), "held_r1": float(r[0]), "held_r_top5": float(np.mean(r[:5])),
            "r": r, "thr": thr, "train_rho": m["rho"]}


SPEC = []
sets = {"LPCA": ([f"face:{n}" for n in LPCA_FACE], [f"voice:{n}" for n in LPCA_VOICE]),
        "ALL13": ([k for k in all_keys if k.startswith("face:")], [k for k in all_keys if k.startswith("voice:")])}
sets.update({f"{f.split(':')[1]}|{v.split(':')[1]}": ([f], [v]) for f in sets["ALL13"][0] for v in sets["ALL13"][1]})
for name, (fks, vks) in sets.items():
    for resid in (False, True):
        res = centroid_cca(fks, vks, resid, knn_rng)
        SPEC.append({"set": name, "residualized": resid, **{k: v for k, v in res.items() if k not in ("r", "thr", "train_rho")}})
        if name in ("LPCA", "ALL13"):
            pd.DataFrame({"dim": np.arange(1, len(res["r"]) + 1), "held_r": res["r"], "null_p95": res["thr"], "train_rho": res["train_rho"]}).to_csv(
                OUT / f"cca_dims_{name}_{'resid' if resid else 'raw'}.csv", index=False)
spectrum = pd.DataFrame(SPEC)
spectrum["excess_shared"] = spectrum["shared"] - spectrum["shared_null"]
spectrum.to_csv(OUT / "cca_spectrum.csv", index=False)
print(spectrum[spectrum["set"].isin(["LPCA", "ALL13"])].round(3).to_string(index=False), f"\n[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 8. Đóng góp, chế độ A: bộ khớp học trên người phụ
#
# Ma trận hiệp phương sai chung của 13 khối phủ mọi nguồn được tính một lần trên hàng ghép của người phụ đang học (mặt lấy ở video khác như LPCA). Mỗi bộ khớp sau đó chỉ cắt các khối cần dùng trong ma trận đó, nên lưới 40 cặp encoder, đủ 441 tập con của chín khối LPCA (cho giá trị Shapley chính xác) và các phép thêm, bỏ khối đều rẻ. Người có nhãn không bao giờ được học ở chế độ này, nên mọi fold đều là ngoài mẫu.
#
# Thước đo thay thế được kiểm với ABL-01: tương quan hạng giữa Δ khi bỏ từng khối ở đây và Δ khi bỏ khối ở mức đầu H6 của ABL-01.

# %%
print("[cell] 8. đóng góp, chế độ A: lưới cặp, Shapley chín khối LPCA, thêm và bỏ khối", flush=True)
LA = Layout([k for k in all_keys if k.startswith("face:")], [k for k in all_keys if k.startswith("voice:")])
AF, AV = LA.matrices("aux")
LF, LV = LA.matrices("lab")
AF_OK = {k: FEAT[k]["aux_ok"] for k in LA.fkeys}; AV_OK = {k: FEAT[k]["aux_ok"] for k in LA.vkeys}
LF_OK = {k: FEAT[k]["ok"] for k in LA.fkeys}; LV_OK = {k: FEAT[k]["ok"] for k in LA.vkeys}
ra = rows_aux[~rows_aux["held"]]
fi, vi = ra["fi"].to_numpy(), ra["vi"].to_numpy()
keep = np.all([AF_OK[k][fi] for k in LA.fkeys], 0) & np.all([AV_OK[k][vi] for k in LA.vkeys], 0)
nA, SA, QA = cov_sums(AF, AV, fi[keep], vi[keep])
CA_, MA_ = cov_from_sums(nA, SA, QA)
print(f"  hiệp phương sai chung: {nA} hàng người phụ, {CA_.shape[0]} cột [{time.time() - T0:.0f} s]", flush=True)


def score_A(fsel, vsel):
    m = fit_cca(CA_, MA_, LA, fsel, vsel)
    return m, pair_scores(m, LF, LV, LF_OK, LV_OK, TF, TV)


PAIR_A, SC_A, MODEL_A = [], {}, {}
for f in LA.fkeys:
    for v in LA.vkeys:
        m, s = score_A([f], [v])
        SC_A[(f, v)], MODEL_A[(f, v)] = s, m
        PAIR_A.append({"face": f, "voice": v, **cell_eers(s), "train_rho1": float(m["rho"][0]), "train_rho2_sum": float((m["rho"] ** 2).sum())})
pairs_A = pd.DataFrame(PAIR_A)
pairs_A.to_csv(OUT / "pairs_A.csv", index=False)
print(pairs_A.pivot(index="face", columns="voice", values="OOF4").round(2).to_string(), f"\n[{time.time() - T0:.0f} s]", flush=True)

PLAYERS = [f"face:{n}" for n in LPCA_FACE] + [f"voice:{n}" for n in LPCA_VOICE]
NFP, NP = len(LPCA_FACE), len(PLAYERS)
FULL = (1 << NP) - 1
ALL_F, ALL_V = (1 << NFP) - 1, FULL ^ ((1 << NFP) - 1)


def split_mask(S):
    return [PLAYERS[i] for i in range(NFP) if S >> i & 1], [PLAYERS[i] for i in range(NFP, NP) if S >> i & 1]


need = set()
for S in range(1 << NP):
    fs, vs = split_mask(S)
    if fs and vs and (not SMOKE or (S & ALL_V) == ALL_V or (S & ALL_F) == ALL_F):
        need.add(S)
VAL, SC9 = {}, {}
for j, S in enumerate(sorted(need)):
    fs, vs = split_mask(S)
    _, s = score_A(fs, vs)
    VAL[S] = oof4(s)
    if S == FULL or bin(FULL ^ S).count("1") == 1:
        SC9[S] = s
    if j % 50 == 0:
        print(f"  tập con {j}/{len(need)} [{time.time() - T0:.0f} s]", flush=True)
for S in range(1 << NP):
    fs, vs = split_mask(S)
    if not fs or not vs:
        VAL[S] = 50.0
SH = []
if len(VAL) == 1 << NP:
    phi = shapley(VAL, NP)
    SH += [{"kind": "joint", "block": b, "shapley": float(p)} for b, p in zip(PLAYERS, phi)]
vf = {fm: (VAL[fm | ALL_V] if fm else 50.0) for fm in range(1 << NFP)}
vv = {vm: (VAL[ALL_F | (vm << NFP)] if vm else 50.0) for vm in range(1 << (NP - NFP))}
SH += [{"kind": "face_given_all_voice", "block": b, "shapley": float(p)} for b, p in zip(PLAYERS[:NFP], shapley(vf, NFP))]
SH += [{"kind": "voice_given_all_face", "block": b, "shapley": float(p)} for b, p in zip(PLAYERS[NFP:], shapley(vv, NP - NFP))]
shap = pd.DataFrame(SH)
shap["share"] = shap["shapley"] / shap.groupby("kind")["shapley"].transform("sum")
shap.to_csv(OUT / "shapley.csv", index=False)
print(shap.round(3).to_string(index=False), flush=True)

BLK = []
s_full = SC9[FULL]
BLK.append({"regime": "A", "change": "9 khối LPCA", **cell_eers(s_full)})
for i, b in enumerate(PLAYERS):
    s = SC9[FULL ^ (1 << i)]
    lo, hi = delta_ci(s, s_full)
    BLK.append({"regime": "A", "change": f"bỏ {b}", "block": b, "delta": oof4(s) - VAL[FULL], "ci_lo": lo, "ci_hi": hi, **cell_eers(s)})
for e in EXTRA_A:
    if e not in LA.fkeys + LA.vkeys:
        continue
    fs, vs = split_mask(FULL)
    _, s = score_A(fs + [e] if e.startswith("face:") else fs, vs + [e] if e.startswith("voice:") else vs)
    lo, hi = delta_ci(s, s_full)
    BLK.append({"regime": "A", "change": f"thêm {e}", "block": e, "delta": oof4(s) - VAL[FULL], "ci_lo": lo, "ci_hi": hi, **cell_eers(s)})
m13, s13 = score_A(LA.fkeys, LA.vkeys)
lo, hi = delta_ci(s13, s_full)
BLK.append({"regime": "A", "change": "13 khối phủ mọi nguồn", "delta": oof4(s13) - VAL[FULL], "ci_lo": lo, "ci_hi": hi, **cell_eers(s13)})
drop = {r["block"]: r["delta"] for r in BLK if r["change"].startswith("bỏ ")}
PROXY_RHO = float(spearmanr([drop[b] for b in PLAYERS], [ABL_H6[b] for b in PLAYERS]).correlation)
print(pd.DataFrame(BLK)[["change", "delta", "ci_lo", "ci_hi", "OOF4", "HARD4", "Hi-En(v2)"]].round(2).to_string(index=False), flush=True)
print(f"thước đo thay thế: tương quan hạng Δ bỏ khối với ABL-01 H6 = {PROXY_RHO:.2f} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 9. Đóng góp, chế độ B và C: bộ khớp học trên người có nhãn
#
# Chế độ B học trên hàng ghép có nhãn (mặt và giọng cùng video) của 4 fold, chấm fold còn lại; nhờ đó đo được cả encoder chỉ có trên người có nhãn và đặc trưng thuộc tính. Tổng hiệp phương sai được tính riêng cho từng fold một lần, rồi cộng các fold học lại. Chế độ C cộng thêm hàng người phụ đang học vào chín khối LPCA, gần với cách LPCA học thật.
#
# Số của `imagebind_c1` ở ô MAV-Celeb là trong mẫu (LoRA C1 đã học trên người MAV-Celeb train), chỉ ô v4_en là sạch.

# %%
print("[cell] 9. đóng góp, chế độ B (người có nhãn) và C (người phụ + người có nhãn)", flush=True)
fkB = [f"face:{n}" for n in FACE_ALL + FACE_LAB] + ["face:age"]
vkB = [f"voice:{n}" for n in VOICE_ALL + VOICE_LAB] + ["voice:age_gender"]
LB = Layout([k for k in fkB if k in FEAT], [k for k in vkB if k in FEAT])
LFB, LVB = LB.matrices("lab")
OKF_B = {k: FEAT[k]["ok"] for k in LB.fkeys}; OKV_B = {k: FEAT[k]["ok"] for k in LB.vkeys}
fiB, viB, foldB = rows_lab["fi"].to_numpy(), rows_lab["vi"].to_numpy(), rows_lab["fold"].to_numpy()
keepB = np.all([OKF_B[k][fiB] for k in LB.fkeys], 0) & np.all([OKV_B[k][viB] for k in LB.vkeys], 0)
print(f"  hàng có nhãn đủ mọi khối: {int(keepB.sum())}/{len(keepB)}", flush=True)
SUMS = {f: cov_sums(LFB, LVB, fiB[keepB & (foldB == f)], viB[keepB & (foldB == f)]) for f in np.unique(foldB)}
FOLDS = sorted(SUMS)


def train_cov(g, extra=None, cols=None):
    n = sum(SUMS[f][0] for f in FOLDS if f != g)
    S = sum(SUMS[f][1] for f in FOLDS if f != g)
    Q = sum(SUMS[f][2] for f in FOLDS if f != g)
    if cols is not None:
        S, Q = S[cols], Q[np.ix_(cols, cols)]
    if extra is not None:
        n, S, Q = n + extra[0], S + extra[1], Q + extra[2]
    return cov_from_sums(n, S, Q)


def score_B(fsel, vsel, layout=None, F=None, V=None, okF=None, okV=None, extra=None, cols=None):
    layout = layout or LB
    F, V, okF, okV = (LFB, LVB, OKF_B, OKV_B) if F is None else (F, V, okF, okV)
    s = np.full(len(trials), np.nan)
    for g in FOLDS:
        C, mean = train_cov(g, extra, cols)
        m = fit_cca(C, mean, layout, fsel, vsel)
        te = np.flatnonzero(T_FOLD == g)
        s[te] = pair_scores(m, F, V, okF, okV, TF[te], TV[te])
    return s


PAIR_B = []
for f in LB.fkeys:
    for v in LB.vkeys:
        PAIR_B.append({"face": f, "voice": v, **cell_eers(score_B([f], [v]))})
    print(f"  chế độ B: xong hàng {f} [{time.time() - T0:.0f} s]", flush=True)
pairs_B = pd.DataFrame(PAIR_B)
pairs_B.to_csv(OUT / "pairs_B.csv", index=False)
print(pairs_B.pivot(index="face", columns="voice", values="OOF4").round(2).to_string(), flush=True)

F9, V9 = [f"face:{n}" for n in LPCA_FACE], [f"voice:{n}" for n in LPCA_VOICE]
sB9 = score_B(F9, V9)
BLK.append({"regime": "B", "change": "9 khối LPCA", **cell_eers(sB9)})
for e in [k for k in LB.fkeys + LB.vkeys if k not in F9 + V9]:
    s = score_B(F9 + [e] if e.startswith("face:") else F9, V9 + [e] if e.startswith("voice:") else V9)
    lo, hi = delta_ci(s, sB9)
    BLK.append({"regime": "B", "change": f"thêm {e}", "block": e, "delta": oof4(s) - oof4(sB9), "ci_lo": lo, "ci_hi": hi, **cell_eers(s)})

LC = Layout(F9, V9)
fl_A, vl_A = LA.cols(F9, V9)
jA = np.r_[fl_A, LA.nF + vl_A]
fl_B, vl_B = LB.cols(F9, V9)
jB = np.r_[fl_B, LB.nF + vl_B]
FC, VC = LC.matrices("lab")
sC9 = score_B(F9, V9, layout=LC, F=FC, V=VC, okF={k: FEAT[k]["ok"] for k in F9}, okV={k: FEAT[k]["ok"] for k in V9},
              extra=(nA, SA[jA], QA[np.ix_(jA, jA)]), cols=jB)
BLK.append({"regime": "C", "change": "9 khối LPCA, người phụ + người có nhãn", **cell_eers(sC9)})
lo, hi = delta_ci(sB9, s_full)
DATA_LEVER = {"B_minus_A": oof4(sB9) - VAL[FULL], "ci": [lo, hi], "C_minus_A": oof4(sC9) - VAL[FULL]}
blocks = pd.DataFrame(BLK)
blocks.to_csv(OUT / "blocks.csv", index=False)
print(blocks[blocks["regime"] != "A"][["regime", "change", "delta", "ci_lo", "ci_hi", "OOF4", "ng/v4_en", "g/v4_en"]].round(2).to_string(index=False), flush=True)
print("đòn bẩy người phụ:", {k: (round(v, 2) if not isinstance(v, list) else [round(x, 2) for x in v]) for k, v in DATA_LEVER.items()},
      f"[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 10. Cơ chế ghép
#
# Mức khối (chế độ A, chín khối LPCA): ghép sớm là một bộ khớp trên chín khối nối nhau; ghép muộn là trung bình điểm đã chuẩn hoá z của 18 bộ khớp từng cặp khối mặt × giọng. Hằng số z ước trên cặp thử của 10 % người phụ giữ ra (cặp dương từ `rows_aux.csv`, cặp sai khác người, một nửa cùng giới), không dùng cặp thử OOF. Mô hình lấy trung bình nhiễu dự đoán độ tách của trung bình M điểm: d′ = d̄′ · √(M / (1 + (M − 1) r̄)), EER = 100 · Φ(−d′/2).
#
# Mức luồng của hệ: các luồng điểm OOF của notebook 20 / 21 / 22 được định hướng và chuẩn hoá z bằng các fold khác, rồi so EER từng luồng, trung bình đều các luồng, dự đoán trung bình nhiễu và H7 (21.03, ABL-01).

# %%
print("[cell] 10. cơ chế ghép: sớm, muộn, dự đoán trung bình nhiễu; mức luồng của hệ", flush=True)
mrng = np.random.default_rng(SEED + 6)
held_idx = np.flatnonzero(AUX_HELD & AUX_HAS_GENDER)
afok = np.all([AF_OK[k] for k in LA.fkeys], 0)
avok = np.all([AV_OK[k] for k in LA.vkeys], 0)
rh = rows_aux[rows_aux["held"].to_numpy() & afok[rows_aux["fi"].to_numpy()] & avok[rows_aux["vi"].to_numpy()]]
rh = rh.sample(min(len(rh), N_AUX_TRIALS), random_state=SEED)
hf = np.flatnonzero(np.isin(AUX_PIDX["face"], held_idx) & afok)
hv = np.flatnonzero(np.isin(AUX_PIDX["voice"], held_idx) & avok)
fa, vb = mrng.choice(hf, 4 * N_AUX_TRIALS), mrng.choice(hv, 4 * N_AUX_TRIALS)
pa, pb = AUX_PIDX["face"][fa], AUX_PIDX["voice"][vb]
diff = pa != pb
sg = np.flatnonzero(diff & (AUX_MALE[pa] == AUX_MALE[pb]))[: N_AUX_TRIALS // 2]   # nửa cùng giới
og = np.flatnonzero(diff & (AUX_MALE[pa] != AUX_MALE[pb]))[: N_AUX_TRIALS // 2]   # nửa khác giới
neg = np.r_[sg, og]
AFI = np.r_[rh["fi"].to_numpy(), fa[neg]]
AVI = np.r_[rh["vi"].to_numpy(), vb[neg]]
ALAB = np.r_[np.ones(len(rh)), np.zeros(len(neg))].astype(int)
print(f"cặp thử người phụ giữ ra: {len(rh)} cặp đúng, {len(sg)} cặp sai cùng giới, {len(og)} cặp sai khác giới", flush=True)


def aux_scores(m):
    return raw_pair_scores(m, AF, AV, AFI, AVI)


m9 = fit_cca(CA_, MA_, LA, F9, V9)
AUX_HELD_EER = eer(aux_scores(m9), ALAB)
LPCA_PAIRS = [(f, v) for f in F9 for v in V9]
Z = []
for pkey in LPCA_PAIRS:
    sa = aux_scores(MODEL_A[pkey])
    Z.append((SC_A[pkey] - sa.mean()) / sa.std())
Z = np.array(Z).T
late = Z.mean(1)
MECH = []
for c in OOF4:
    ix = CELL_IDX[c]
    ix = ix[np.isfinite(Z[ix]).all(1) & np.isfinite(s_full[ix])]
    y = LABEL[ix]
    dps = np.array([dprime(Z[ix, j], y) for j in range(Z.shape[1])])
    Rp, Rn = np.corrcoef(Z[ix][y == 1].T), np.corrcoef(Z[ix][y == 0].T)
    M = Z.shape[1]
    rbar = float(((Rp + Rn) / 2)[~np.eye(M, dtype=bool)].mean())
    d_pred = dps.mean() * math.sqrt(M / (1 + (M - 1) * rbar))
    MECH.append({"cell": f"{c[1]}/{c[0]}", "M": M, "mean_dprime": float(dps.mean()), "best_dprime": float(dps.max()), "rbar_within_class": rbar,
                 "pred_dprime_avg": d_pred, "pred_eer_avg": float(100 * norm.cdf(-d_pred / 2)),
                 "late_dprime": dprime(late[ix], y), "late_eer": eer(late[ix], y), "early_eer": eer(s_full[ix], y),
                 "early_dprime": dprime(s_full[ix], y), "best_pair_eer": float(min(eer(Z[ix, j], y) for j in range(M)))})
mech = pd.DataFrame(MECH)
summ = mech.drop(columns="cell").mean()
DELTA_EL = float(summ["late_eer"] - summ["early_eer"])
MECH_SUMMARY = {"early_OOF4": float(summ["early_eer"]), "late_OOF4": float(summ["late_eer"]), "best_pair_OOF4": float(summ["best_pair_eer"]),
                "pred_avg_OOF4": float(summ["pred_eer_avg"]), "delta_late_minus_early": DELTA_EL,
                "late_minus_pred": float(summ["late_eer"] - summ["pred_eer_avg"]), "rbar": float(summ["rbar_within_class"]),
                "aux_held_eer_9blocks": AUX_HELD_EER, "best_pair_A_40": float(pairs_A["OOF4"].min())}
mech.to_csv(OUT / "mechanism.csv", index=False)
print(mech.round(3).to_string(index=False), "\n", {k: round(v, 3) for k, v in MECH_SUMMARY.items()}, flush=True)

STREAMS = {}
paths = {n: [p for p in find_all(f"streams_{n}_oof.csv") if not p.parent.name.startswith("abl_")] for n in ("f1", "ca", "rfx")}
if all(paths.values()):
    # Đủ 12 luồng của hệ như notebook 31: bảy luồng phía F1s′ (gồm ISPA) và năm luồng RFX (đổi tên như notebook 30).
    f1 = pd.read_csv(paths["f1"][0])
    ca = pd.read_csv(paths["ca"][0])[["key", "ca"]]
    rfx = pd.read_csv(paths["rfx"][0]).rename(columns={"t3": "lpca", "ib": "rfx_ib", "nf": "rfx_nf", "nv": "rfx_nv", "age": "rfx_age"})
    cols_f1 = [c for c in ["xall_deep", "xall_cca", "xall_ib", "xall_age", "t3_deep", "t3_cca"] if c in f1.columns]
    cols_rfx = [c for c in ["lpca", "rfx_ib", "rfx_nf", "rfx_nv", "rfx_age"] if c in rfx.columns]
    tab = (trials[trials["cell"].isin(["v4_en", "en_ext"])][["key", "cell", "protocol", "label", "fold"]]
           .merge(f1[["key"] + cols_f1], on="key").merge(ca, on="key").merge(rfx[["key"] + cols_rfx], on="key").reset_index(drop=True))
    names = cols_f1 + ["ca"] + cols_rfx
    yS, fS = tab["label"].to_numpy().astype(int), tab["fold"].to_numpy()
    Zs = np.full((len(tab), len(names)), np.nan)
    for j, n in enumerate(names):
        x = tab[n].to_numpy(dtype=float)
        for f in np.unique(fS):
            tr, te = (fS != f) & np.isfinite(x), fS == f
            sign = 1.0 if roc_auc_score(yS[tr], x[tr]) >= 0.5 else -1.0
            Zs[te, j] = sign * (x[te] - x[tr].mean()) / x[tr].std()
    cidx = {(c, p): np.flatnonzero(((tab["cell"] == c) & (tab["protocol"] == p)).to_numpy()) for c, p in OOF4}

    def oof4_s(s):
        return float(np.mean([eer(s[ix], yS[ix]) for ix in cidx.values()]))

    rows_s = [{"stream": n, "OOF4": oof4_s(Zs[:, j])} for j, n in enumerate(names)]
    ok_s = np.isfinite(Zs).all(1)
    R = []
    for ix in cidx.values():
        ix = ix[ok_s[ix]]
        y = yS[ix]
        R.append(((np.corrcoef(Zs[ix][y == 1].T) + np.corrcoef(Zs[ix][y == 0].T)) / 2))
    Rm = np.mean(R, 0)
    pd.DataFrame(Rm, index=names, columns=names).to_csv(OUT / "streams_corr.csv")
    Ms = len(names)
    rbar_s = float(Rm[~np.eye(Ms, dtype=bool)].mean())
    dps = []
    for ix in cidx.values():
        ix = ix[ok_s[ix]]
        dps.append([dprime(Zs[ix, j], yS[ix]) for j in range(Ms)])
    dmean = float(np.mean(dps))
    d_pred = dmean * math.sqrt(Ms / (1 + (Ms - 1) * rbar_s))
    STREAMS = {"streams": names, "rbar_within_class": rbar_s, "mean_dprime": dmean, "pred_avg_OOF4": float(100 * norm.cdf(-d_pred / 2)),
               "equal_avg_OOF4": oof4_s(np.nanmean(Zs, 1)), "f1_side_avg_OOF4": oof4_s(np.nanmean(Zs[:, : len(cols_f1) + 1], 1)),
               "rfx_side_avg_OOF4": oof4_s(np.nanmean(Zs[:, len(cols_f1) + 1:], 1)), "best_stream_OOF4": float(min(r["OOF4"] for r in rows_s)),
               "H7_OOF4_reference": H7_OOF4}
    pd.DataFrame(rows_s).to_csv(OUT / "streams.csv", index=False)
    print(pd.DataFrame(rows_s).round(2).to_string(index=False), "\n", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in STREAMS.items()}, flush=True)
else:
    print("không thấy bảng luồng của notebook 20 / 21 / 22: bỏ phần mức luồng", flush=True)

# %% [markdown]
# ## Cell 11. Đọc theo luật ghi trước và lưu
#
# Cell này tính P1–P9 và R1–R4 đúng như README, in một dòng cho mỗi dự đoán, rồi ghi `summary.json`. Không có bước chọn hay chỉnh nào dựa trên kết quả.

# %%
print("[cell] 11. đọc theo luật ghi trước và lưu", flush=True)
sp = spectrum.set_index(["set", "residualized"])
lab_sg = mutual[(mutual["set"] == "labelled") & (mutual["variant"] == "same_gender")]
attr_i = attributes.set_index("encoder")
geo = pd.read_csv(OUT / "geometry.csv").set_index("encoder")
voice_vis = [k for k in attr_i.index if k.startswith("voice:")]
face_vis = [k for k in attr_i.index if k.startswith("face:")]
gain = [pairs_A.set_index(["face", "voice"]).loc[("face:clip", v), "OOF4"] - pairs_A.set_index(["face", "voice"]).loc[("face:clipc5s", v), "OOF4"]
        for v in LA.vkeys]
best_pair = pairs_A.loc[pairs_A["OOF4"].idxmin()]
lang = attr_i["language_auc"] if "language_auc" in attr_i else pd.Series(dtype=float)
spk_lang = [lang.get(f"voice:{n}", np.nan) for n in SPEAKER]
gap = pairs_A.set_index(["face", "voice"])["Hi-En(v2)"] if "Hi-En(v2)" in pairs_A else None
sess_spk = [geo.loc[f"voice:{n}", "session_index"] for n in SPEAKER if f"voice:{n}" in geo.index]
sess_face = [geo.loc[f"face:{n}", "session_index"] for n in VISUAL if f"face:{n}" in geo.index]
raw_sh, res_sh = sp.loc[("LPCA", False), "excess_shared"], sp.loc[("LPCA", True), "excess_shared"]
PRED = {
    "P1": bool(res_sh <= 0.4 * raw_sh and sp.loc[("LPCA", True), "n_sig"] <= 5 and (lab_sg["ratio"] <= 2.0).all()),
    "P2": bool(np.nanmax([attr_i.loc[k, "face_age_r2_within_gender"] for k in voice_vis]) <= 0.30 and
               np.nanmax([attr_i.loc[k, "face_age_r2_within_gender"] for k in face_vis]) >= 0.50),
    "P3": bool(best_pair["face"] == "face:clipc5s" and np.mean(gain) >= 2.0),
    "P4": bool(PROXY_RHO >= 0.5),
    "P5": bool(DELTA_EL <= 0.3 and abs(MECH_SUMMARY["late_minus_pred"]) <= 1.0),
    "P6": bool(DATA_LEVER["B_minus_A"] >= 2.0),
    "P7": bool(lang.get("voice:whisper", np.nan) >= 0.95 and lang.get("voice:whisper", np.nan) >= np.nanmean(spk_lang) + 0.10 and gap is not None and
               gap.get(("face:clipc5s", "voice:whisper"), np.nan) > gap.get(("face:clipc5s", "voice:sam"), np.nan)),
    "P8": bool(np.nanmean(sess_spk) > np.nanmean(sess_face)),
    "P9": bool(cell_eers(s_full)["HARD4"] >= 40),
}
R2 = "trung bình nhiễu là chính" if DELTA_EL <= 0.3 else ("có thông tin bù nhau" if DELTA_EL > 1.0 else "lẫn cả hai")
R3 = bool(sp.loc[("LPCA", True), "n_sig"] >= 3 and lab_sg["ratio"].max() >= 1.5)
TEACHER = []
for _, r in shap[shap["kind"] != "joint"].iterrows():
    if r["share"] >= 0.15:
        TEACHER.append((r["block"], f"Shapley có điều kiện {r['share']:.2f}"))
for r in BLK:
    if r.get("block") is None or not np.isfinite(r.get("delta", np.nan)) or r["regime"] not in ("A", "B"):
        continue
    if r["block"] in IN_SAMPLE_MAV:          # R5: số trong mẫu ở ô MAV-Celeb, không dùng để chọn thầy
        continue
    thr = 0.3 if r["regime"] == "A" else 0.5
    if r["change"].startswith("bỏ "):
        big = r["delta"] >= thr and r.get("ci_lo", np.nan) > 0
    else:
        big = r["delta"] <= -thr and r.get("ci_hi", np.nan) < 0
    if big:
        TEACHER.append((r["block"], f"{r['regime']} {r['change']} Δ {r['delta']:+.2f}"))
summary = {
    "smoke": SMOKE, "missing": MISSING, "minutes": (time.time() - T0) / 60,
    "predictions": PRED, "R1_proxy_spearman": PROXY_RHO, "R1_aligned": PRED["P4"], "R2_mechanism": R2, "R3_identity_channel": R3,
    "R4_teacher_candidates": TEACHER, "mechanism": MECH_SUMMARY, "streams": STREAMS, "data_lever": DATA_LEVER,
    "attribute_only": ATTR_ONLY, "age_probe_r2": AGE_PROBE_R2, "best_pair_A": {"face": best_pair["face"], "voice": best_pair["voice"], "OOF4": float(best_pair["OOF4"])},
    "clipc5s_minus_clip_mean_gain": float(np.mean(gain)), "nine_blocks_A": cell_eers(s_full), "nine_blocks_B": cell_eers(sB9),
    "nine_blocks_C": cell_eers(sC9), "cca_LPCA": {str(k): {kk: (float(vv) if isinstance(vv, (int, float, np.floating, np.integer)) else vv)
                                                          for kk, vv in sp.loc[("LPCA", k)].items()} for k in (False, True)},
}
with open(OUT / "summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
for k, v in PRED.items():
    print(f"{k}: {'ĐÚNG' if v else 'SAI'}", flush=True)
print("R1 thước đo thay thế:", round(PROXY_RHO, 2), "| R2:", R2, "| R3 kênh danh tính:", R3, flush=True)
print("R4 encoder đáng làm thầy:", TEACHER, flush=True)
print(f"xong FEATATLAS-01 sau {(time.time() - T0) / 60:.1f} phút -> {OUT}", flush=True)
