# %% [markdown]
# # 20. Bộ chiếu cặp RFX (LPCA) — dòng "IC-Fusion (Lightweight)"
#
# RFX là nửa "đối chiếu cặp quy mô lớn" của hệ (Large-Scale Pair-Contrastive Alignment, LPCA). Hai lớp chiếu tuyến tính đưa khối đặc trưng mặt (2 560 chiều) và khối đặc trưng giọng (2 432 chiều) vào cùng một không gian 512 chiều. Mỗi bước học lấy 512 người khác nhau, mỗi người một cặp mặt–giọng khác video, và học bằng InfoNCE: cặp của cùng người phải gần nhau hơn mọi cặp chéo trong lô. Kho người gồm cả gần 19 nghìn người VoxCeleb2 và VoxBlink, nên lớp chiếu thấy rất nhiều danh tính dù chỉ có vài chục người có nhãn.
#
# Từ ba lớp chiếu (ba seed) ta lấy bốn luồng điểm: cos trong không gian chung (`t3`), log độ dài vector mặt và vector giọng trước khi chuẩn hoá (`nf`, `nv`), và luồng `ib` so mặt ImageBind với giọng ImageBind có LoRA C1. Thêm luồng tuổi và bốn điều kiện về giới. Một hồi quy logistic trộn các luồng thành điểm cuối; ở file "ng" bộ trộn có thêm tích luồng × điều kiện. Bộ trộn học trên điểm OOF của người train theo 5 fold của notebook 09, không nhìn dev.
#
# Cần gắn dataset `<owner>/flag2027-1354-traindev-p` và output của notebook 01, 02, 03, 04, 05, 09. Chạy trên GPU khoảng 30 phút. Kết quả: `scores_row6_rfx.csv`, `results_row6_rfx.json`, và bảng luồng `streams_rfx_oof.csv`, `streams_rfx_dev.csv` cho notebook 23 và 30.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Mọi con số của công thức nằm trong khối Cấu hình và giống hệ gốc. Mỗi người được gọi bằng một khoá duy nhất: người có nhãn giữ mã sẵn có (`v4|id002`, `mav_v1|id0001`), người phụ thêm tên nguồn phía trước.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng dữ liệu", flush=True)
print("[boot] 20: bộ chiếu cặp RFX (LPCA)", flush=True)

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
from sklearn.preprocessing import StandardScaler

# ---------------- Cấu hình ----------------
ROW = "row6_rfx"
DIM = 512
DROPOUT_FACE, DROPOUT_VOICE = 0.8, 0.5
LEARNING_RATE, WEIGHT_DECAY = 5e-4, 1e-4
STEPS, WARMUP = 3000, 100
PERSONS_PER_STEP = 512
TAU = 0.05
SEEDS = [1, 2, 3]                     # ba lớp chiếu, điểm là trung bình
LOSS = "infonce"                      # "aninfonce": InfoNCE dị hướng (Rusak và cs., AISTATS 2025), thí nghiệm ANINFO-01
ANI_SCALE = "mean1"                   # với "aninfonce": "mean1" chuẩn hoá trọng số về trung bình 1 (chỉ học độ dị hướng, giữ TAU); "free" học cả tỉ lệ chung
#                                       CLOOB-01: "infoloob" (InfoLOOB đối xứng), "cloob" (Hopfield + InfoLOOB, Fürst và cs. 2022),
#                                       "nce+cloob" (InfoNCE + CLOOB_WEIGHT × CLOOB). Lúc chấm vẫn là cos của hai lớp chiếu.
HOPFIELD_BETA = 8.0                   # nghịch nhiệt độ của phép truy xuất Hopfield (giá trị của bài CLOOB)
CLOOB_WEIGHT = 1.0                    # trọng số số hạng CLOOB khi LOSS = "nce+cloob"
PAIRS_PER_PERSON = 64                 # bảng cặp khác video của mỗi người
PAIR_SEED = 20261103
V4_SAME_GENDER_PERSONS, V4_SAME_GENDER_WEIGHT = 32, 0.5
AUX_SOURCES = ["voxceleb2", "voxblink"]  # nguồn người phụ được dùng
AUX_FRACTION, AUX_SEED = 1.0, 7           # tỉ lệ người phụ giữ lại (rút theo người, seed cố định)
AUX_HALF, LAB_HALF, LAB_HALF_SEED = 0, 0, 11   # DIVMECH-01 (06/12): 1 / 2 = chỉ học trên nửa thứ nhất / thứ hai (rời nhau) của người phụ / người có nhãn; 0 = tắt, đường gốc không đổi
NEST_OUTER = 0                            # NESTSTACK-01: fold ngoài k (1–5) bị bỏ khỏi mọi phần học; chỉ chấm 4 fold trong. 0 = tắt
FUSER_CELLS = ["v4_en", "en_ext"]        # bộ trộn chỉ học trên các ô tiếng Anh của OOF
FACE_BLOCKS = ["clip", "imagebind", "clipc5s"]
VOICE_BLOCKS = ["sam", "r221", "ecapa_btc", "whisper", "rn293", "ecapa1024"]
STREAMS_G = ["t3", "ib", "nf", "nv"]
# ISPA-FACTOR-01 (29/11). Mặc định tắt: không đặt thì đường gốc không đổi, kể cả bộ sinh số.
AUX_EXCLUDE = []                      # người phụ bỏ khỏi kho học ("<nguồn>|<id>"; nghi trùng danh tính người có nhãn)
LAB_PERSONS, LAB_WEIGHT = 0, 1.0      # IF3: mỗi bước thêm InfoNCE trên LAB_PERSONS người có nhãn (bộ sinh số riêng)
DISTILL, DISTILL_W, KD_T, KD_BATCH, HEADS = "", 1.0, 0.2, 1024, 1   # DISTILL-02 (07/12): "d1" / "d3a" / "d3b" chưng cất điểm thầy học chéo lồng (distill_teacher.csv); HEADS 2 = hai đầu chiếu, điểm = trung bình cos hai đầu. Mặc định tắt: đường gốc không đổi
OBS, OBS_W, OBS_EVERY, OBS_START, OBS_EMA = "", 0.3, 250, 500, 0.99   # OBSDISTILL-01 (07/12): "voice_other" / "face_other" / "both_var" / "joint" kéo z của một quan sát về prototype nhiều quan sát (bản EMA). Mặc định tắt
DIAG, DIAG_POINTS = False, 20        # ghi chuẩn gradient từng số hạng và số người đã thấy (diag_rfx.csv)
# IDEAREPRO-01 B8 (05/12). Mặc định 0: đường gốc không đổi, kể cả bộ sinh số.
HARD_NEG, HARD_K = 0.0, 2048          # tỉ lệ bước dùng lô láng giềng: neo một người, lấy HARD_K người có tâm mặt gần nhất, bốc lô trong số đó (HARDNEG-RFS)
# NLREG-01 / SHARE-01 (29/11). Mặc định "linear" / False: đường gốc giữ nguyên lớp chiếu và bộ sinh số.
ARCH = "linear"                       # "res": Linear rồi cộng nhánh MLP (lớp cuối khởi tạo 0); "tower": Linear→GELU→Dropout→Linear
HIDDEN, DROPOUT_HIDDEN = 1024, 0.5
SHARE = False                         # mỗi fold: chấm thêm luồng CCA / tháp trên đầu vào thô, trên z của LPCA và trên phần dư ngoài z
STREAMS_NG = ["t3", "ib", "nf", "nv", "age"]
CONDITIONS = ["p_face_male", "p_voice_male", "gender_agree", "protocol_gender"]
N_BOOTSTRAP = 1000
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    STEPS, PERSONS_PER_STEP, SEEDS, N_BOOTSTRAP = 5, 16, [1], 20

# Ablation (ABL-01). Biến môi trường ABL là một JSON đè lên các hằng số ở trên, ví dụ ABL='{"FACE_BLOCKS": ["clip"]}';
# ABL_TAG đặt tên thư mục ra (abl_<tag>). Không đặt hai biến này thì notebook chạy đúng công thức gốc.
ABL = json.loads(os.environ.get("ABL", "{}"))
ABL_TAG = os.environ.get("ABL_TAG", "")
for abl_key, abl_value in ABL.items():
    assert abl_key in globals(), f"ABL: không có hằng số {abl_key}"
    globals()[abl_key] = abl_value

LABELLED = ("btc_v4", "mavceleb_v1", "mavceleb_v2")
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_20")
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


def video_of(relpath, source):
    parts = relpath.split("/")
    if source in ("mavceleb_v1", "mavceleb_v2"):
        return parts[5]
    if source in ("voxceleb2", "voxblink"):
        return parts[4]
    return parts[-1].rsplit(".", 1)[0]          # bản 4: mỗi đoạn là một video riêng


manifest = pd.read_csv(find_file("MANIFEST.csv"))
for extra in find_all("MANIFEST_hi.csv") + find_all("MANIFEST_sf.csv") + find_all("MANIFEST_v3.csv"):   # + EXTSF-01: SpeakingFaces, split "sf"; EXTV3-01: MAV-Celeb v3, split "v3"; chỉ để chấm        # ABL-01 mức D: giọng Hindi của người train MAV v2, split "hindi", chỉ để chấm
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
for extra in find_all("oof_trials_hi.csv") + find_all("oof_trials_sf.csv") + find_all("oof_trials_v3.csv"):   # + ô sf_en (EXTSF-01), v3_en / v3_de (EXTV3-01)      # ô hi_ext: giọng Hindi chấm bằng mô hình của các fold khác; không bộ trộn nào học trên ô này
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
# Các đặc trưng phụ giữ ở dạng thô: VGG-Face và ECAPA (cho bộ đoán giới), ImageBind mặt và giọng có LoRA C1 (cho luồng `ib`), tuổi mặt và tuổi giọng (cho luồng tuổi).

# %%
print("[cell] 2. khối đầu vào", flush=True)


def load_aligned(kind, name, table, lookup):
    # Đưa một file đặc trưng về thứ tự dòng của `table` (mặt hoặc giọng); file không có đặc trưng thành NaN.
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


# Đặc trưng phụ (giới, ib, tuổi) luôn được nạp, kể cả khi một nhánh ablation bỏ khối đó khỏi lớp chiếu.
face_raw = {n: load_aligned("face", n, faces, face_row) for n in dict.fromkeys(FACE_BLOCKS + ["vggface", "age", "imagebind"])}
voice_raw = {n: load_aligned("voice", n, voices, voice_row)
             for n in dict.fromkeys(VOICE_BLOCKS + ["imagebind_c1", "age_gender", "ecapa_btc"])}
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
    # chỉ file của split train: giọng Hindi (split "hindi", ABL-01) không bao giờ vào kho học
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


class Branch(nn.Module):
    # NLREG-01: một phía của lớp chiếu phi tuyến. ARCH "linear" không dùng lớp này.
    def __init__(self, d_in, dropout_in):
        super().__init__()
        if ARCH == "tower":
            self.base = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout_in), nn.Linear(d_in, HIDDEN), nn.GELU(),
                                      nn.Dropout(DROPOUT_HIDDEN), nn.Linear(HIDDEN, DIM))
            self.res = None
        else:   # "res": bắt đầu đúng bằng lớp chiếu tuyến tính vì lớp cuối của nhánh cộng bằng 0
            self.base = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout_in), nn.Linear(d_in, DIM))
            self.res = nn.Sequential(nn.Linear(DIM, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT_HIDDEN), nn.Linear(HIDDEN, DIM))
            nn.init.zeros_(self.res[-1].weight)
            nn.init.zeros_(self.res[-1].bias)

    def forward(self, x):
        z = self.base(x)
        return z if self.res is None else z + self.res(z)


class Projector(nn.Module):
    def __init__(self, d_face, d_voice):
        super().__init__()
        assert ARCH in ("linear", "res", "tower"), ARCH
        if ARCH == "linear":
            self.f = nn.Sequential(nn.LayerNorm(d_face), nn.Dropout(DROPOUT_FACE), nn.Linear(d_face, DIM))
            self.v = nn.Sequential(nn.LayerNorm(d_voice), nn.Dropout(DROPOUT_VOICE), nn.Linear(d_voice, DIM))
        else:
            self.f, self.v = Branch(d_face, DROPOUT_FACE), Branch(d_voice, DROPOUT_VOICE)
        # ANINFO-01: log của trọng số từng chiều, khởi tạo 0 (mọi trọng số bằng 1, tức đúng InfoNCE gốc ở bước đầu).
        # Tạo bằng torch.zeros nên không tiêu thụ bộ sinh ngẫu nhiên: lớp chiếu khởi tạo y hệt đường mặc định.
        self.log_lam = nn.Parameter(torch.zeros(DIM)) if LOSS == "aninfonce" else None


def lam_of(model):
    lam = model.log_lam.exp()
    return lam / lam.mean() if ANI_SCALE == "mean1" else lam


def symmetric_infonce(f, v, lam=None):
    f, v = F.normalize(f, dim=-1), F.normalize(v, dim=-1)
    if lam is None:
        logits = f @ v.T / TAU
    else:
        # AnInfoNCE: logit = −Σ_d λ_d (f_d − v_d)² / (2 TAU). Khi mọi λ_d = 1, logit = (cos − 1) / TAU: cùng softmax với InfoNCE gốc.
        d2 = (f * f) @ lam[:, None] + ((v * v) @ lam)[None, :] - 2 * (f * lam) @ v.T
        logits = -d2 / (2 * TAU)
    target = torch.arange(len(f), device=f.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def info_loob(x, y):
    # InfoLOOB (CLOOB-01): như InfoNCE nhưng mẫu số bỏ cặp dương; nhân TAU như mã gốc của CLOOB.
    k = x @ y.T / TAU
    eye = torch.eye(len(x), dtype=torch.bool, device=x.device)
    pos = -k.diagonal().mean()
    neg = torch.logsumexp(k.masked_fill(eye, -1e4), dim=1).mean()
    return TAU * (pos + neg)


def hopfield(state, stored):
    return F.normalize(torch.softmax(HOPFIELD_BETA * state @ stored.T, dim=-1) @ stored, dim=-1)


def cloob(f, v):
    # CLOOB: truy xuất mặt và giọng từ bộ nhớ mặt (U) và bộ nhớ giọng (V) của chính lô, rồi InfoLOOB(U_x, U_y) + InfoLOOB(V_x, V_y).
    f, v = F.normalize(f, dim=-1), F.normalize(v, dim=-1)
    u_f, u_v = hopfield(f, f), hopfield(v, f)
    v_f, v_v = hopfield(f, v), hopfield(v, v)
    return info_loob(u_f, u_v) + info_loob(v_v, v_f)


def pair_loss(f, v, lam=None):
    if LOSS in ("infonce", "aninfonce"):
        return symmetric_infonce(f, v, lam)
    if LOSS == "infoloob":
        fn, vn = F.normalize(f, dim=-1), F.normalize(v, dim=-1)
        return (info_loob(fn, vn) + info_loob(vn, fn)) / 2
    if LOSS == "cloob":
        return cloob(f, v)
    if LOSS == "nce+cloob":
        return symmetric_infonce(f, v) + CLOOB_WEIGHT * cloob(f, v)
    raise ValueError(f"LOSS không hợp lệ: {LOSS}")


DIAG_ROWS, DIAG_PART = [], ""


def is_aux(person):
    return person.split("|")[0] in ("voxceleb2", "voxblink")


def diag_record(shared, seed, step, terms, seen):
    # Chuẩn gradient của từng số hạng trên lớp chiếu (autograd.grad, không đổi gradient của bước học) và số người đã thấy.
    rec = {"part": DIAG_PART, "seed": seed, "step": step, "updates": STEPS, **{f"seen_{k}": v for k, v in seen.items()}}
    grads = {}
    for name, term in terms.items():
        g = torch.autograd.grad(term, shared, retain_graph=True, allow_unused=True)
        grads[name] = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, shared)])
        rec[f"loss_{name}"], rec[f"gnorm_{name}"] = float(term.detach()), float(grads[name].norm())
    if "lab" in grads:
        rec["share_lab"] = rec["gnorm_lab"] / (rec["gnorm_lab"] + rec["gnorm_main"] + 1e-12)
        rec["cos_lab_main"] = float(F.cosine_similarity(grads["lab"], grads["main"], dim=0))
    return rec


class Heads(nn.Module):
    # DISTILL-02: HEADS lớp chiếu tuyến tính học chung. f / v ghép các vector đã chuẩn hoá của từng đầu rồi chia √HEADS,
    # nên cos của vector ghép đúng bằng trung bình cos của các đầu (phần chấm trial_streams giữ nguyên).
    def __init__(self, heads):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.log_lam = None

    def f(self, x):
        return torch.cat([F.normalize(h.f(x), dim=-1) for h in self.heads], -1) / np.sqrt(len(self.heads))

    def v(self, x):
        return torch.cat([F.normalize(h.v(x), dim=-1) for h in self.heads], -1) / np.sqrt(len(self.heads))


KD_TABLE, CURRENT_FOLD = {}, 0   # DISTILL-02: fold ngoài → (hàng mặt, hàng giọng, điểm thầy / KD_T); CURRENT_FOLD 0 = không chưng cất


def kd_kl(teacher_logits, student_logits):
    # KL(p_thầy ‖ p_trò) giữa hai phân phối softmax trên các cặp của lô chưng cất
    return F.kl_div(F.log_softmax(student_logits, 0), F.log_softmax(teacher_logits, 0), log_target=True, reduction="sum")


def train_projector_heads(names, PF, PV, seed):
    # DISTILL-02: như train_projector (InfoNCE, lô chính, số hạng v4 cùng giới, LAB_PERSONS) cho từng đầu, cộng số hạng chưng cất.
    assert LOSS == "infonce" and ARCH == "linear" and not HARD_NEG and not DIAG, "DISTILL-02 chỉ hỗ trợ đường LPCA tuyến tính gốc"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Heads([Projector(X_face.shape[1], X_voice.shape[1]) for _ in range(HEADS)]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / WARMUP))
    v4_by_gender = {g: np.flatnonzero([n.startswith("v4|") and gender_of.get(n) == g for n in names]) for g in ("F", "M")}
    batch = min(PERSONS_PER_STEP, len(names))
    lab_idx = np.flatnonzero([not is_aux(n) for n in names])
    lab_rng = np.random.default_rng(seed + 1_000_003) if LAB_PERSONS else None
    kd = KD_TABLE.get(CURRENT_FOLD) if DISTILL else None
    kd_rng = np.random.default_rng(seed + 3_000_003)
    if DISTILL and CURRENT_FOLD:
        assert kd is not None, f"thiếu điểm thầy cho fold {CURRENT_FOLD}"

    def heads_loss(idx_f, idx_v):
        fin = FACE_GPU[torch.from_numpy(idx_f).to(DEVICE)].float()
        vin = VOICE_GPU[torch.from_numpy(idx_v).to(DEVICE)].float()
        return sum(pair_loss(h.f(fin), h.v(vin)) for h in model.heads)

    model.train()
    for step in range(STEPS):
        people = rng.choice(len(names), batch, replace=False)
        k = rng.integers(0, PAIRS_PER_PERSON, batch)
        loss = heads_loss(PF[people, k], PV[people, k])
        group = v4_by_gender["F" if rng.random() < 0.5 else "M"]
        if len(group) >= 2:
            sub = rng.choice(group, min(V4_SAME_GENDER_PERSONS, len(group)), replace=False)
            ks = rng.integers(0, PAIRS_PER_PERSON, len(sub))
            loss = loss + V4_SAME_GENDER_WEIGHT * heads_loss(PF[sub, ks], PV[sub, ks])
        if LAB_PERSONS:
            sub = lab_rng.choice(lab_idx, min(LAB_PERSONS, len(lab_idx)), replace=False)
            kl = lab_rng.integers(0, PAIRS_PER_PERSON, len(sub))
            loss = loss + LAB_WEIGHT * heads_loss(PF[sub, kl], PV[sub, kl])
        kd_term = torch.zeros((), device=DEVICE)
        if kd is not None:
            j = torch.from_numpy(kd_rng.choice(len(kd[0]), min(KD_BATCH, len(kd[0])), replace=False)).to(DEVICE)
            fk, vk = FACE_GPU[kd[0][j]].float(), VOICE_GPU[kd[1][j]].float()
            s = [(F.normalize(h.f(fk), dim=-1) * F.normalize(h.v(vk), dim=-1)).sum(1) / TAU for h in model.heads]
            if DISTILL in ("d1", "d3b"):
                kd_term = kd_term + kd_kl(kd[2]["t_mix"][j], torch.stack(s).mean(0))
            if DISTILL in ("d3a", "d3b"):
                kd_term = kd_term + kd_kl(kd[2]["t_lpca"][j], s[0]) + kd_kl(kd[2]["t_ispa"][j], s[1])
            loss = loss + DISTILL_W * kd_term
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == STEPS - 1:
            print(f"    seed {seed} bước {step}/{STEPS}: loss {loss.item():.4f} | chưng cất {kd_term.item():.4f}", flush=True)
    return model.eval()


class ObsTargets:
    # OBSDISTILL-01: đích prototype dừng gradient cho từng hàng mặt / giọng của kho học, tính từ bản EMA của lớp chiếu.
    # "other" = trung bình embedding các quan sát cùng người ở video khác (cùng phía); "joint" = trung bình mọi quan sát mặt
    # và giọng của người (cả hai phía), bỏ chính hàng đó.
    def __init__(self, names):
        keep = set(names)
        self.rows = {}
        for side, tab, ok in (("f", faces, face_ok), ("v", voices, voice_ok)):
            r = tab.index[tab["pid"].isin(keep) & ok & (tab["split"] == "train")].to_numpy()
            pos = np.full(len(tab), -1, dtype=np.int64); pos[r] = np.arange(len(r))
            self.rows[side] = (r, torch.from_numpy(pos).to(DEVICE), tab.loc[r, "pid"].to_numpy(), tab.loc[r, "video"].astype(str).to_numpy())
        pids = np.unique(np.concatenate([self.rows[s][2] for s in "fv"]))
        self.pcode = {s: torch.from_numpy(np.searchsorted(pids, self.rows[s][2])).to(DEVICE) for s in "fv"}
        self.n_persons = len(pids)
        self.vcode = {}
        for s in "fv":
            pv = pd.factorize(pd.Series(self.rows[s][2]) + "|" + pd.Series(self.rows[s][3]))[0]
            self.vcode[s] = torch.from_numpy(pv).to(DEVICE)
        self.target, self.mask, self.weight = {}, {}, {"f": OBS_W, "v": OBS_W}

    @torch.no_grad()
    def refresh(self, ema):
        E, S_p, n_p = {}, {}, {}
        for s in "fv":
            X, enc = (FACE_GPU, ema.f) if s == "f" else (VOICE_GPU, ema.v)
            r = torch.from_numpy(self.rows[s][0]).to(DEVICE)
            E[s] = torch.cat([F.normalize(enc(X[r[i:i + 8192]].float()), dim=-1) for i in range(0, len(r), 8192)])
            pc = self.pcode[s]
            S_p[s] = torch.zeros(self.n_persons, E[s].shape[1], device=DEVICE).index_add_(0, pc, E[s])
            n_p[s] = torch.zeros(self.n_persons, device=DEVICE).index_add_(0, pc, torch.ones(len(pc), device=DEVICE))
        ratio = {}
        for s in "fv":
            pc, vc = self.pcode[s], self.vcode[s]
            nv = int(vc.max()) + 1
            S_v = torch.zeros(nv, E[s].shape[1], device=DEVICE).index_add_(0, vc, E[s])
            n_v = torch.zeros(nv, device=DEVICE).index_add_(0, vc, torch.ones(len(vc), device=DEVICE))
            if OBS == "joint":
                den = (n_p["f"] + n_p["v"])[pc] - 1
                tgt = (S_p["f"] + S_p["v"])[pc] - E[s]
            else:
                den = n_p[s][pc] - n_v[vc]
                tgt = S_p[s][pc] - S_v[vc]
            self.mask[s] = den > 0
            self.target[s] = F.normalize(tgt, dim=-1)
            # phân rã phương sai trên embedding EMA: σ²E trong video, σ²V giữa video cùng người, σ²P giữa người
            m_v, m_p = S_v / n_v.clamp(min=1)[:, None], S_p[s] / n_p[s].clamp(min=1)[:, None]
            vp = torch.zeros(nv, dtype=torch.long, device=DEVICE).index_copy_(0, vc, pc)
            has = n_p[s] > 0
            s2e = ((E[s] - m_v[vc]) ** 2).sum(1).mean()
            s2v = ((m_v - m_p[vp]) ** 2).sum(1).mean()
            s2p = ((m_p[has] - m_p[has].mean(0)) ** 2).sum(1).mean()
            ratio[s] = float((s2v + s2e) / s2p.clamp(min=1e-8))
        if OBS == "both_var":
            self.weight = {s: OBS_W * 2 * ratio[s] / (ratio["f"] + ratio["v"]) for s in "fv"}
        return ratio

    def loss(self, side, rows, z):
        pos = self.rows[side][1][rows]
        ok = (pos >= 0)
        ok = ok & self.mask[side][pos.clamp(min=0)]
        if not bool(ok.any()):
            return torch.zeros((), device=DEVICE)
        tgt = self.target[side][pos[ok]]
        return self.weight[side] * (1 - (F.normalize(z[ok], dim=-1) * tgt).sum(1)).mean()


OBS_SIDES = {"voice_other": "v", "face_other": "f", "both_var": "fv", "joint": "fv"}


def train_projector(names, PF, PV, seed):
    assert not (OBS and (HEADS > 1 or DISTILL)), "OBS chỉ có ở đường một đầu"
    if HEADS > 1 or DISTILL:
        return train_projector_heads(names, PF, PV, seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Projector(X_face.shape[1], X_voice.shape[1]).to(DEVICE)
    if LOSS == "aninfonce":    # trọng số từng chiều không chịu weight decay; phần còn lại như đường mặc định
        main = [p for n, p in model.named_parameters() if n != "log_lam"]
        optimizer = torch.optim.AdamW([{"params": main}, {"params": [model.log_lam], "weight_decay": 0.0}],
                                      lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / WARMUP))
    v4_by_gender = {g: np.flatnonzero([n.startswith("v4|") and gender_of.get(n) == g for n in names]) for g in ("F", "M")}
    batch = min(PERSONS_PER_STEP, len(names))
    lab_idx = np.flatnonzero([not is_aux(n) for n in names])
    lab_rng = np.random.default_rng(seed + 1_000_003) if LAB_PERSONS else None   # bộ sinh riêng: lô chính giữ nguyên
    hard_rng = np.random.default_rng(seed + 2_000_003) if HARD_NEG else None      # B8: bộ sinh riêng cho lô láng giềng
    if HARD_NEG:   # tâm mặt của mỗi người: trung bình 8 hàng mặt đầu trong bảng cặp, trên đặc trưng thô (cố định suốt quá trình học)
        centre = torch.cat([F.normalize(FACE_GPU[torch.from_numpy(PF[i:i + 2048, :8]).to(DEVICE)].float().mean(1), dim=1)
                            for i in range(0, len(names), 2048)])
    diag_at = set(np.linspace(0, STEPS - 1, DIAG_POINTS).astype(int).tolist()) if DIAG else set()
    seen = {"main": 0, "lab_in_main": 0, "v4_same_gender": 0, "lab_term": 0}
    obs = None
    if OBS:   # OBSDISTILL-01
        import copy
        assert OBS in OBS_SIDES and LOSS == "infonce", OBS
        obs = ObsTargets(names)
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    model.train()
    for step in range(STEPS):
        people = rng.choice(len(names), batch, replace=False)
        k = rng.integers(0, PAIRS_PER_PERSON, batch)
        if HARD_NEG and hard_rng.random() < HARD_NEG:
            near = torch.topk(centre @ centre[int(hard_rng.integers(len(names)))], min(HARD_K, len(names))).indices.cpu().numpy()
            people = hard_rng.choice(near, batch, replace=False)
        f = model.f(FACE_GPU[torch.from_numpy(PF[people, k]).to(DEVICE)].float())
        v = model.v(VOICE_GPU[torch.from_numpy(PV[people, k]).to(DEVICE)].float())
        lam = lam_of(model) if LOSS == "aninfonce" else None
        loss = pair_loss(f, v, lam)
        if obs is not None and step >= OBS_START:
            if (step - OBS_START) % OBS_EVERY == 0:
                ratio = obs.refresh(ema)
                if step == OBS_START or step % 1000 == 0:
                    print(f"    seed {seed} bước {step}: prototype mới, (σ²V+σ²E)/σ²P mặt {ratio['f']:.3f} giọng {ratio['v']:.3f}, "
                          f"trọng số {obs.weight['f']:.3f} / {obs.weight['v']:.3f}", flush=True)
            if "f" in OBS_SIDES[OBS]:
                loss = loss + obs.loss("f", torch.from_numpy(PF[people, k]).to(DEVICE), f)
            if "v" in OBS_SIDES[OBS]:
                loss = loss + obs.loss("v", torch.from_numpy(PV[people, k]).to(DEVICE), v)
        terms = {"main": loss} if step in diag_at else None
        seen["main"] += batch
        seen["lab_in_main"] += int(np.isin(people, lab_idx).sum()) if DIAG else 0
        group = v4_by_gender["F" if rng.random() < 0.5 else "M"]
        if len(group) >= 2:
            sub = rng.choice(group, min(V4_SAME_GENDER_PERSONS, len(group)), replace=False)
            ks = rng.integers(0, PAIRS_PER_PERSON, len(sub))
            fs = model.f(FACE_GPU[torch.from_numpy(PF[sub, ks]).to(DEVICE)].float())
            vs = model.v(VOICE_GPU[torch.from_numpy(PV[sub, ks]).to(DEVICE)].float())
            term = V4_SAME_GENDER_WEIGHT * pair_loss(fs, vs, lam)
            loss = loss + term
            seen["v4_same_gender"] += len(sub)
            if terms is not None:
                terms["v4_same_gender"] = term
        if LAB_PERSONS:
            sub = lab_rng.choice(lab_idx, min(LAB_PERSONS, len(lab_idx)), replace=False)
            kl = lab_rng.integers(0, PAIRS_PER_PERSON, len(sub))
            fl = model.f(FACE_GPU[torch.from_numpy(PF[sub, kl]).to(DEVICE)].float())
            vl = model.v(VOICE_GPU[torch.from_numpy(PV[sub, kl]).to(DEVICE)].float())
            term = LAB_WEIGHT * pair_loss(fl, vl, lam)
            loss = loss + term
            seen["lab_term"] += len(sub)
            if terms is not None:
                terms["lab"] = term
        if terms is not None:
            DIAG_ROWS.append(diag_record(list(model.parameters()), seed, step, terms, seen))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if obs is not None:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(OBS_EMA).add_(pm.detach(), alpha=1 - OBS_EMA)
        if step % 500 == 0 or step == STEPS - 1:
            extra = ""
            if lam is not None:
                q = (lam / lam.sum()).detach()
                extra = (f" | λ min {lam.min().item():.3f} max {lam.max().item():.3f}"
                         f" số chiều hiệu dụng {torch.exp(-(q * q.clamp(min=1e-12).log()).sum()).item():.1f} / {DIM}")
            print(f"    seed {seed} bước {step}/{STEPS}: loss {loss.item():.4f}{extra}", flush=True)
    return model.eval()


def lam_summary(model):
    # Độ dị hướng của trọng số đã học: số chiều hiệu dụng = exp(entropy của λ chuẩn hoá tổng 1); bằng DIM khi đẳng hướng.
    if model.log_lam is None:
        return None
    lam = lam_of(model).detach().cpu().numpy().astype(float)
    q = lam / lam.sum()
    return {"min": float(lam.min()), "max": float(lam.max()), "mean": float(lam.mean()),
            "eff_dim": float(np.exp(-(q * np.log(np.clip(q, 1e-12, None))).sum())), "lam": lam.round(5).tolist()}

# %% [markdown]
# ## Cell 4. Luồng điểm và hằng số học từ người bản 4
#
# Với mỗi cặp thử (một ảnh mặt, một file giọng), ba lớp chiếu cho ba luồng `t3`, `nf`, `nv` (trung bình trên ba seed, chế độ đánh giá, không dropout). Các luồng còn lại cần vài hằng số, tất cả học từ người bản 4 thuộc phần train của fold, như hệ gốc:
#
# - Luồng `ib` = cos giữa (mặt ImageBind trừ trung bình) và (giọng C1 trừ trung bình). Trừ trung bình làm luồng bớt nhạy với thiên lệch chung của nguồn.
# - Bộ đoán giới mặt: chuẩn hoá VGG-Face, PCA 256 chiều, hồi quy logistic. Bộ đoán giới giọng: chuẩn hoá ECAPA, hồi quy logistic. `gender_agree` là xác suất hai bên cùng giới; `protocol_gender` bằng 1 ở file "g".
# - Luồng tuổi = −|tuổi mặt − f(tuổi giọng)|, với f là đường thẳng khớp tuổi mặt trung bình theo tuổi giọng trung bình của từng người.

# %%
print("[cell] 4. luồng điểm, hằng số từ người bản 4", flush=True)


def fit_constants(train_persons):
    v4 = [p for p in train_persons if p.startswith("v4|")]
    fm = (faces["pid"].isin(v4) & (faces["split"] == "train")).to_numpy()
    vm = (voices["pid"].isin(v4) & (voices["split"] == "train")).to_numpy()
    c = {}
    for name, raw, mask in (("vgg", face_raw["vggface"], fm), ("ibf", face_raw["imagebind"], fm),
                            ("ecapa", voice_raw["ecapa_btc"], vm), ("c1", voice_raw["imagebind_c1"], vm)):
        c["fill_" + name] = np.nanmean(raw[mask], axis=0)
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
    cos, nf, nv, plain = [], [], [], []
    for m in models:
        fz, vz = m.f(f_in), m.v(v_in)
        fn, vn = F.normalize(fz, dim=-1), F.normalize(vz, dim=-1)
        if m.log_lam is None:
            cos.append((fn * vn).sum(1).cpu().numpy())
        else:
            # ANINFO-01: luồng t3 là độ tương đồng đã học −Σ λ_d (f_d − v_d)² / 2 (bằng cos − 1 khi đẳng hướng);
            # cos thường của cùng lớp chiếu lưu riêng ở cột t3cos để chẩn đoán.
            cos.append((-(lam_of(m) * (fn - vn) ** 2).sum(1) / 2).cpu().numpy())
            plain.append((fn * vn).sum(1).cpu().numpy())
        nf.append(fz.norm(dim=1).clamp(min=1e-12).log().cpu().numpy())
        nv.append(vz.norm(dim=1).clamp(min=1e-12).log().cpu().numpy())
    s = pd.DataFrame({"key": trials["key"].to_numpy()})
    s["t3"], s["nf"], s["nv"] = np.mean(cos, 0), np.mean(nf, 0), np.mean(nv, 0)
    for i, seed_cos in enumerate(cos):   # điểm từng seed, cho phân tích số seed của ABL-01
        s[f"t3_s{i}"] = seed_cos
    if plain:
        s["t3cos"] = np.mean(plain, 0)
        for i, seed_cos in enumerate(plain):
            s[f"t3cos_s{i}"] = seed_cos
    ibf = fill(face_raw["imagebind"][fi], c["fill_ibf"])
    c1 = fill(voice_raw["imagebind_c1"][vi], c["fill_c1"])
    s["ib"] = (unit(ibf - c["fill_ibf"]) * unit(c1 - c["fill_c1"])).sum(1)
    vgg = fill(face_raw["vggface"][fi], c["fill_vgg"])
    s["p_face_male"] = c["face_lr"].predict_proba(c["pca"].transform((vgg - c["mf"]) / c["sf"]))[:, 1]
    ecapa = fill(voice_raw["ecapa_btc"][vi], c["fill_ecapa"])
    s["p_voice_male"] = c["voice_lr"].predict_proba((ecapa - c["mv"]) / c["sv"])[:, 1]
    s["gender_agree"] = s["p_face_male"] * s["p_voice_male"] + (1 - s["p_face_male"]) * (1 - s["p_voice_male"])
    s["protocol_gender"] = (trials["protocol"].to_numpy() == "g").astype(float)
    age = -np.abs(face_raw["age"][fi, 0] - np.polyval(c["age_line"], voice_raw["age_gender"][vi, 0]))
    s["age"] = np.where(np.isfinite(age), age, c["age_fill"])
    return s


def fuser_matrix(s, streams):
    # 5 luồng + 4 điều kiện + 20 tích luồng × điều kiện = 29 cột (file "ng"); file "g" chỉ dùng 4 luồng.
    st = s[streams].to_numpy()
    if streams == STREAMS_G:
        return st
    cond = s[CONDITIONS].to_numpy()
    return np.hstack([st, cond, (st[:, :, None] * cond[:, None, :]).reshape(len(st), -1)])


# SHARE-01: chia đầu vào x̂ (LayerNorm không affine của khối ghép) thành phần nằm trong z của LPCA (khung hàng của
# W·diag(γ), gộp ba seed) và phần dư trực giao. Ba cách nhìn (thô x̂, z, phần dư) × hai bộ chấm (CCA có ridge, tháp
# hai lớp InfoNCE), học trên đúng các cặp học của fold, chấm cặp thử OOF của fold. Chỉ chạy khi SHARE = True.
SHARE_PAIRS, SHARE_DIM, SHARE_RIDGE, SHARE_CHUNK = 4, 64, 0.1, 16384
SHARE_TOWER = dict(hidden=512, out=128, dropout=0.5, lr=1e-3, wd=1e-4, steps=1000, batch=1024, seeds=(11, 12, 13))
if SMOKE:
    SHARE_PAIRS, SHARE_TOWER["steps"], SHARE_TOWER["batch"], SHARE_TOWER["seeds"] = 1, 5, 16, (11,)
SHARE_PARTS, SHARE_DIAG = [], []


def share_views(models):
    # Trả về hàm view(side, kind, rows) → tensor float32 và chẩn đoán hạng / kiểm phần dư.
    out, diag = {}, {}
    for side, G, attr in (("face", FACE_GPU, "f"), ("voice", VOICE_GPU, "v")):
        A = torch.cat([getattr(m, attr)[2].weight * getattr(m, attr)[0].weight[None, :] for m in models]).double()
        _, S, Vh = torch.linalg.svd(A, full_matrices=True)
        r = int((S > S.max() * 1e-6).sum())
        perp = Vh[r:].T.float()                          # cơ sở của phần trực giao với khung hàng của A
        diag[f"{side}_dim"], diag[f"{side}_rank"] = int(A.shape[1]), r
        diag[f"{side}_res_check"] = float((A.float() @ perp).norm() / A.float().norm())
        out[side] = (G, attr, perp)

    @torch.no_grad()
    def view(side, kind, rows):
        G, attr, perp = out[side]
        x = G[torch.as_tensor(np.asarray(rows), device=DEVICE)].float()
        if kind == "z":
            return torch.cat([getattr(m, attr)(x) for m in models], 1)
        xh = F.layer_norm(x, x.shape[1:])
        return xh if kind == "raw" else xh @ perp
    return view, diag


def share_cca(view, kind, PF, PV):
    # CCA có ridge (0,1 × trị riêng trung bình) trên SHARE_PAIRS cặp mỗi người; tích luỹ hiệp phương sai theo khúc.
    fr, vr = PF[:, :SHARE_PAIRS].reshape(-1), PV[:, :SHARE_PAIRS].reshape(-1)
    acc = None
    for i in range(0, len(fr), SHARE_CHUNK):
        X, Y = view("face", kind, fr[i:i + SHARE_CHUNK]).double(), view("voice", kind, vr[i:i + SHARE_CHUNK]).double()
        part = [X.sum(0), Y.sum(0), X.T @ X, Y.T @ Y, X.T @ Y, (X * X).sum(0), (Y * Y).sum(0)]
        acc = part if acc is None else [a + b for a, b in zip(acc, part)]
    n = len(fr)
    mx, my = acc[0] / n, acc[1] / n
    Cxx, Cyy, Cxy = acc[2] / n - torch.outer(mx, mx), acc[3] / n - torch.outer(my, my), acc[4] / n - torch.outer(mx, my)

    def inv_sqrt(C):
        C = C + SHARE_RIDGE * torch.diagonal(C).mean() * torch.eye(len(C), device=C.device, dtype=C.dtype)
        e, V = torch.linalg.eigh(C)
        return V @ torch.diag(e.clamp(min=1e-12) ** -0.5) @ V.T
    Wx, Wy = inv_sqrt(Cxx), inv_sqrt(Cyy)
    U, r, Vt = torch.linalg.svd(Wx @ Cxy @ Wy)
    k = min(SHARE_DIM, len(r))
    model = dict(mx=mx.float(), my=my.float(), A=(Wx @ U[:, :k] * r[:k].sqrt()).float(), B=(Wy @ Vt[:k].T * r[:k].sqrt()).float())
    stats = dict(mx=mx.float(), my=my.float(), sx=(acc[5] / n - mx ** 2).clamp(min=1e-12).sqrt().float(),
                 sy=(acc[6] / n - my ** 2).clamp(min=1e-12).sqrt().float())
    return model, stats, r[:k].cpu().numpy()


def share_tower(view, kind, stats, names, PF, PV, seed):
    # Tháp theo công thức ATLAS-03: Linear 512 → GELU → Dropout 0,5 → Linear 128, chuẩn hoá, InfoNCE đối xứng có nhiệt độ học.
    cfg = SHARE_TOWER
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dx, dy = len(stats["mx"]), len(stats["my"])
    make = lambda d: nn.Sequential(nn.Linear(d, cfg["hidden"]), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], cfg["out"]))
    tf, tv = make(dx).to(DEVICE), make(dy).to(DEVICE)
    log_scale = nn.Parameter(torch.tensor(float(np.log(1 / 0.07)), device=DEVICE))
    opt = torch.optim.AdamW(list(tf.parameters()) + list(tv.parameters()) + [log_scale], lr=cfg["lr"], weight_decay=cfg["wd"])
    batch = min(cfg["batch"], len(names))
    for step in range(cfg["steps"]):
        people = rng.choice(len(names), batch, replace=False)
        k = rng.integers(0, PF.shape[1], batch)
        x = (view("face", kind, PF[people, k]) - stats["mx"]) / stats["sx"]
        y = (view("voice", kind, PV[people, k]) - stats["my"]) / stats["sy"]
        f, v = F.normalize(tf(x), dim=-1), F.normalize(tv(y), dim=-1)
        logits = log_scale.clamp(max=np.log(100)).exp() * f @ v.T
        target = torch.arange(batch, device=DEVICE)
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return tf.eval(), tv.eval()


def share_streams(models, names, PF, PV, trials, fold):
    assert ARCH == "linear" and all(not m.training for m in models)
    t0 = time.time()
    view, diag = share_views(models)
    fi, vi = trials["face"].map(face_row).to_numpy(), trials["voice"].map(voice_row).to_numpy()
    s = pd.DataFrame({"key": trials["key"].to_numpy()})
    for kind in ("raw", "z", "res"):
        cca, stats, r = share_cca(view, kind, PF, PV)
        with torch.no_grad():
            a = (view("face", kind, fi) - cca["mx"]) @ cca["A"]
            b = (view("voice", kind, vi) - cca["my"]) @ cca["B"]
            s[f"sh_{kind}_cca"] = F.cosine_similarity(a, b, dim=1).cpu().numpy()
        diag[f"{kind}_r_top5"] = [round(float(x), 4) for x in r[:5]]
        diag[f"{kind}_sum_r2"] = float((r ** 2).sum())
        scores = []
        for seed in SHARE_TOWER["seeds"]:
            tf, tv = share_tower(view, kind, stats, names, PF, PV, seed)
            with torch.no_grad():
                x = (view("face", kind, fi) - stats["mx"]) / stats["sx"]
                y = (view("voice", kind, vi) - stats["my"]) / stats["sy"]
                scores.append(F.cosine_similarity(tf(x), tv(y), dim=1).cpu().numpy())
        s[f"sh_{kind}_tow"] = np.mean(scores, 0)
    diag["fold"], diag["seconds"] = int(fold), round(time.time() - t0, 1)
    print(f"  SHARE fold {fold}: {diag}", flush=True)
    SHARE_DIAG.append(diag)
    return s


all_train_persons = sorted(set(manifest.loc[manifest["split"] == "train", "pid"]))
all_train_persons = [p for p in all_train_persons if not is_aux(p) or p.split("|")[0] in AUX_SOURCES]
if AUX_FRACTION < 1:
    aux_people = [p for p in all_train_persons if is_aux(p)]
    kept = set(np.random.default_rng(AUX_SEED).choice(aux_people, int(round(len(aux_people) * AUX_FRACTION)), replace=False))
    all_train_persons = [p for p in all_train_persons if not is_aux(p) or p in kept]
if AUX_HALF:   # DIVMECH-01 M2a: hai nửa rời nhau của người phụ (hoán vị cố định theo AUX_SEED)
    aux_people = [p for p in all_train_persons if is_aux(p)]
    perm = np.random.default_rng(AUX_SEED + 101).permutation(len(aux_people))
    half = {aux_people[i] for i in perm[AUX_HALF - 1::2]}
    all_train_persons = [p for p in all_train_persons if not is_aux(p) or p in half]
    print(f"AUX_HALF = {AUX_HALF}: giữ {len(half)} / {len(aux_people)} người phụ", flush=True)
if LAB_HALF:   # DIVMECH-01 M2b: học trên một nửa người có nhãn; người nửa kia vẫn được chấm ở fold của họ
    lab_people = sorted(p for p in all_train_persons if not is_aux(p))
    perm = np.random.default_rng(LAB_HALF_SEED).permutation(len(lab_people))
    keep = {lab_people[i] for i in perm[LAB_HALF - 1::2]}
    all_train_persons = [p for p in all_train_persons if is_aux(p) or p in keep]
    print(f"LAB_HALF = {LAB_HALF}: giữ {len(keep)} / {len(lab_people)} người có nhãn", flush=True)
if AUX_EXCLUDE:
    n_before = len(all_train_persons)
    all_train_persons = [p for p in all_train_persons if p not in set(AUX_EXCLUDE)]
    print(f"AUX_EXCLUDE: bỏ {n_before - len(all_train_persons)} người phụ (danh sách {len(AUX_EXCLUDE)})", flush=True)
print("người trong kho train:", len(all_train_persons))

# %% [markdown]
# ## Cell 5. Điểm OOF theo fold
#
# Ở fold k, lớp chiếu học trên mọi người train trừ người có nhãn của fold k (người phụ luôn có mặt), các hằng số học trên người bản 4 của bốn fold còn lại, rồi chấm cặp thử OOF của fold k. Sau năm fold, mỗi cặp thử OOF có điểm từ một mô hình chưa từng thấy người trong cặp.

# %%
print("[cell] 5. điểm OOF theo fold", flush=True)
if DISTILL:   # DISTILL-02: điểm thầy học chéo lồng (Experiment/DISTILL-02/make_teacher.py), chỉ ô v4_en / en_ext của fold trong
    assert DISTILL in ("d1", "d3a", "d3b") and HEADS == 2 and not NEST_OUTER, (DISTILL, HEADS)
    teacher = pd.read_csv(find_file("distill_teacher.csv")).merge(oof_trials[["key", "face", "voice", "fold", "cell"]], on="key")
    for outer, d in teacher.groupby("outer"):
        assert not (d["fold"] == outer).any() and set(d["cell"]) <= {"v4_en", "en_ext"}
        tz = {c: torch.tensor(((d[c] - d[c].mean()) / d[c].std()).to_numpy() / KD_T, device=DEVICE, dtype=torch.float32)
              for c in ("t_mix", "t_lpca", "t_ispa")}
        KD_TABLE[int(outer)] = (torch.tensor(d["face"].map(face_row).to_numpy(), device=DEVICE),
                                torch.tensor(d["voice"].map(voice_row).to_numpy(), device=DEVICE), tz)
        print(f"  thầy fold ngoài {outer}: {len(d)} cặp đích", flush=True)
oof_parts = []
for fold in [f for f in sorted(oof_trials["fold"].unique()) if not NEST_OUTER or f != NEST_OUTER]:
    t0 = time.time()
    CURRENT_FOLD = int(fold)
    held = {p for p, k in fold_of.items() if k == fold or (NEST_OUTER and k == NEST_OUTER)}
    train_persons = [p for p in all_train_persons if p not in held]
    names, PF, PV = pair_table(train_persons, PAIR_SEED)
    DIAG_PART = f"fold{fold}"
    models = [train_projector(names, PF, PV, s) for s in SEEDS]
    constants = fit_constants(train_persons)
    trials = oof_trials[oof_trials["fold"] == fold]
    oof_parts.append(trial_streams(models, trials, constants))
    if SHARE:
        SHARE_PARTS.append(share_streams(models, names, PF, PV, trials, fold))
    print(f"  fold {fold}: {len(names)} người học, {len(trials)} cặp thử [{time.time() - t0:.0f} s]", flush=True)
if SHARE:
    pd.concat(SHARE_PARTS).to_csv(OUT / "streams_share_oof.csv", index=False)
    json.dump(SHARE_DIAG, open(OUT / "diag_share.json", "w"), indent=1)
oof_streams = pd.concat(oof_parts).merge(oof_trials[["key", "fold", "cell", "protocol", "label"]], on="key")

# %% [markdown]
# ## Cell 6. Bộ trộn, mô hình cuối và điểm dev
#
# Hai bộ trộn logistic (chuẩn hoá cột rồi hồi quy, C = 1) học trên điểm OOF gộp năm fold: bộ cho file "g" dùng bốn luồng, bộ cho file "ng" dùng 29 cột. Sau đó lớp chiếu và hằng số được học lại trên toàn bộ người train, chấm cặp thử dev, rồi áp bộ trộn theo giao thức của file. Điểm lưu là logit (lớn = cùng người); file nộp CodaBench của hệ gốc lưu −logit.
#
# Bảng EER có bốn cột như notebook dòng 1, cộng EER của riêng luồng `t3` để thấy phần đóng góp của bộ trộn.

# %%
print("[cell] 6. bộ trộn, mô hình cuối, điểm dev, bảng EER", flush=True)


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


def fit_fuser(s, protocol):
    d = s[(s["protocol"] == protocol) & s["cell"].isin(FUSER_CELLS)]
    streams = STREAMS_G if protocol == "g" else STREAMS_NG
    scaler = StandardScaler().fit(fuser_matrix(d, streams))
    model = LogisticRegression(max_iter=5000).fit(scaler.transform(fuser_matrix(d, streams)), d["label"])
    return scaler, model, streams


def apply_fusers(s, fusers):
    logit = np.zeros(len(s))
    for protocol, (scaler, model, streams) in fusers.items():
        m = (s["protocol"] == protocol).to_numpy()
        logit[m] = model.decision_function(scaler.transform(fuser_matrix(s[m], streams)))
    return logit


fusers = {p: fit_fuser(oof_streams, p) for p in ("g", "ng")}
oof_streams["logit"] = apply_fusers(oof_streams, fusers)
for p in ("g", "ng"):
    d = oof_streams[(oof_streams["protocol"] == p) & oof_streams["cell"].isin(["v4_en", "en_ext"])]
    print(f"  OOF {p}: EER t3 {compute_eer(d['t3'], d['label']):.2f} | sau bộ trộn {compute_eer(d['logit'], d['label']):.2f}")

CURRENT_FOLD = 0   # DISTILL-02: mô hình cuối (chấm dev) không có điểm thầy, nên không chưng cất
names, PF, PV = pair_table(all_train_persons, PAIR_SEED)
DIAG_PART = "final"
if NEST_OUTER:      # chế độ lồng chỉ cần điểm OOF trong; điểm dev dưới đây dùng lại mô hình fold cuối, không có nghĩa
    print(f"NEST_OUTER = {NEST_OUTER}: bỏ mô hình cuối", flush=True)
    final_models, final_constants = models, constants
else:
    final_models = [train_projector(names, PF, PV, s) for s in SEEDS]
    final_constants = fit_constants(all_train_persons)
dev_streams = trial_streams(final_models, dev_trials, final_constants)
dev_streams = dev_streams.merge(dev_trials[["key", "cell", "protocol", "label", "face_person"]], on="key")
dev_streams["logit"] = apply_fusers(dev_streams, fusers)

COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}


def eer_table(table, score_column):
    row = {}
    for name, (protocol, cells) in COLUMNS.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    row["VAL4"] = np.mean([row[c] for c in COLUMNS])
    return row


def bootstrap_ci(table, score_column, n, seed=0):
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    samples = pd.DataFrame([eer_table(pd.concat([by_person[p] for p in rng.choice(people, len(people))]), score_column)
                            for _ in range(n)])
    return {c: (float(samples[c].quantile(0.025)), float(samples[c].quantile(0.975))) for c in samples.columns}


table = pd.DataFrame({"chỉ luồng t3": eer_table(dev_streams, "t3"), "RFX (bộ trộn)": eer_table(dev_streams, "logit")}).T
ci = bootstrap_ci(dev_streams, "logit", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4: {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")

scores = dev_streams[["key", "cell", "protocol", "label", "face_person"]].assign(score=dev_streams["logit"])
scores.to_csv(OUT / f"scores_{ROW}.csv", index=False)
oof_streams.to_csv(OUT / "streams_rfx_oof.csv", index=False)
dev_streams.to_csv(OUT / "streams_rfx_dev.csv", index=False)
if DIAG:
    pd.DataFrame(DIAG_ROWS).to_csv(OUT / "diag_rfx.csv", index=False)
json.dump({"row": ROW, "table": table.round(4).to_dict(orient="index"), "ci95": ci,
           "config": {"abl": ABL, "abl_tag": ABL_TAG, "dim": DIM, "dropout": [DROPOUT_FACE, DROPOUT_VOICE], "steps": STEPS, "persons_per_step": PERSONS_PER_STEP,
                      "tau": TAU, "seeds": SEEDS, "face_blocks": FACE_BLOCKS, "voice_blocks": VOICE_BLOCKS,
                      "persons_final": int(len(names)), "loss": LOSS, "ani_scale": ANI_SCALE, "nest_outer": NEST_OUTER},
           "lam_final": [lam_summary(m) for m in final_models]},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
