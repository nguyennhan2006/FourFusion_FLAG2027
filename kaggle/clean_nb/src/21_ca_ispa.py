# %% [markdown]
# # 21. Đầu CA: căn chỉnh nguyên mẫu có giám sát danh tính (ISPA)
#
# Đầu CA là nửa "giám sát danh tính" của hệ (Identity-Supervised Prototype Alignment, ISPA). Hai lớp chiếu tuyến tính đưa mặt và giọng vào cùng một không gian 512 chiều, nhưng khác RFX ở cách học: mỗi danh tính có một vector nguyên mẫu (prototype) dùng chung cho cả hai phía. Mặt và giọng của một người cùng bị kéo về nguyên mẫu của người đó bằng biên góc cộng (AAM), cộng thêm một số hạng tương phản có giám sát giữa hai phía và một số hạng kéo trung bình mặt về trung bình giọng của từng người. RFX chỉ biết "cặp này khớp, các cặp khác trong lô không khớp"; CA biết thêm "mọi hàng của người này thuộc một lớp".
#
# Danh tính chính là người train có nhãn (bản 4 và MAV-Celeb), lô luôn cân nam nữ, và có thêm số hạng tương phản bên trong từng giới. Người VoxCeleb2 và VoxBlink vào với vai trò phụ: mỗi nguồn có bộ nguyên mẫu riêng và cùng hàm mất mát. Điểm của một cặp thử là cos trong không gian chung, chuẩn hoá bằng hằng số đo trên người bản 4, rồi lấy trung bình trên 10 seed.
#
# Cần gắn dataset `<owner>/flag2027-1354-traindev-p` và output của notebook 01, 03, 04, 09. Chạy trên GPU khoảng 1–1,5 giờ (60 lần học: 10 seed × 5 fold + 10 seed cho mô hình cuối). Kết quả: bảng luồng `streams_ca_oof.csv`, `streams_ca_dev.csv` cho notebook 23 và 30, và `results_ca.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình chép công thức của hệ gốc: SUB21A, cộng dropout của bản V4CFG, lịch nhiệt độ T (0,2 giảm dần về 0,1 từ 40 % quãng học) và 128 danh tính phụ mỗi bước (AIp). Ở chế độ SMOKE mọi vòng học chỉ chạy vài bước để kiểm đường đi của dữ liệu.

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
W_AAM = 1.0                             # trọng số số hạng nguyên mẫu AAM (ABL-01 đặt 0 để bỏ giám sát danh tính)
BALANCED_GENDER = True                  # lô cân nam nữ; False: chọn danh tính ngẫu nhiên
SEED_OFFSET = 0                         # seed của mô hình i là gốc + SEED_OFFSET + i
NEST_OUTER = 0                          # NESTSTACK-01: fold ngoài k (1–5) bị bỏ khỏi mọi phần học; chỉ chấm 4 fold trong. 0 = tắt
AUX_SOURCES = ["voxceleb2", "voxblink"]
AUX_FRACTION, AUX_SEED = 1.0, 7         # tỉ lệ danh tính phụ giữ lại
N_SEEDS = 10
MAV_CAP, CAP_SEED = 150, 4000           # tối đa 150 hàng mỗi người MAV-Celeb
N_REFERENCE = 20000                     # số cặp bản 4 ngẫu nhiên để chuẩn hoá cos
FACE_BLOCKS = ["farl16", "clipc5s"]
VOICE_BLOCKS = ["sam100p", "sam100f", "rn293", "ecapa1024"]
# ISPA-FACTOR-01 (29/11). Mặc định tắt: không đặt thì đường gốc không đổi, kể cả bộ sinh số.
AUX_EXCLUDE = []                        # người phụ bỏ khỏi kho học ("<nguồn>|<id>"; nghi trùng danh tính người có nhãn)
MAIN_WEIGHT = 1.0                       # IF2: nhân mọi số hạng của lô người có nhãn (AAM, tương phản, nguyên mẫu, trong giới)
SWAP_SOURCE, SWAP_MODE, SWAP_SEED = "", "bonus", 4001   # IF4: đổi giọng của một phần hàng MAV v1 / v2 (cell 2)
DIAG, DIAG_POINTS = False, 20           # ghi chuẩn gradient từng số hạng và số hàng đã thấy (diag_ca.csv)
# IDEAREPRO-01 B4 (05/12). Mặc định rỗng: đường gốc không đổi.
AUX_PROMOTE = {}                        # {"<nguồn>|<id>": "M"/"F"}: người phụ chuyển sang tập người chính (fold 0: luôn ở phần học)
# IDEAREPRO-01 B9 (05/12, UTTSTAB-01 thầy "video"): với hàng phụ, cộng UTT_W × (1 − cos) giữa vector giọng của hàng và trung bình
# vector giọng (không gradient, không dropout) của tối đa UTT_PEERS đoạn khác cùng video. 0: tắt, đường gốc không đổi.
UTT_W, UTT_PEERS = 0.0, 8
N_BOOTSTRAP = 1000
SMOKE = os.environ.get("SMOKE", "0") == "1"
MAX_STEPS = 5 if SMOKE else None
if SMOKE:
    N_SEEDS, N_BOOTSTRAP = 2, 20

# Ablation (ABL-01). Biến môi trường ABL là một JSON đè lên các hằng số ở trên, ví dụ ABL='{"FACE_BLOCKS": ["clip"]}';
# ABL_TAG đặt tên thư mục ra (abl_<tag>). Không đặt hai biến này thì notebook chạy đúng công thức gốc.
ABL = json.loads(os.environ.get("ABL", "{}"))
ABL_TAG = os.environ.get("ABL_TAG", "")
for abl_key, abl_value in ABL.items():
    assert abl_key in globals(), f"ABL: không có hằng số {abl_key}"
    globals()[abl_key] = abl_value

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_21")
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
for extra in find_all("MANIFEST_ur.csv"):        # ISPA-FACTOR-01: giọng Urdu của người train MAV v1, split "urdu", chỉ học khi SWAP_SOURCE = mavceleb_v1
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
for extra in find_all("oof_trials_hi.csv") + find_all("oof_trials_sf.csv") + find_all("oof_trials_v3.csv"):   # + ô sf_en (EXTSF-01), v3_en / v3_de (EXTV3-01)      # ô hi_ext: giọng Hindi chấm bằng mô hình của các fold khác; không bộ trộn nào học trên ô này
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
# Người MAV-Celeb có nhiều đoạn hơn hẳn người bản 4, nên mỗi người MAV-Celeb giữ tối đa 150 hàng (chọn ngẫu nhiên, seed 4000) như hệ gốc. Người bản 4 giữ mọi hàng.

# %%
print("[cell] 2. khối đầu vào, hàng học", flush=True)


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
if AUX_FRACTION < 1:
    ids = sorted(aux_rows["id"].unique())
    kept = set(np.random.default_rng(AUX_SEED).choice(ids, int(round(len(ids) * AUX_FRACTION)), replace=False))
    aux_rows = aux_rows[aux_rows["id"].isin(kept)]
if AUX_EXCLUDE:
    n_before = aux_rows["id"].nunique()
    aux_rows = aux_rows[~aux_rows["id"].isin(set(AUX_EXCLUDE))]
    print(f"AUX_EXCLUDE: bỏ {n_before - aux_rows['id'].nunique()} người phụ (danh sách {len(AUX_EXCLUDE)})", flush=True)
if AUX_PROMOTE:   # B4: hàng của họ rời kho phụ, vào tập người chính với giới cho trước; fold 0 không trùng fold chấm nào
    moved = aux_rows[aux_rows["id"].isin(set(AUX_PROMOTE))].copy()
    aux_rows = aux_rows[~aux_rows["id"].isin(set(AUX_PROMOTE))]
    moved = moved.assign(person=moved["id"], group=moved["id"], gender=moved["id"].map(AUX_PROMOTE), fold=0)
    main_rows = pd.concat([main_rows, moved[main_rows.columns]], ignore_index=True)
    gender_of.update(AUX_PROMOTE)
    print(f"AUX_PROMOTE: {moved['person'].nunique()} người / {len(moved)} hàng sang tập chính "
          f"(danh sách {len(AUX_PROMOTE)}, giới {moved.drop_duplicates('person')['gender'].value_counts().to_dict()})", flush=True)

# ISPA-FACTOR-01 IF4: với mỗi người của SWAP_SOURCE, chọn s = min(số giọng bonus dùng được, số hàng // 2) hàng; giữ mặt, thay
# giọng bằng s giọng bonus khác nhau của chính người đó ("bonus": Urdu cho v1, Hindi cho v2) hoặc bằng s giọng tiếng Anh khác
# nhau của các hàng còn lại của người đó ("english_dup"). Hai chế độ rút cùng một chuỗi số nên chọn đúng cùng các hàng.
# Hàng đổi giữ fold của người, nên mô hình fold k không bao giờ học người fold k; số hàng, số người, số bước không đổi.
if SWAP_SOURCE:
    assert SWAP_MODE in ("bonus", "english_dup"), SWAP_MODE
    bonus_split = {"mavceleb_v1": "urdu", "mavceleb_v2": "hindi"}[SWAP_SOURCE]
    bonus_voices = voices[(voices["split"] == bonus_split) & (voices["source"] == SWAP_SOURCE)]
    bonus_index = bonus_voices["relpath"].map(voice_row).to_numpy().astype(int)
    bonus_ok = voice_ok[bonus_index]
    bonus_by = {p: np.sort(g.to_numpy()) for p, g in
                pd.Series(bonus_index[bonus_ok]).groupby(bonus_voices["person"].to_numpy()[bonus_ok])}
    swap_rng = np.random.RandomState(SWAP_SEED)
    relpath_of = voices["relpath"].to_numpy()
    new_vi = main_rows["vi"].to_numpy().copy()
    log = []
    for person, d in main_rows[main_rows["source"] == SWAP_SOURCE].groupby("person", sort=True):
        pool, rows_p = bonus_by.get(person, np.zeros(0, int)), d.index.to_numpy()
        s = min(len(pool), len(rows_p) // 2)
        if s == 0:
            continue
        chosen = np.sort(swap_rng.choice(rows_p, s, replace=False))
        bonus = swap_rng.choice(pool, s, replace=False)
        dup = main_rows.loc[swap_rng.choice(np.setdiff1d(rows_p, chosen), s, replace=False), "vi"].to_numpy()
        new = bonus if SWAP_MODE == "bonus" else dup
        assert (main_rows.loc[chosen, "fold"] == fold_of[person]).all() and (main_rows.loc[chosen, "person"] == person).all()
        log.append(pd.DataFrame({"person": person, "fold": fold_of[person], "row": chosen,
                                 "old_voice": relpath_of[new_vi[chosen]], "new_voice": relpath_of[new]}))
        new_vi[chosen] = new
    swap_log = pd.concat(log, ignore_index=True)
    src = (main_rows["source"] == SWAP_SOURCE).to_numpy()
    video = lambda vi: {relpath_of[i].split("/")[-2] for i in vi}
    print(f"SWAP {SWAP_SOURCE} / {SWAP_MODE}: đổi {len(swap_log)} hàng của {swap_log['person'].nunique()} người; "
          f"giọng khác nhau {len(set(main_rows['vi'].to_numpy()[src]))} -> {len(set(new_vi[src]))}; "
          f"video giọng {len(video(main_rows['vi'].to_numpy()[src]))} -> {len(video(new_vi[src]))}", flush=True)
    main_rows["vi"] = new_vi
    main_rows.loc[swap_log["row"].to_numpy(), "voice"] = swap_log["new_voice"].to_numpy()
    swap_log.to_csv(OUT / "swap_rows.csv", index=False)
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


def ispa_parts(fe, ve, labels, prototypes, tau):
    # Ba số hạng chưa nhân trọng số, theo đúng thứ tự tính của ispa_loss (ISPA-FACTOR-01 cần từng số hạng để ghi gradient).
    aam = 0.5 * (F.cross_entropy(aam_logits(fe, prototypes, labels), labels)
                 + F.cross_entropy(aam_logits(ve, prototypes, labels), labels))
    return aam, supcon(fe, ve, labels, tau), proto_align(fe, ve, labels)


def ispa_loss(fe, ve, labels, prototypes, tau):
    aam, con, proto = ispa_parts(fe, ve, labels, prototypes, tau)
    return W_AAM * aam + W_CON * con + W_PROTO * proto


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
    def __init__(self, rows, label_column, peers=False):
        labels = rows[label_column].astype(str).to_numpy()
        order = np.argsort(labels, kind="mergesort")
        self.ids, self.start, self.count = np.unique(labels[order], return_index=True, return_counts=True)
        self.face_index = torch.tensor(rows["fi"].to_numpy()[order], device=DEVICE)
        self.voice_index = torch.tensor(rows["vi"].to_numpy()[order], device=DEVICE)
        self.n_rows = len(rows)
        if peers:      # B9: chỉ số giọng của các đoạn khác cùng (người, video), −1 nếu thiếu
            vi = rows["vi"].to_numpy()[order]
            groups = labels[order] + "|" + rows["video"].astype(str).to_numpy()[order]
            table = np.full((len(rows), UTT_PEERS), -1, np.int64)
            for members in pd.Series(np.arange(len(rows))).groupby(groups).indices.values():
                voices = np.unique(vi[members])
                if len(voices) > 1:
                    for r in members:
                        others = voices[voices != vi[r]][:UTT_PEERS]
                        table[r, :len(others)] = others
            self.peers = torch.tensor(table, device=DEVICE)
            print(f"  đoạn cùng video: {(table >= 0).any(1).mean():.1%} hàng có ít nhất một đoạn khác", flush=True)

    def batch(self, ids, rng):
        count, start = self.count[ids], self.start[ids]
        first = np.floor(rng.random(len(ids)) * count).astype(np.int64)
        second = np.floor(rng.random(len(ids)) * np.maximum(count - 1, 1)).astype(np.int64)
        second = np.where(count > 1, second + (second >= first), first)
        rows = torch.tensor(np.stack([start + first, start + second], 1).reshape(-1), device=DEVICE)
        labels = torch.tensor(np.repeat(ids, 2), device=DEVICE)
        self.last_rows = rows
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


DIAG_ROWS, DIAG_PART = [], ""


def diag_record(shared, seed, step, steps, tau, lab_seen, aux_seen, terms):
    # Chuẩn gradient của từng số hạng trên lớp chiếu dùng chung (autograd.grad, không đổi gradient của bước học), tỉ phần của
    # lô người có nhãn trong tổng chuẩn, cos giữa gradient lô có nhãn và gradient người phụ, và số hàng đã thấy.
    rec = {"part": DIAG_PART, "seed": seed, "step": step, "updates": steps, "tau": tau,
           "labelled_rows_seen": lab_seen, "aux_rows_seen": aux_seen}
    grads = {}
    for name, term in terms.items():
        if term is None:
            continue
        g = torch.autograd.grad(term, shared, retain_graph=True, allow_unused=True)
        grads[name] = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, shared)])
        rec[f"loss_{name}"], rec[f"gnorm_{name}"] = float(term.detach()), float(grads[name].norm())
    if "aux" in grads:
        rec["share_main"] = rec["gnorm_main"] / (rec["gnorm_main"] + rec["gnorm_aux"] + 1e-12)
        rec["cos_main_aux"] = float(F.cosine_similarity(grads["main"], grads["aux"], dim=0))
    return rec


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
    diag_at = set(np.linspace(0, steps - 1, DIAG_POINTS).astype(int).tolist()) if DIAG else set()
    shared = list(model.parameters())          # lớp chiếu dùng chung; nguyên mẫu chỉ nhận gradient của nguồn của nó
    lab_seen = aux_seen = 0
    model.train()
    for step in range(steps):
        tau = temperature(step / steps)
        if BALANCED_GENDER:
            pick = np.concatenate([rng.choice(male_ids, min(half, len(male_ids)), replace=False),
                                   rng.choice(female_ids, min(half, len(female_ids)), replace=False)])
        else:
            pick = rng.choice(len(main.ids), min(IDS_PER_BATCH, len(main.ids)), replace=False)
        f_in, v_in, labels = main.batch(pick, rng)
        fe, ve = model.face(f_in), model.voice(v_in)
        aam, con, proto = ispa_parts(fe, ve, labels, prototypes, tau)
        loss = W_AAM * aam + W_CON * con + W_PROTO * proto
        is_male = torch.tensor(np.repeat(main.male[pick], 2), device=DEVICE)
        same_gender_total = None
        for same_gender in (is_male, ~is_male):
            if same_gender.sum() > 2:
                term = W_SAME_GENDER * supcon(fe[same_gender], ve[same_gender], labels[same_gender], tau)
                loss = loss + term
                if step in diag_at:
                    same_gender_total = term if same_gender_total is None else same_gender_total + term
        if MAIN_WEIGHT != 1.0:
            loss = MAIN_WEIGHT * loss
        main_loss, aux_total = loss, None
        lab_seen += len(labels)
        for source, source_prototypes in zip(aux_sources, aux_prototypes):
            ids = rng.choice(len(source.ids), min(AUX_IDS, len(source.ids)), replace=False)
            fa, va, la = source.batch(ids, rng)
            vo = model.voice(va)
            term = AUX_WEIGHT * ispa_loss(model.face(fa), vo, la, source_prototypes, tau)
            if UTT_W:
                term = term + UTT_W * utt_loss(model, source, vo)
            loss = loss + term
            aux_seen += len(la)
            if step in diag_at:
                aux_total = term if aux_total is None else aux_total + term
        if step in diag_at:
            DIAG_ROWS.append(diag_record(shared, seed, step, steps, tau, lab_seen, aux_seen, {
                "aam": MAIN_WEIGHT * W_AAM * aam, "con": MAIN_WEIGHT * W_CON * con, "proto": MAIN_WEIGHT * W_PROTO * proto,
                "same_gender": None if same_gender_total is None else MAIN_WEIGHT * same_gender_total,
                "main": main_loss, "aux": aux_total}))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        optimizer.step()
        if (step + 1) % max(1, steps // 4) == 0:
            print(f"    seed {seed} bước {step + 1}/{steps}: loss {loss.item():.3f} (tau {tau:.3f})", flush=True)
    return model.eval()


def utt_loss(model, source, student):
    # B9: 1 − cos(giọng của hàng, trung bình giọng các đoạn khác cùng video); thầy không gradient, không dropout
    P = source.peers[source.last_rows]
    has = (P >= 0).any(1)
    if not bool(has.any()):
        return student.sum() * 0
    P = P[has]
    r, c = (P >= 0).nonzero(as_tuple=True)
    with torch.no_grad():
        model.voice.eval()
        T = model.voice(VOICE_GPU[P[r, c]].float())
        model.voice.train()
        T = F.normalize(torch.zeros(len(P), T.shape[1], device=T.device, dtype=T.dtype).index_add_(0, r, T), dim=1)
    return (1 - (student[has] * T).sum(1)).mean()


def main_source(rows):
    source = Source(rows, "person")
    source.male = np.array([gender_of[p] == "M" for p in source.ids])
    return source


aux_sources = [Source(aux_rows[aux_rows["source"] == s], "id", peers=bool(UTT_W)) for s in AUX_SOURCES]
aux_sources = [a for a in aux_sources if a.n_rows > 0]
print("nguồn phụ:", [(len(a.ids), a.n_rows) for a in aux_sources])

# %% [markdown]
# ## Cell 5. Điểm z-score và điểm OOF theo fold
#
# Cos của mỗi mô hình có thang riêng, nên trước khi lấy trung bình 10 seed ta chuẩn hoá từng mô hình: lấy 20 000 cặp (mặt, giọng) ngẫu nhiên trong các hàng bản 4 của phần train (bộ sinh số RandomState(0), rút hàng mặt trước rồi hàng giọng), tính trung bình và độ lệch chuẩn của cos trên các cặp đó. Hằng số này chỉ dùng người train, nên điểm của một cặp thử chỉ phụ thuộc chính cặp đó.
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
    per_model = []
    for model in models:
        r = pair_cos(model, *ref)
        per_model.append((pair_cos(model, fi, vi) - r.mean()) / (r.std() + 1e-9))
    return np.mean(per_model, axis=0), per_model


def train_seeds(rows, base_seed):
    main = main_source(rows)
    models = []
    for i in range(N_SEEDS):
        t0 = time.time()
        models.append(train_ca(main, aux_sources, base_seed + SEED_OFFSET + i))
        print(f"  mô hình {i + 1}/{N_SEEDS}: {len(main.ids)} danh tính chính, {main.n_rows} hàng [{time.time() - t0:.0f} s]", flush=True)
    return models


oof_parts = []
for fold in [f for f in sorted(oof_trials["fold"].unique()) if not NEST_OUTER or f != NEST_OUTER]:
    train_rows = main_rows[main_rows["fold"] != fold]
    if NEST_OUTER:
        train_rows = train_rows[train_rows["fold"] != NEST_OUTER]
    DIAG_PART = f"fold{fold}"
    if SWAP_SOURCE:      # không hàng đã đổi giọng nào của người fold đang chấm lọt vào phần học
        assert not set(swap_log.loc[swap_log["fold"] == fold, "row"]) & set(train_rows.index)
    models = train_seeds(train_rows, 1000 * fold)
    trials = oof_trials[oof_trials["fold"] == fold]
    score, per_seed = ca_scores(models, reference_pairs(train_rows), trials)
    part = trials[["key", "fold", "cell", "protocol", "label"]].assign(ca=score)
    for i, s in enumerate(per_seed):     # điểm từng seed, cho phân tích số seed của ABL-01
        part[f"ca_s{i}"] = s
    oof_parts.append(part)
    if not NEST_OUTER:      # chế độ lồng giữ mô hình fold cuối để cell 6 không phải học mô hình cuối
        del models
    torch.cuda.empty_cache()
    print(f"fold {fold}: xong {len(trials)} cặp thử", flush=True)
oof_streams = pd.concat(oof_parts, ignore_index=True)

# %% [markdown]
# ## Cell 6. Mô hình cuối, điểm dev và bảng EER
#
# Mô hình cuối học trên mọi người train có nhãn (10 seed), chấm các cặp thử dev. Bảng EER cho thấy CA đứng riêng làm được đến đâu; trong hệ đầy đủ, luồng này là một cột của bộ trộn ở notebook 23. Bảng `streams_ca_dev.csv` giữ cả điểm của từng seed để notebook 40 đo độ dao động theo seed.

# %%
print("[cell] 6. mô hình cuối, điểm dev, bảng EER", flush=True)
DIAG_PART = "final"
if NEST_OUTER:      # chế độ lồng chỉ cần điểm OOF trong; điểm dev dưới đây dùng lại mô hình fold cuối, không có nghĩa
    print(f"NEST_OUTER = {NEST_OUTER}: bỏ mô hình cuối", flush=True)
    final_models = models
else:
    final_models = train_seeds(main_rows, 0)
dev_score, dev_per_seed = ca_scores(final_models, reference_pairs(main_rows), dev_trials)
dev_streams = dev_trials[["key", "cell", "protocol", "label", "face_person"]].assign(ca=dev_score)
for i, s in enumerate(dev_per_seed):
    dev_streams[f"ca_s{i}"] = s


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


def bootstrap_ci(table, score_column, n, seed=0):
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    samples = pd.DataFrame([eer_table(pd.concat([by_person[p] for p in rng.choice(people, len(people))]), score_column)
                            for _ in range(n)])
    return {c: (float(samples[c].quantile(0.025)), float(samples[c].quantile(0.975))) for c in samples.columns}


for p in ("g", "ng"):
    d = oof_streams[(oof_streams["protocol"] == p) & oof_streams["cell"].isin(["v4_en", "en_ext"])]
    print(f"  OOF {p}: EER CA {compute_eer(d['ca'], d['label']):.2f}")
table = pd.DataFrame({"CA (10 seed)": eer_table(dev_streams, "ca"),
                      "CA seed 0": eer_table(dev_streams, "ca_s0")}).T
ci = bootstrap_ci(dev_streams, "ca", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4: {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")

oof_streams.to_csv(OUT / "streams_ca_oof.csv", index=False)
dev_streams.to_csv(OUT / "streams_ca_dev.csv", index=False)
json.dump({"table": table.round(4).to_dict(orient="index"), "ci95": ci,
           "config": {"abl": ABL, "abl_tag": ABL_TAG, "dim": DIM, "dropout": [FACE_DROPOUT, VOICE_DROPOUT], "margin": MARGIN, "scale": SCALE,
                      "w_con": W_CON, "w_proto": W_PROTO, "w_same_gender": W_SAME_GENDER,
                      "temperature": [TEMP_START, TEMP_END, TEMP_FROM], "epochs": EPOCHS, "ids_per_batch": IDS_PER_BATCH,
                      "aux_ids": AUX_IDS, "seeds": N_SEEDS, "face_blocks": FACE_BLOCKS, "voice_blocks": VOICE_BLOCKS,
                      "main_rows": int(len(main_rows)), "aux_rows": int(len(aux_rows)),
                      "aux_exclude": len(AUX_EXCLUDE), "main_weight": MAIN_WEIGHT, "seed_offset": SEED_OFFSET,
                      "nest_outer": NEST_OUTER,
                      "swap": [SWAP_SOURCE, SWAP_MODE, SWAP_SEED] if SWAP_SOURCE else None}},
          open(OUT / "results_ca.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
if DIAG:
    pd.DataFrame(DIAG_ROWS).to_csv(OUT / "diag_ca.csv", index=False)
print("đã lưu", OUT / "streams_ca_dev.csv", flush=True)
