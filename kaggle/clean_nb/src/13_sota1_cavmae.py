# %% [markdown]
# # Dòng 4. SOTA 1: Cross-modal Contrastive (Chen và cộng sự, ACM MM 2024)
#
# Bài của Chen và cộng sự (arXiv 2408.02025, hạng 2 FAME 2024) dùng hai nhánh Transformer, mỗi nhánh 11 lớp riêng cho một phương thức cộng một lớp dùng chung, đã học trước trên dữ liệu âm thanh–hình ảnh, rồi tinh chỉnh bằng InfoNCE có giám sát từ giọng sang mặt. Cấu trúc đó khớp với CAV-MAE (Gong và cộng sự, ICLR 2023), nên notebook dùng checkpoint CAV-MAE-Scale++ công khai, học trước trên AudioSet.
#
# Bài không công bố code huấn luyện và không ghi siêu tham số. Mọi giá trị bài không ghi là lựa chọn của nhóm, ghi trước trong `Experiment/REPRO-01/README.md` §4. Notebook **không** tái lập bước chaining-cluster của bài: bước đó gom cụm K-Means trên toàn bộ file thử, tức dùng thông tin của các cặp thử khác, trái luật FLAG. Bài có báo bản bỏ bước này ("w/o Score Refine"). Giai đoạn học trước trên VoxCeleb1 và dữ liệu tự cào của bài cũng không tái lập.
#
# Quy trình có hai pha. Pha A học 20 epoch trên 80 % người train và đo EER trên 20 % còn lại sau mỗi epoch để chọn số epoch E\*. Pha B học lại trên toàn bộ người train đúng E\* epoch, rồi chấm dev. Mỗi lượt chạy một seed (biến môi trường `SEED`, mặc định 1); ba seed chạy ở ba lượt.
#
# Cần gắn dataset `ngnnguynchn/flag2027-1354-traindev-p`, bật Internet (tải code CAV-MAE từ GitHub và checkpoint từ Dropbox), GPU T4. Mỗi seed chạy khoảng 4–7 giờ. Kết quả là `scores_row4_s<seed>.csv` và `results_row4_s<seed>.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Cell này tải code CAV-MAE và sửa hai chỗ cho thư viện mới. Bản timm mới không còn tham số `qk_scale` trong lớp `Attention`; repo đặt giá trị này bằng `None`, nên bỏ nó đi không đổi phép tính. Numpy mới bỏ bí danh `np.float`, nên nó được thay bằng `np.float64`, đúng kiểu mà bí danh cũ trỏ tới. Các con số của công thức nằm trong khối Cấu hình.

# %%
print("[cell] 1. chuẩn bị: code CAV-MAE, cấu hình, tìm dữ liệu", flush=True)
print("[boot] dòng 4: CAV-MAE + InfoNCE có giám sát", flush=True)

import os, re, glob, io, json, math, random, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_curve

# ---------------- Cấu hình ----------------
SEED = int(os.environ.get("SEED", "1"))
ROW = f"row4_s{SEED}"
# CAV-MAE-Scale++ (âm thanh + hình ảnh). Link Dropbox của tác giả có lúc bị khoá tạm vì quá lưu lượng (26/11): khi đó đặt
# CAVMAE_URL tới một bản sao của đúng file audio_model.21.pth.
CHECKPOINT_URL = os.environ.get("CAVMAE_URL", "https://www.dropbox.com/s/l5t5geufdy3qvnv/audio_model.21.pth?dl=1")
EMBED_DIM = 256              # số chiều của không gian chung sau lớp chiếu
TEMPERATURE = 0.07
PERSONS_PER_BATCH, PAIRS_PER_PERSON = 32, 2
LR_BACKBONE, LR_HEADS, WEIGHT_DECAY = 1e-5, 1e-4, 1e-4
EPOCHS_PHASE_A = 20
AUDIO_FRAMES = 1024          # 10.24 s fbank, 10 ms một khung
INNER_FRACTION = 0.2
INNER_PAIRS_PER_PERSON = 10
N_BOOTSTRAP = 1000
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử nhanh để kiểm code
if SMOKE:
    PERSONS_PER_BATCH, EPOCHS_PHASE_A, N_BOOTSTRAP = 4, 1, 20

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_row4")
OUT.mkdir(parents=True, exist_ok=True)
WORK = OUT / "_work"
WORK.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SOURCE_NAME = {"v4": "btc_v4", "mav_v1": "mavceleb_v1", "mav_v2": "mavceleb_v2"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_base(split):
    # Trả về thư mục B sao cho B/<split>/split_tables tồn tại.
    for root in [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]:
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


CAVMAE_DIR = WORK / "cav-mae"
if not CAVMAE_DIR.exists():
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/YuanGongND/cav-mae", str(CAVMAE_DIR)], check=True)
model_file = CAVMAE_DIR / "src/models/cav_mae.py"
model_file.write_text(re.sub(r"qk_scale=qk_scale,\s*", "", model_file.read_text()))
for code in (CAVMAE_DIR / "src/models").glob("*.py"):
    code.write_text(re.sub(r"np\.float\b", "np.float64", code.read_text()))
sys.path.insert(0, str(CAVMAE_DIR / "src"))

set_seed(SEED)
TRAIN_BASE, DEV_BASE = find_base("train"), find_base("dev")
print("seed", SEED, "| thiết bị", DEVICE, "| train", TRAIN_BASE, "| dev", DEV_BASE)

# %% [markdown]
# ## Cell 2. Dữ liệu: file media của train, split trong, cặp thử dev
#
# Bảng `train/split_tables/manifest.csv` cho từng file media của train: người, giới, nhóm danh tính, video. Hàm `dataset_path` đổi đường dẫn trong bảng sang đường dẫn thật trên đĩa. Ảnh mặt được đọc nguyên trạng (ảnh đã cắt sẵn, không phát hiện lại khuôn mặt). Giọng được đọc thành sóng một kênh 16 kHz.
#
# Split trong và cặp thử trong được dựng y như dòng 1: để riêng 20 % nhóm danh tính, chia đều theo giới; mỗi người của split trong có 10 cặp đúng (khác video khi có thể) và 10 cặp sai cùng giới.

# %%
print("[cell] 2. bảng media train, split trong, cặp thử dev", flush=True)


def dataset_path(split_relpath, split):
    source, rest = split_relpath.split("/", 1)
    base = TRAIN_BASE if split == "train" else DEV_BASE
    return str(base / split / SOURCE_NAME[source] / rest)


def load_audio(path):
    # Sóng một kênh, 16 kHz, float32.
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if sr != 16000:
        wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, 16000).numpy()
    return wave


def load_image(path):
    return Image.open(path).convert("RGB")


manifest = pd.read_csv(TRAIN_BASE / "train/split_tables/manifest.csv")
manifest["path"] = [dataset_path(p, "train") for p in manifest["relpath"]]
persons = pd.read_csv(TRAIN_BASE / "train/split_tables/persons.csv")
faces = manifest[manifest["kind"] == "face"].reset_index(drop=True)
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
persons = persons[persons["person"].isin(set(faces["person"]) & set(voices["person"]))]
if SMOKE:   # vài người, vài file mỗi người
    persons = persons.groupby("src").head(6)
    faces = faces[faces["person"].isin(persons["person"])].groupby("person").head(4).reset_index(drop=True)
    voices = voices[voices["person"].isin(persons["person"])].groupby("person").head(3).reset_index(drop=True)
N_LABELLED_VOICES = len(voices)   # ngân sách bước của công thức: số file giọng người có nhãn / số cặp mỗi lô
AUX_SOURCES = ["voxceleb2", "voxblink"]


def find_manifest():
    for root in [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]:
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, "MANIFEST.csv"))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError("không thấy MANIFEST.csv của dataset flag2027-1354-traindev-p")


def aux_media():
    # Mặt và giọng của người phụ VoxCeleb2 / VoxBlink trong tập train; khoá người `nguồn|người` như notebook 09.
    m = pd.read_csv(find_manifest(), usecols=["split", "source", "kind", "relpath", "person"])
    m = m[(m["split"] == "train") & m["source"].isin(AUX_SOURCES)].copy()
    m["person"] = m["source"] + "|" + m["person"].astype(str)
    m["video"] = [p.split("/")[4] for p in m["relpath"]]
    m["path"] = [str(TRAIN_BASE / p) for p in m["relpath"]]
    if SMOKE:
        keep = m.groupby("source")["person"].apply(lambda s: sorted(set(s))[:6]).explode()
        m = m[m["person"].isin(keep)].groupby(["person", "kind"]).head(4)
    return m[m["kind"] == "face"], m[m["kind"] == "voice"]


# Mọi dòng của bảng học trên cùng một tập train: người có nhãn cộng người phụ VoxCeleb2 / VoxBlink. Người phụ chỉ vào
# danh sách người học (pha A và pha B), không vào split trong; số bước mỗi epoch giữ theo người có nhãn.
aux_faces, aux_voices = aux_media()
AUX_PERSONS = sorted(set(aux_faces["person"]) & set(aux_voices["person"]))
columns = ["person", "video", "path"]
faces = pd.concat([faces[columns], aux_faces[columns]], ignore_index=True)
voices = pd.concat([voices[columns], aux_voices[columns]], ignore_index=True)
print(f"người phụ: {len(AUX_PERSONS)} người, {len(aux_faces)} mặt, {len(aux_voices)} giọng", flush=True)


def inner_split(person_table, fraction, seed):
    rng = np.random.default_rng(seed)
    group_gender = person_table.groupby("group")["gender"].first()
    inner_groups = set()
    for gender, groups in group_gender.groupby(group_gender):
        k = max(1, int(round(fraction * len(groups))))
        inner_groups |= set(rng.choice(sorted(groups.index), k, replace=False))
    inner = person_table["group"].isin(inner_groups)
    return sorted(person_table[~inner]["person"]), person_table[inner]


def inner_trials(inner_persons, seed):
    # Danh sách (đường dẫn mặt, đường dẫn giọng, nhãn) cho split trong.
    rng = np.random.default_rng(seed)
    f_by = {p: d for p, d in faces[faces["person"].isin(inner_persons["person"])].groupby("person")}
    v_by = {p: d for p, d in voices[voices["person"].isin(inner_persons["person"])].groupby("person")}
    gender = dict(zip(inner_persons["person"], inner_persons["gender"]))
    group = dict(zip(inner_persons["person"], inner_persons["group"]))
    people = sorted(set(f_by) & set(v_by))
    rows = []
    for p in people:
        negatives = [q for q in people if group[q] != group[p] and gender[q] == gender[p]]
        for _ in range(INNER_PAIRS_PER_PERSON):
            f = f_by[p].iloc[rng.integers(len(f_by[p]))]
            other = v_by[p][v_by[p]["video"] != f["video"]]
            pool = other if len(other) else v_by[p]
            rows.append((f["path"], pool.iloc[rng.integers(len(pool))]["path"], 1))
            if negatives:
                q = negatives[rng.integers(len(negatives))]
                rows.append((f["path"], v_by[q].iloc[rng.integers(len(v_by[q]))]["path"], 0))
    return pd.DataFrame(rows, columns=["face_path", "voice_path", "label"])


fit_persons, inner_persons = inner_split(persons, INNER_FRACTION, SEED)
inner = inner_trials(inner_persons, SEED)
trials = pd.read_csv(DEV_BASE / "dev/split_tables/trials.csv")
if SMOKE:   # smoke: vài cặp mỗi (ô, giao thức, nhãn), đủ để chạy hết phần chấm điểm
    trials = trials.groupby(["cell", "protocol", "label"]).head(10).reset_index(drop=True)
trials["face_path"] = [dataset_path(p, "dev") for p in trials["face"]]
trials["voice_path"] = [dataset_path(p, "dev") for p in trials["voice"]]
STEPS_PER_EPOCH = 3 if SMOKE else math.ceil(N_LABELLED_VOICES / (PERSONS_PER_BATCH * PAIRS_PER_PERSON))
print(f"train: {len(faces)} mặt, {len(voices)} giọng, {len(persons)} người; split trong {len(inner_persons)} người, {len(inner)} cặp")
print(f"dev: {len(trials)} cặp; {STEPS_PER_EPOCH} bước mỗi epoch")

# %% [markdown]
# ## Cell 3. Mô hình CAV-MAE, tiền xử lý và hàm mất mát
#
# `new_model` nạp checkpoint và bỏ phần giải mã (chỉ dùng để học trước). `encode_audio` và `encode_face` chạy mỗi phương thức qua 11 lớp riêng rồi lớp dùng chung, lấy trung bình mọi token làm vectơ 768 chiều. Một lớp tuyến tính riêng cho từng phía đưa vectơ về 256 chiều. Checkpoint gradient theo từng khối giúp vừa bộ nhớ GPU T4.
#
# Giọng thành fbank Kaldi 128 dải, mỗi khung 10 ms, rồi cắt hoặc đệm về 1 024 khung (10.24 s). Khi học, đoạn cắt được chọn ngẫu nhiên; khi chấm, lấy đoạn giữa. Fbank được chuẩn hoá bằng hằng số của CAV-MAE. Ảnh mặt được đưa về 224 × 224 (bicubic, cắt giữa) với trung bình và độ lệch chuẩn ImageNet, như transform của CAV-MAE.
#
# `supervised_infonce` là phương trình (1) của bài với giọng làm mỏ neo: mỗi giọng phải tìm ra các mặt cùng người trong lô, mọi mặt cùng người đều tính là đúng.

# %%
print("[cell] 3. mô hình CAV-MAE, tiền xử lý, hàm mất mát", flush=True)
from torch.utils.checkpoint import checkpoint
from models.cav_mae import CAVMAE

checkpoint_path = WORK / "cavmae_scale_pp.pth"
if not checkpoint_path.exists():
    torch.hub.download_url_to_file(CHECKPOINT_URL, str(checkpoint_path))
with open(checkpoint_path, "rb") as f:
    head = f.read(16)
if not (head.startswith(b"PK") or head.startswith(b"\x80")):        # zip của torch.save hoặc pickle cũ
    checkpoint_path.unlink()
    message = f"file tải từ {CHECKPOINT_URL} không phải checkpoint (đầu file {head[:15]!r}); Dropbox có thể đang khoá link"
    if not SMOKE:
        raise RuntimeError(message + ": đặt CAVMAE_URL tới bản sao của audio_model.21.pth")
    print("  CẢNH BÁO:", message, "-> smoke chạy với trọng số ngẫu nhiên để kiểm phần còn lại của code", flush=True)
    checkpoint_path = None


def new_model():
    model = CAVMAE(audio_length=AUDIO_FRAMES, modality_specific_depth=11, norm_pix_loss=True, tr_pos=False)
    state = {} if checkpoint_path is None else torch.load(checkpoint_path, map_location="cpu", weights_only=False)   # checkpoint chính thức của CAV-MAE có đối tượng ngoài tensor
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, _ = model.load_state_dict(state, strict=False)
    assert checkpoint_path is None or not [k for k in missing if not k.startswith("decoder")], "thiếu trọng số của phần mã hoá"
    for name in ("decoder_embed", "decoder_blocks", "decoder_norm", "decoder_pred_a", "decoder_pred_v",
                 "decoder_modality_a", "decoder_modality_v", "decoder_pos_embed_a", "decoder_pos_embed_v", "mask_token"):
        if hasattr(model, name):
            delattr(model, name)
    return model.to(DEVICE)


def run_blocks(blocks, x, *args):
    for block in blocks:
        x = checkpoint(block, x, *args, use_reentrant=False) if torch.is_grad_enabled() else block(x, *args)
    return x


def encode_audio(model, fbank):            # fbank: (B, 1024, 128)
    x = model.patch_embed_a(fbank.unsqueeze(1).transpose(2, 3)) + model.pos_embed_a + model.modality_a
    x = run_blocks(model.blocks_a, x)
    x = run_blocks(model.blocks_u, x, "a")
    return model.norm_a(x).mean(dim=1)


def encode_face(model, image):             # image: (B, 3, 224, 224)
    x = model.patch_embed_v(image) + model.pos_embed_v + model.modality_v
    x = run_blocks(model.blocks_v, x)
    x = run_blocks(model.blocks_u, x, "v")
    return model.norm_v(x).mean(dim=1)


FACE_TRANSFORM = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize([0.4850, 0.4560, 0.4060], [0.2290, 0.2240, 0.2250])])


def audio_fbank(wave, rng=None):
    # Fbank 1024 x 128 đã chuẩn hoá; rng = None thì lấy đoạn giữa.
    x = torch.from_numpy(np.ascontiguousarray(wave))[None]
    x = x - x.mean()
    fb = torchaudio.compliance.kaldi.fbank(x, htk_compat=True, sample_frequency=16000, use_energy=False,
                                           window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)
    n = fb.shape[0]
    if n < AUDIO_FRAMES:
        fb = F.pad(fb, (0, 0, 0, AUDIO_FRAMES - n))
    elif n > AUDIO_FRAMES:
        start = int(rng.integers(n - AUDIO_FRAMES + 1)) if rng is not None else (n - AUDIO_FRAMES) // 2
        fb = fb[start:start + AUDIO_FRAMES]
    return (fb + 5.081) / 4.4849


def supervised_infonce(voice_emb, face_emb, person_ids):
    # Mỏ neo là giọng; mọi mặt cùng người trong lô là cặp đúng.
    v, f = F.normalize(voice_emb, dim=1), F.normalize(face_emb, dim=1)
    log_prob = (v @ f.T / TEMPERATURE).log_softmax(dim=1)
    same = (person_ids[:, None] == person_ids[None, :]).float()
    return -((log_prob * same).sum(dim=1) / same.sum(dim=1)).mean()

# %% [markdown]
# ## Cell 4. Lấy lô và tính vectơ
#
# Mỗi lô có 32 người, mỗi người 2 cặp. Mỗi cặp gồm một file giọng ngẫu nhiên của người đó và một khung mặt của **video khác** (nếu người đó chỉ có một video thì lấy video đó). Tám luồng đọc file song song để GPU không phải chờ đĩa.
#
# `embed_files` tính vectơ đã chuẩn hoá cho một danh sách file, dùng khi đo EER trong và khi chấm dev.

# %%
print("[cell] 4. lấy lô, tính vectơ", flush=True)
POOL = ThreadPoolExecutor(8)
face_paths_by_person = {p: d for p, d in faces.groupby("person")}
voice_paths_by_person = {p: d for p, d in voices.groupby("person")}


def face_tensor(path):
    return FACE_TRANSFORM(load_image(path))


def voice_tensor(path, seed=None):
    return audio_fbank(load_audio(path), None if seed is None else np.random.default_rng(seed))


def sample_batch(person_list, rng):
    chosen = rng.choice(person_list, PERSONS_PER_BATCH, replace=False)
    voice_files, face_files, ids = [], [], []
    for j, p in enumerate(chosen):
        v_table, f_table = voice_paths_by_person[p], face_paths_by_person[p]
        for _ in range(PAIRS_PER_PERSON):
            v = v_table.iloc[rng.integers(len(v_table))]
            other = f_table[f_table["video"] != v["video"]]
            pool = other if len(other) else f_table
            voice_files.append((v["path"], int(rng.integers(1 << 30))))
            face_files.append(pool.iloc[rng.integers(len(pool))]["path"])
            ids.append(j)
    voice_batch = torch.stack(list(POOL.map(lambda a: voice_tensor(*a), voice_files)))
    face_batch = torch.stack(list(POOL.map(face_tensor, face_files)))
    return voice_batch, face_batch, torch.tensor(ids)


@torch.no_grad()
def embed_files(model, heads, paths, kind, batch_size=32):
    model.eval()
    out = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            if kind == "face":
                z = heads["face"](encode_face(model, torch.stack(list(POOL.map(face_tensor, chunk))).to(DEVICE)))
            else:
                z = heads["voice"](encode_audio(model, torch.stack(list(POOL.map(voice_tensor, chunk))).to(DEVICE)))
        out.append(F.normalize(z.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    false_accept, true_accept, _ = roc_curve(labels, scores)
    false_reject = 1 - true_accept
    i = np.argmin(np.abs(false_reject - false_accept))
    return 100 * (false_accept[i] + false_reject[i]) / 2


def score_pairs(model, heads, pairs):
    # Cosine cho từng cặp của bảng pairs (cột face_path, voice_path).
    face_files, voice_files = sorted(set(pairs["face_path"])), sorted(set(pairs["voice_path"]))
    zf = embed_files(model, heads, face_files, "face")
    zv = embed_files(model, heads, voice_files, "voice")
    fi = {p: i for i, p in enumerate(face_files)}
    vi = {p: i for i, p in enumerate(voice_files)}
    return (zf[pairs["face_path"].map(fi).to_numpy()] * zv[pairs["voice_path"].map(vi).to_numpy()]).sum(axis=1)

# %% [markdown]
# ## Cell 5. Pha A (chọn số epoch) và pha B (học lại)
#
# `train` tạo mô hình mới từ checkpoint, hai lớp chiếu, và AdamW với hai tốc độ học (1e-5 cho backbone, 1e-4 cho lớp chiếu), lịch cosine trên toàn bộ số bước. Một epoch là số file giọng train chia cho 64 bước. Phép tính chạy ở fp16 để nhanh hơn.
#
# Pha A học trên người của `fit_persons` và đo EER trong sau mỗi epoch; E\* là epoch có EER trong thấp nhất. Pha B học lại từ đầu trên mọi người train, đúng E\* epoch. Log in mỗi 100 bước để biết notebook còn chạy.

# %%
print("[cell] 5. pha A chọn epoch, pha B học lại", flush=True)


def train(person_list, epochs, evaluate_each_epoch):
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = new_model()
    heads = nn.ModuleDict({"voice": nn.Linear(768, EMBED_DIM), "face": nn.Linear(768, EMBED_DIM)}).to(DEVICE)
    optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": LR_BACKBONE},
                                   {"params": heads.parameters(), "lr": LR_HEADS}], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs * STEPS_PER_EPOCH))
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    history, t0 = [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for step in range(STEPS_PER_EPOCH):
            voice_batch, face_batch, ids = sample_batch(person_list, rng)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                v = heads["voice"](encode_audio(model, voice_batch.to(DEVICE)))
                f = heads["face"](encode_face(model, face_batch.to(DEVICE)))
            loss = supervised_infonce(v.float(), f.float(), ids.to(DEVICE))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step % 100 == 0:
                print(f"epoch {epoch} bước {step}/{STEPS_PER_EPOCH}  loss {loss.item():.3f}  ({(time.time() - t0) / 3600:.2f} h)", flush=True)
        if evaluate_each_epoch:
            eer = compute_eer(score_pairs(model, heads, inner), inner["label"])
            history.append({"epoch": epoch, "inner_eer": eer})
            print(f"pha A epoch {epoch}: EER trong {eer:.2f}", flush=True)
    return model, heads, history


_, _, history = train(list(fit_persons) + AUX_PERSONS, EPOCHS_PHASE_A, True)
best_epoch = min(history, key=lambda h: h["inner_eer"])["epoch"]
print(f"E* = {best_epoch} (EER trong {min(h['inner_eer'] for h in history):.2f})", flush=True)
torch.cuda.empty_cache()
model, heads, _ = train(sorted(persons["person"]) + AUX_PERSONS, best_epoch, False)

# %% [markdown]
# ## Cell 6. Chấm dev và bảng EER
#
# Điểm của một cặp là cosine giữa vectơ giọng và vectơ mặt. Bảng EER gồm bốn cột như điểm của Ban tổ chức (Urdu thay Bangla) cùng VAL4, kèm khoảng tin cậy bootstrap theo người mặt, giống dòng 1. Notebook tổng hợp sẽ ghép ba seed.

# %%
print("[cell] 6. chấm dev, bảng EER, lưu kết quả", flush=True)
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


scores = trials[["key", "cell", "protocol", "label", "face_person"]].copy()
scores["score"] = score_pairs(model, heads, trials)
table = pd.DataFrame({f"seed {SEED}": eer_table(scores, "score")}).T
ci = bootstrap_ci(scores, "score", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4: {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")
scores.to_csv(OUT / f"scores_{ROW}.csv", index=False)
json.dump({"row": ROW, "seed": SEED, "best_epoch": best_epoch, "inner_history": history,
           "table": table.round(4).to_dict(orient="index"), "ci95": ci},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
import shutil
shutil.rmtree(WORK, ignore_errors=True)   # không giữ code và checkpoint CAV-MAE trong output
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
