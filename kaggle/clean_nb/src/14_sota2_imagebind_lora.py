# %% [markdown]
# # Dòng 5. SOTA 2: ImageBind-LoRA (Farhadipour và cộng sự, 2025)
#
# Bài của Farhadipour và cộng sự (arXiv 2512.02759, hạng 2 FAME 2026) tinh chỉnh ImageBind-Huge bằng LoRA trên các lớp chú ý của hai nhánh ảnh và âm thanh, thêm một lớp chiếu tuyến tính cho mỗi phía, học bằng mất mát tương phản đối xứng có khai thác mẫu âm khó. Notebook làm theo bản "ImageBind-Official" của bài; biến thể học thêm tiếng Ả Rập của VoxBlink không tái lập vì dữ liệu đó không có trong `train/`.
#
# Những gì bài không ghi là lựa chọn của nhóm (ghi trước trong `Experiment/REPRO-01/README.md` §4 và §10). LoRA hạng 4, hệ số 8, gắn vào phép chiếu qkv và phép chiếu đầu ra của **mọi** lớp chú ý ở cả hai nhánh, dạng cộng thẳng vào trọng số (W + (α / r)·B·A, B bắt đầu bằng 0) nên không có dropout LoRA. Mẫu âm khó được đánh trọng số theo Robinson và cộng sự (2021), β = 1, τ = 0.07.
#
# Học hai giai đoạn. Giai đoạn 1 chỉ học hai lớp chiếu 1 024 → 512 trên vectơ ImageBind giữ nguyên, 5 epoch. Giai đoạn 2 học cả LoRA lẫn lớp chiếu, 15 epoch, có trần 9 giờ: hết giờ thì dừng, chấm với những gì đã học và ghi số epoch thật. Mỗi lượt chạy một seed (biến môi trường `SEED`).
#
# Cần gắn dataset `ngnnguynchn/flag2027-1354-traindev-p`, bật Internet (cài ImageBind, tải trọng số), GPU T4 × 2: nhánh ảnh chạy trên GPU 0, nhánh âm thanh trên GPU 1. Mỗi seed khoảng 10–11 giờ. Kết quả là `scores_row5_s<seed>.csv`, `results_row5_s<seed>.json` và trọng số `row5_s<seed>.pt`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# ImageBind được cài từ GitHub, không kèm phụ thuộc. Module `imagebind.data` của gói cần pytorchvideo, vốn khó cài, nên cell thay nó bằng một module rỗng; Cell 2 tự cài lại hai bộ nạp ảnh và âm thanh theo đúng công thức của ImageBind. Trọng số lấy từ một bản sao trên Hugging Face ghim theo commit, vì link gốc của Meta không còn hoạt động từ 12/11/2026.

# %%
print("[cell] 1. chuẩn bị: cài ImageBind, cấu hình, tìm dữ liệu", flush=True)
print("[boot] dòng 5: ImageBind-LoRA", flush=True)
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "iopath", "ftfy", "regex", "fvcore", "timm"], check=True)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps", "git+https://github.com/facebookresearch/ImageBind"], check=True)

import os, glob, json, math, random, time, types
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
ROW = f"row5_s{SEED}"
WEIGHTS_URL = ("https://huggingface.co/PKU-Alignment/AnyRewardModel/resolve/"
               "40c7e2ade237848a194b2b77517da024c4ec8532/imagebind/imagebind_huge.pth")
LORA_RANK, LORA_ALPHA = 4, 8.0
HEAD_DIM = 512
TEMPERATURE, HARD_NEGATIVE_BETA = 0.07, 1.0
STAGE1_EPOCHS, STAGE1_LR, STAGE1_BATCH = 5, 1e-3, 32
STAGE2_EPOCHS, STAGE2_LR, STAGE2_BATCH = 15, 1e-4, 16
STAGE2_BUDGET_HOURS = float(os.environ.get("BUDGET_H", "9.0"))
N_BOOTSTRAP = 1000
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử nhanh để kiểm code
if SMOKE:
    STAGE1_EPOCHS, STAGE2_EPOCHS, STAGE1_BATCH, STAGE2_BATCH, N_BOOTSTRAP = 1, 1, 8, 4, 20

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_row5")
OUT.mkdir(parents=True, exist_ok=True)
SOURCE_NAME = {"v4": "btc_v4", "mav_v1": "mavceleb_v1", "mav_v2": "mavceleb_v2"}
GPU_VISION = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
GPU_AUDIO = torch.device("cuda:1") if torch.cuda.device_count() > 1 else GPU_VISION


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_base(split):
    for root in [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]:
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


set_seed(SEED)
TRAIN_BASE, DEV_BASE = find_base("train"), find_base("dev")
print("seed", SEED, "| GPU ảnh", GPU_VISION, "| GPU âm thanh", GPU_AUDIO)

# %% [markdown]
# ## Cell 2. Dữ liệu và hai bộ nạp của ImageBind
#
# Ảnh mặt qua bộ nạp ảnh chuẩn: 224 × 224, bicubic, cắt giữa, chuẩn hoá theo hằng số CLIP. Giọng qua bộ nạp âm thanh chuẩn (`imagebind_audio_clips`): ba đoạn 2 giây đặt đều từ đầu tới cuối file, mỗi đoạn trừ trung bình, thành fbank Kaldi 128 dải × 204 khung, rồi chuẩn hoá bằng hằng số của ImageBind. Mô hình lấy trung bình vectơ của ba đoạn.
#
# Mọi dòng của bảng học trên cùng một tập train: người có nhãn (bản 4, MAV-Celeb bản 1 và 2) cộng người phụ VoxCeleb2 và VoxBlink (`aux_media`, khoá người `nguồn|người` như notebook 09). Để giữ đúng ngân sách học của công thức, một epoch vẫn có `N_EPOCH` file giọng (bằng số file giọng của người có nhãn), nhưng các file này được rút ngẫu nhiên, không lặp, từ toàn bộ tập train ở mỗi epoch. Mỗi file giọng ghép với một khung mặt của cùng người, ở video khác khi có (`face_for`). `epoch_batches` chia các file giọng thành lô gồm những người khác nhau, nên trong một lô mọi cặp ngoài đường chéo đều là cặp sai.

# %%
print("[cell] 2. bảng media, bộ nạp ảnh / âm thanh, lô", flush=True)


def dataset_path(split_relpath, split):
    source, rest = split_relpath.split("/", 1)
    base = TRAIN_BASE if split == "train" else DEV_BASE
    return str(base / split / SOURCE_NAME[source] / rest)


def load_audio(path):
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if sr != 16000:
        wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, 16000).numpy()
    return wave


FACE_TRANSFORM = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])


def imagebind_audio_clips(wave, n_clips=3, clip_seconds=2.0, sr=16000, mel_bins=128, frames=204, mean=-4.268, std=9.138):
    # (n_clips, 1, 128, 204): các đoạn 2 s đặt đều từ đầu tới cuối file, như imagebind.data.load_and_transform_audio_data.
    last_start = max(len(wave) / sr - clip_seconds, 0.0)
    clips = []
    for k in range(n_clips):
        start = last_start * k / max(n_clips - 1, 1)
        seg = torch.from_numpy(np.ascontiguousarray(wave[int(start * sr):int((start + clip_seconds) * sr)]))[None]
        if seg.shape[1] < 400:                       # ngắn hơn một cửa sổ 25 ms
            seg = F.pad(seg, (0, 400 - seg.shape[1]))
        seg = seg - seg.mean()
        fb = torchaudio.compliance.kaldi.fbank(seg, htk_compat=True, sample_frequency=sr, use_energy=False,
                                               window_type="hanning", num_mel_bins=mel_bins, dither=0.0,
                                               frame_length=25, frame_shift=10).T
        fb = F.pad(fb, (0, frames - fb.shape[1])) if fb.shape[1] < frames else fb[:, :frames]
        clips.append((fb[None] - mean) / std)
    return torch.stack(clips)


manifest = pd.read_csv(TRAIN_BASE / "train/split_tables/manifest.csv")
manifest["path"] = [dataset_path(p, "train") for p in manifest["relpath"]]
faces = manifest[manifest["kind"] == "face"].reset_index(drop=True)
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
if SMOKE:
    keep = manifest.groupby("src")["person"].apply(lambda s: sorted(set(s))[:6]).explode()
    faces = faces[faces["person"].isin(keep)].groupby("person").head(4).reset_index(drop=True)
    voices = voices[voices["person"].isin(keep)].groupby("person").head(3).reset_index(drop=True)
N_EPOCH = len(voices)   # số file giọng mỗi epoch = số file giọng của người có nhãn (ngân sách của công thức)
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


aux_faces, aux_voices = aux_media()
columns = ["person", "video", "path"]
faces = pd.concat([faces[columns], aux_faces[columns]], ignore_index=True)
voices = pd.concat([voices[columns], aux_voices[columns]], ignore_index=True)
face_index_by_person = {p: d.index.to_numpy() for p, d in faces.groupby("person")}
voices = voices[voices["person"].isin(face_index_by_person)].reset_index(drop=True)
FACE_VIDEO = faces["video"].astype(str).to_numpy()
VOICE_PERSON = voices["person"].to_numpy()
VOICE_VIDEO = voices["video"].astype(str).to_numpy()
print(f"người phụ: {aux_voices['person'].nunique()} người, {len(aux_faces)} mặt, {len(aux_voices)} giọng; "
      f"mỗi epoch {N_EPOCH} file giọng rút từ {len(voices)}", flush=True)
trials = pd.read_csv(DEV_BASE / "dev/split_tables/trials.csv")
if SMOKE:   # smoke: vài cặp mỗi (ô, giao thức, nhãn), đủ để chạy hết phần chấm điểm
    trials = trials.groupby(["cell", "protocol", "label"]).head(10).reset_index(drop=True)
trials["face_path"] = [dataset_path(p, "dev") for p in trials["face"]]
trials["voice_path"] = [dataset_path(p, "dev") for p in trials["voice"]]


def face_for(voice_k, rng):
    # Chỉ số một khung mặt của người nói file giọng voice_k, ở video khác khi có.
    candidates = face_index_by_person[VOICE_PERSON[voice_k]]
    other = candidates[FACE_VIDEO[candidates] != VOICE_VIDEO[voice_k]]
    candidates = other if len(other) else candidates
    return int(candidates[rng.integers(len(candidates))])


def epoch_batches(batch_size, rng, pool=None):
    # Các file giọng của một epoch (mặc định: N_EPOCH file rút không lặp từ toàn bộ train), mỗi file đúng một lần,
    # chia thành lô gồm những người khác nhau; lô lẻ còn 1 file bị bỏ.
    if pool is None:
        pool = rng.choice(len(voices), min(N_EPOCH, len(voices)), replace=False)
    pending = list(rng.permutation(pool))
    person = VOICE_PERSON
    batches = []
    while pending:
        current, seen, rest = [], set(), []
        for k in pending:
            if person[k] in seen:
                rest.append(k)
                continue
            current.append(k)
            seen.add(person[k])
            if len(current) == batch_size:
                batches.append(current)
                current, seen = [], set()
        if len(current) >= 2:
            batches.append(current)
        pending = rest
    return batches


print(f"train: {len(faces)} mặt, {len(voices)} giọng; dev: {len(trials)} cặp")

# %% [markdown]
# ## Cell 3. ImageBind, LoRA và hàm mất mát
#
# `LoRAAttention` bọc một lớp `nn.MultiheadAttention` của ImageBind. Trọng số gốc giữ nguyên; khi chạy, trọng số dùng là W + (α / r)·B·A cho phép chiếu qkv và phép chiếu đầu ra. A khởi tạo ngẫu nhiên, B bằng 0, nên lúc đầu mô hình y hệt ImageBind gốc. `CheckpointBlock` tính lại phép tính của từng khối khi lan truyền ngược để tiết kiệm bộ nhớ.
#
# `contrastive_loss_hard_negative` là InfoNCE hai chiều. Mỗi mẫu âm được nhân trọng số tỉ lệ với exp(β · độ giống), chuẩn hoá để trung bình bằng 1, nên các mẫu âm giống mẫu dương nhiều hơn bị phạt nặng hơn (Robinson và cộng sự 2021).

# %%
print("[cell] 3. ImageBind + LoRA, lớp chiếu, hàm mất mát", flush=True)
from torch.utils.checkpoint import checkpoint
sys.modules.setdefault("imagebind.data", types.ModuleType("imagebind.data"))
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

weights_path = OUT / "_imagebind_huge.pth"
if not weights_path.exists():
    torch.hub.download_url_to_file(WEIGHTS_URL, str(weights_path))
imagebind = imagebind_model.imagebind_huge(pretrained=False)
imagebind.load_state_dict(torch.load(weights_path, map_location="cpu"))
imagebind = imagebind.float().eval()
for p in imagebind.parameters():
    p.requires_grad_(False)


class LoRAAttention(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        d = attention.embed_dim
        self.scale = LORA_ALPHA / LORA_RANK
        self.A_qkv = nn.Parameter(torch.randn(LORA_RANK, d) / math.sqrt(d))
        self.B_qkv = nn.Parameter(torch.zeros(3 * d, LORA_RANK))
        self.A_out = nn.Parameter(torch.randn(LORA_RANK, d) / math.sqrt(d))
        self.B_out = nn.Parameter(torch.zeros(d, LORA_RANK))

    def forward(self, q, k=None, v=None, need_weights=False, attn_mask=None, **kwargs):
        # ImageBind bản mới gọi attn(x, attn_mask) và chờ một tensor; bản cũ gọi attn(q, k, v, ...) và lấy [0].
        self_attention = v is None
        if self_attention:
            q, attn_mask = q, k
            k = v = q
        a = self.attention
        if a.batch_first:
            q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        out, weights = F.multi_head_attention_forward(
            q, k, v, a.embed_dim, a.num_heads,
            a.in_proj_weight + self.scale * (self.B_qkv @ self.A_qkv), a.in_proj_bias,
            a.bias_k, a.bias_v, a.add_zero_attn, 0.0,
            a.out_proj.weight + self.scale * (self.B_out @ self.A_out), a.out_proj.bias,
            training=False, need_weights=False, attn_mask=attn_mask)
        if a.batch_first:
            out = out.transpose(0, 1)
        return out if self_attention else (out, weights)


class CheckpointBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, attn_mask=None):
        if torch.is_grad_enabled():
            return checkpoint(self.block, x, attn_mask, use_reentrant=False)
        return self.block(x, attn_mask=attn_mask)


lora_parameters = []
for modality, device in ((ModalityType.VISION, GPU_VISION), (ModalityType.AUDIO, GPU_AUDIO)):
    blocks = imagebind.modality_trunks[modality].blocks
    for i in range(len(blocks)):
        blocks[i].attn = LoRAAttention(blocks[i].attn)
        lora_parameters += [blocks[i].attn.A_qkv, blocks[i].attn.B_qkv, blocks[i].attn.A_out, blocks[i].attn.B_out]
        blocks[i] = CheckpointBlock(blocks[i])
    for part in (imagebind.modality_preprocessors, imagebind.modality_trunks, imagebind.modality_heads, imagebind.modality_postprocessors):
        part[modality].to(device)
print(f"LoRA: {sum(p.numel() for p in lora_parameters) / 1e6:.2f} triệu tham số")


def imagebind_embed(modality, x):
    # Vectơ ImageBind của một phương thức; âm thanh (B, đoạn, 1, 128, 204) lấy trung bình theo đoạn.
    device = GPU_VISION if modality == ModalityType.VISION else GPU_AUDIO
    x = x.to(device)
    has_clips = x.ndim >= 5
    if has_clips:
        batch, n_clips = x.shape[:2]
        x = x.reshape(batch * n_clips, *x.shape[2:])
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        tokens = imagebind.modality_preprocessors[modality](**{modality: x})
        z = imagebind.modality_trunks[modality](**tokens["trunk"])
        z = imagebind.modality_heads[modality](z, **tokens["head"])
        z = imagebind.modality_postprocessors[modality](z)
    z = z.float()
    return z.reshape(batch, n_clips, -1).mean(dim=1) if has_clips else z


face_head = nn.Linear(1024, HEAD_DIM).to(GPU_VISION)
voice_head = nn.Linear(1024, HEAD_DIM).to(GPU_VISION)


def contrastive_loss_hard_negative(face_emb, voice_emb):
    # InfoNCE hai chiều; mỗi người một cặp nên ngoài đường chéo đều là cặp sai.
    f, v = F.normalize(face_emb, dim=1), F.normalize(voice_emb, dim=1)
    sim = f @ v.T / TEMPERATURE
    n = len(sim)
    eye = torch.eye(n, dtype=torch.bool, device=sim.device)

    def one_direction(s):
        positive = s.diag()
        negative = s.masked_fill(eye, float("-inf"))
        weight = torch.softmax(HARD_NEGATIVE_BETA * negative, dim=1).detach() * (n - 1)   # trung bình bằng 1
        log_negative = torch.logsumexp(negative + torch.log(weight.clamp_min(1e-12)), dim=1)
        return (torch.logaddexp(positive, log_negative) - positive).mean()

    return 0.5 * (one_direction(sim) + one_direction(sim.T))

# %% [markdown]
# ## Cell 4. Đọc file song song và tính vectơ hàng loạt
#
# Tám luồng đọc ảnh và âm thanh song song. `embed_all` tính vectơ ImageBind (chưa qua lớp chiếu) cho một danh sách file; giai đoạn 1 dùng nó một lần cho toàn bộ train, Cell 6 dùng nó khi chấm dev.

# %%
print("[cell] 4. đọc file song song, tính vectơ hàng loạt", flush=True)
POOL = ThreadPoolExecutor(8)


def face_tensor(path):
    return FACE_TRANSFORM(Image.open(path).convert("RGB"))


def voice_tensor(path):
    return imagebind_audio_clips(load_audio(path))


@torch.no_grad()
def embed_all(paths, kind, batch_size=32):
    out = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        if kind == "face":
            out.append(imagebind_embed(ModalityType.VISION, torch.stack(list(POOL.map(face_tensor, chunk)))).cpu())
        else:
            out.append(imagebind_embed(ModalityType.AUDIO, torch.stack(list(POOL.map(voice_tensor, chunk)))).cpu())
    return torch.cat(out)

# %% [markdown]
# ## Cell 5. Giai đoạn 1 (chỉ lớp chiếu) và giai đoạn 2 (LoRA + lớp chiếu)
#
# Giai đoạn 1 rút một lần `N_EPOCH` file giọng từ toàn bộ train, ghép mỗi file với một khung mặt cố định (`face_for`), tính vectơ ImageBind gốc của các cặp này, rồi học hai lớp chiếu trên đó, nên rất nhanh (tính vectơ cho cả 300 nghìn file của tập train sẽ tốn vài giờ mỗi seed). Giai đoạn 2 bật LoRA và học lại toàn bộ đường đi qua ImageBind, với AdamW và lịch cosine như bài. Log in mỗi 200 bước. Khi vượt `STAGE2_BUDGET_HOURS`, vòng học dừng giữa epoch và notebook chấm với mô hình hiện có.

# %%
print("[cell] 5. giai đoạn 1 và giai đoạn 2", flush=True)
rng = np.random.default_rng(SEED)
t0 = time.time()
stage1_voices = np.sort(rng.choice(len(voices), min(N_EPOCH, len(voices)), replace=False))
stage1_faces = np.array([face_for(k, rng) for k in stage1_voices])
stage1_row = {int(k): i for i, k in enumerate(stage1_voices)}
face_frozen = embed_all(faces["path"].to_numpy()[stage1_faces].tolist(), "face")
voice_frozen = embed_all(voices["path"].to_numpy()[stage1_voices].tolist(), "voice")
print(f"vectơ ImageBind gốc: {tuple(face_frozen.shape)} {tuple(voice_frozen.shape)} trong {time.time() - t0:.0f} s", flush=True)

head_parameters = list(face_head.parameters()) + list(voice_head.parameters())
optimizer = torch.optim.AdamW(head_parameters, lr=STAGE1_LR)
steps1 = len(epoch_batches(STAGE1_BATCH, np.random.default_rng(0), stage1_voices))
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STAGE1_EPOCHS * steps1)
for epoch in range(STAGE1_EPOCHS):
    for batch in epoch_batches(STAGE1_BATCH, rng, stage1_voices):
        rows = [stage1_row[int(k)] for k in batch]
        loss = contrastive_loss_hard_negative(face_head(face_frozen[rows].to(GPU_VISION)),
                                              voice_head(voice_frozen[rows].to(GPU_VISION)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    print(f"giai đoạn 1 epoch {epoch + 1}/{STAGE1_EPOCHS}  loss {loss.item():.3f}", flush=True)
del face_frozen, voice_frozen

for p in lora_parameters:
    p.requires_grad_(True)
optimizer = torch.optim.AdamW(lora_parameters + head_parameters, lr=STAGE2_LR)
steps2 = len(epoch_batches(STAGE2_BATCH, np.random.default_rng(0)))
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STAGE2_EPOCHS * steps2)
scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())
t2, epochs_done, stopped = time.time(), 0, False
print(f"giai đoạn 2: {STAGE2_EPOCHS} epoch × {steps2} bước, lô {STAGE2_BATCH} cặp", flush=True)
for epoch in range(STAGE2_EPOCHS):
    for step, batch in enumerate(epoch_batches(STAGE2_BATCH, rng)):
        if SMOKE and step == 3:
            break
        face_batch = torch.stack(list(POOL.map(face_tensor, [faces.at[face_for(k, rng), "path"] for k in batch])))
        voice_batch = torch.stack(list(POOL.map(voice_tensor, [voices.at[k, "path"] for k in batch])))
        f = face_head(imagebind_embed(ModalityType.VISION, face_batch).to(GPU_VISION))
        v = voice_head(imagebind_embed(ModalityType.AUDIO, voice_batch).to(GPU_VISION))
        loss = contrastive_loss_hard_negative(f, v)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if step % 200 == 0:
            print(f"giai đoạn 2 epoch {epoch + 1} bước {step}/{steps2}  loss {loss.item():.3f}  ({(time.time() - t2) / 3600:.2f} h)", flush=True)
        if (time.time() - t2) / 3600 > STAGE2_BUDGET_HOURS:
            stopped = True
            break
    epochs_done = epoch + (0 if stopped else 1)
    print(f"giai đoạn 2 xong epoch {epoch + 1}/{STAGE2_EPOCHS}, loss {loss.item():.3f}", flush=True)
    if stopped:
        print(f"HẾT GIỜ sau {epochs_done} epoch trọn vẹn", flush=True)
        break

# %% [markdown]
# ## Cell 6. Chấm dev và bảng EER
#
# Điểm của một cặp là cosine giữa hai vectơ sau lớp chiếu. Bảng EER gồm bốn cột như điểm của Ban tổ chức (Urdu thay Bangla) và VAL4, kèm khoảng tin cậy bootstrap theo người mặt. Trọng số LoRA và lớp chiếu được lưu để có thể chấm lại.

# %%
print("[cell] 6. chấm dev, bảng EER, lưu kết quả", flush=True)


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    false_accept, true_accept, _ = roc_curve(labels, scores)
    false_reject = 1 - true_accept
    i = np.argmin(np.abs(false_reject - false_accept))
    return 100 * (false_accept[i] + false_reject[i]) / 2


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
    rng_b = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    samples = pd.DataFrame([eer_table(pd.concat([by_person[p] for p in rng_b.choice(people, len(people))]), score_column)
                            for _ in range(n)])
    return {c: (float(samples[c].quantile(0.025)), float(samples[c].quantile(0.975))) for c in samples.columns}


face_files, voice_files = sorted(set(trials["face_path"])), sorted(set(trials["voice_path"]))
with torch.no_grad():
    zf = F.normalize(face_head(embed_all(face_files, "face").to(GPU_VISION)), dim=1).cpu().numpy()
    zv = F.normalize(voice_head(embed_all(voice_files, "voice").to(GPU_VISION)), dim=1).cpu().numpy()
fi = {p: i for i, p in enumerate(face_files)}
vi = {p: i for i, p in enumerate(voice_files)}
scores = trials[["key", "cell", "protocol", "label", "face_person"]].copy()
scores["score"] = (zf[trials["face_path"].map(fi).to_numpy()] * zv[trials["voice_path"].map(vi).to_numpy()]).sum(axis=1)

table = pd.DataFrame({f"seed {SEED}": eer_table(scores, "score")}).T
ci = bootstrap_ci(scores, "score", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4: {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")
scores.to_csv(OUT / f"scores_{ROW}.csv", index=False)
json.dump({"row": ROW, "seed": SEED, "stage2_epochs_done": epochs_done, "budget_stop": stopped,
           "table": table.round(4).to_dict(orient="index"), "ci95": ci},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
torch.save({"face_head": face_head.state_dict(), "voice_head": voice_head.state_dict(),
            "lora": [p.detach().cpu() for p in lora_parameters]}, OUT / f"{ROW}.pt")
weights_path.unlink(missing_ok=True)           # không giữ trọng số ImageBind 4.5 GB trong output
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
