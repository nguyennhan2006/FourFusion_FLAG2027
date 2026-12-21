# %% [markdown]
# # 05. LoRA giọng C1 (bản đã sửa lỗi chỉ mục)
#
# ImageBind đã đặt ảnh và âm thanh vào cùng một không gian, nhưng âm thanh ở đây là âm thanh nói chung chứ không riêng giọng người. Notebook này gắn LoRA hạng 8 vào mọi lớp chú ý của nhánh âm thanh ImageBind và học sao cho vector giọng của một người gần vector mặt ImageBind trung bình của chính người đó. Nhánh ảnh giữ đông cứng. Sau khi học, notebook trích đặc trưng `imagebind_c1` cho các file giọng có nhãn; luồng `ib` của bộ chiếu cặp RFX so đặc trưng này với vector mặt ImageBind.
#
# Hệ gốc 16.99 dùng một bản LoRA bị lỗi chỉ mục: khoá video của VoxCeleb2 không khớp với bộ đệm âm thanh, nên LoRA chỉ thấy 210 đoạn của 70 người MAV-Celeb. Notebook này là bản đã sửa, học trên cả VoxCeleb2 và MAV-Celeb như thiết kế, và là bản mà dòng "IC-Fusion (Full, đã sửa lỗi indexing)" dùng.
#
# Cần gắn dataset `<owner>/flag2027-1354-traindev-p` và output của notebook 01 (`face_imagebind`). Bật Internet. Học 1 200 bước mất khoảng 1 giờ trên T4, trích đặc trưng khoảng 30 phút.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Dữ liệu học là người VoxCeleb2 và MAV-Celeb của tập train; VoxBlink không dùng ở bước này, như hệ gốc. Mỗi người lấy tối đa 3 video, mỗi video một đoạn 3 giây (file VoxCeleb2 vốn đã là đoạn 3 giây; file MAV-Celeb lấy 3 giây ở giữa). Người có giọng bị loại theo luật lọc tiếng Bengali đã vắng mặt sẵn trong dataset.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, dữ liệu", flush=True)
print("[boot] 05: LoRA giọng C1", flush=True)

import os, glob, json, math, subprocess, sys, time, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- Cấu hình ----------------
RANK, ALPHA = 8, 16
STEPS = 1200
BATCH_PERSONS = 64            # mỗi bước 64 người khác nhau, mỗi người một đoạn
LEARNING_RATE = 1e-4
WARMUP = 60
TAU = 0.05
LOSS_SCALE = 256.0            # mô hình chạy fp16: nhân loss để gradient không tràn về 0
VIDEOS_PER_PERSON = 3
CLIP_SAMPLES = 48000          # 3 giây ở 16 kHz
SEED = 1
LORA_SOURCES = ("voxceleb2", "mavceleb_v1", "mavceleb_v2")
EXTRACT_SOURCES = ("btc_v4", "mavceleb_v1", "mavceleb_v2")
EXTRACT_SOURCES += ("speakingfaces", "mavceleb_v3")   # nguồn chỉ có trong manifest phụ để chấm (EXTSF-01, EXTV3-01); manifest chính không có, lượt chính không đổi
MAV_TRAIN_WINDOW_SEC = 12
SMOKE = os.environ.get("SMOKE", "0") == "1"
LORA_FROM = os.environ.get("LORA_FROM", "0") == "1"    # 1: không học, nạp lora_c1.pt của lượt 05 chính rồi chỉ trích (ABL-01 mức D)
if SMOKE:
    STEPS, BATCH_PERSONS = 3, 4
if LORA_FROM:
    STEPS, LORA_SOURCES = 0, ()

IMAGEBIND_URL = ("https://huggingface.co/PKU-Alignment/AnyRewardModel/resolve/"
                 "40c7e2ade237848a194b2b77517da024c4ec8532/imagebind/imagebind_huge.pth")
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_05")
CACHE = Path("/tmp/r01_cache") if Path("/kaggle/working").exists() else OUT / "cache"   # trọng số tải về nằm ngoài output
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAV_SOURCES = ("mavceleb_v1", "mavceleb_v2")
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]


def find_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


def find_file(name):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"không thấy {name}: hãy gắn output của notebook trước")


TRAIN_BASE, DEV_BASE = find_base("train"), find_base("dev")


BASES = {"train": TRAIN_BASE, "dev": DEV_BASE}


def media_path(relpath):
    top = relpath.split("/", 1)[0]
    if top not in BASES:                 # thư mục khác train/ và dev/, ví dụ hindi/ của dataset flag2027-r01-hindi-p (ABL-01 mức D)
        BASES[top] = find_base(top)
    return str(BASES[top] / relpath)


def video_of(relpath, source):
    parts = relpath.split("/")
    if source in MAV_SOURCES:
        return parts[5]               # <split>/<nguồn>/voices/<người>/<ngôn ngữ>/<video>/<file>
    if source in ("voxceleb2", "voxblink"):
        return parts[4]               # <split>/<nguồn>/voices/<người>/<video>/<file>
    return parts[-1]                  # bản 4: mỗi file là một đoạn riêng


manifest = pd.read_csv(find_file(os.environ.get("MANIFEST_NAME", "MANIFEST.csv")))   # MANIFEST_hi.csv: chỉ giọng Hindi (ABL-01 mức D)
print("thiết bị:", DEVICE)

# %% [markdown]
# ## Cell 2. Đọc âm thanh và nạp ImageBind
#
# `load_wave` và `imagebind_clips` giống notebook 02. Với một đoạn 3 giây, `imagebind_clips` cho đúng 3 đoạn con 2 giây bắt đầu ở 0; 0,5 và 1 giây. ImageBind nạp ở fp16, chỉ giữ hai nhánh ảnh và âm thanh.

# %%
print("[cell] 2. đọc âm thanh, nạp ImageBind", flush=True)
import soundfile as sf
import torchaudio.functional as AF
import torchaudio.compliance.kaldi as kaldi


def load_wave(relpath, split, source):
    try:
        wave, rate = sf.read(media_path(relpath), dtype="float32", always_2d=True)
    except Exception:
        return None
    wave = wave.mean(1)
    if rate != 16000:
        wave = AF.resample(torch.from_numpy(wave), rate, 16000).numpy()
    if len(wave) == 0 or not np.isfinite(wave).all() or np.abs(wave).max() == 0:
        return None
    if split in ("train", "hindi", "urdu") and source in MAV_SOURCES:     # giọng Hindi (ABL-01) / Urdu (ISPA-FACTOR-01) cắt như giọng MAV train
        keep = MAV_TRAIN_WINDOW_SEC * 16000
        if len(wave) > keep:
            start = (len(wave) - keep) // 2
            wave = wave[start:start + keep]
    if len(wave) < 16000:
        wave = np.tile(wave, math.ceil(16000 / len(wave)))[:16000]
    return np.ascontiguousarray(wave, dtype=np.float32)


def imagebind_clips(wave):
    w = torch.from_numpy(wave)
    duration = len(w) / 16000
    clips = []
    for start in np.linspace(0, max(duration - 2, 0), max(3, math.ceil(duration / 2))):
        c = w[int(start * 16000):int((start + 2) * 16000)]
        c = c - c.mean()
        fbank = kaldi.fbank(c[None], htk_compat=True, sample_frequency=16000, use_energy=False, window_type="hanning",
                            num_mel_bins=128, dither=0.0, frame_length=25, frame_shift=10).T
        fbank = F.pad(fbank, (0, max(0, 204 - fbank.shape[1])))[:, :204]
        clips.append(((fbank + 4.268) / 9.138)[None])
    return torch.stack(clips)


def load_imagebind():
    import importlib.util
    if importlib.util.find_spec("imagebind") is None:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps",
                        "git+https://github.com/facebookresearch/ImageBind.git"], check=True)
    for package in ("ftfy", "regex", "iopath"):          # module tiền xử lý của ImageBind import ba gói này
        if importlib.util.find_spec(package) is None:
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", package], check=True)
    if "imagebind" not in sys.modules:
        spec = importlib.util.find_spec("imagebind")
        package = types.ModuleType("imagebind")
        package.__path__ = list(spec.submodule_search_locations)
        sys.modules["imagebind"] = package
    from imagebind.models import imagebind_model
    from imagebind.models.imagebind_model import ModalityType
    torch.set_default_dtype(torch.float16)
    try:
        model = imagebind_model.imagebind_huge(pretrained=False)
    finally:
        torch.set_default_dtype(torch.float32)
    keep = (ModalityType.VISION, ModalityType.AUDIO)
    for part in ("modality_preprocessors", "modality_trunks", "modality_heads", "modality_postprocessors"):
        for key in [k for k in getattr(model, part) if k not in keep]:
            del getattr(model, part)[key]
    dest = CACHE / "imagebind_huge.pth"
    if not dest.exists():
        torch.hub.download_url_to_file(IMAGEBIND_URL, str(dest) + ".part", progress=False)
        os.replace(str(dest) + ".part", dest)
    state = torch.load(dest, map_location="cpu", mmap=True)
    state = {k: v.half() for k, v in state.items() if ".vision" in k or ".audio" in k}
    result = model.load_state_dict(state, strict=False)
    assert not result.missing_keys, result.missing_keys[:5]
    return model.eval().to(DEVICE), ModalityType


imagebind, MODALITY = load_imagebind()

# %% [markdown]
# ## Cell 3. Đoạn học và đích mặt
#
# Đích của mỗi người là trung bình các vector mặt ImageBind (đã chuẩn hoá độ dài) của người đó, tính từ đặc trưng của notebook 01. Người không có ảnh mặt nào bị bỏ. Đây là chỗ hệ gốc bị lỗi: nó tìm đoạn VoxCeleb2 trong bộ đệm bằng khoá `người/video` trong khi bộ đệm chỉ lưu `video`. Ở đây ta đọc thẳng file theo đường dẫn nên không có bước tra khoá đó.

# %%
print("[cell] 3. đoạn học và đích mặt", flush=True)
voices = manifest[(manifest["kind"] == "voice") & (manifest["split"] == "train") & manifest["source"].isin(LORA_SOURCES)].reset_index(drop=True)
voices["id"] = voices["source"] + "|" + voices["person"].astype(str)
voices["video"] = [video_of(r, s) for r, s in zip(voices["relpath"], voices["source"])]

chosen = []
for person, rows in voices.groupby("id").indices.items():
    rows = list(rows)
    rng.shuffle(rows)
    seen = set()
    for i in rows:
        if voices.at[i, "video"] not in seen and len(seen) < VIDEOS_PER_PERSON:
            seen.add(voices.at[i, "video"])
            chosen.append(i)
if SMOKE:
    chosen = chosen[:40]

ib_face = np.load(find_file("face_imagebind.npy")).astype(np.float32)
ib_face_index = pd.read_csv(find_file("face_imagebind.npy").parent / "faces_index.csv")
ib_face_index["id"] = ib_face_index["source"] + "|" + ib_face_index["person"].astype(str)
good = np.isfinite(ib_face).all(1)
unit_face = ib_face / (np.linalg.norm(ib_face, axis=1, keepdims=True) + 1e-8)
face_mean = (pd.DataFrame(unit_face[good]).groupby(ib_face_index.loc[good, "id"].to_numpy()).mean())

clips, clip_person = [], []
for i in chosen:
    r = voices.loc[i]
    if r["id"] not in face_mean.index:
        continue
    wave = load_wave(r["relpath"], r["split"], r["source"])
    if wave is None:
        continue
    start = max(0, (len(wave) - CLIP_SAMPLES) // 2)
    clips.append(imagebind_clips(wave[start:start + CLIP_SAMPLES])[:3].half())
    clip_person.append(r["id"])
people = sorted(set(clip_person))
person_index = {p: j for j, p in enumerate(people)}
clip_person = np.array([person_index[p] for p in clip_person])
face_target = torch.tensor(face_mean.loc[people].to_numpy(np.float32)).to(DEVICE)
face_target = F.normalize(face_target, dim=-1)
clips_of = pd.Series(np.arange(len(clip_person))).groupby(clip_person).indices
source_count = pd.Series([p.split("|")[0] for p in people]).value_counts().to_dict()
print(f"đoạn học: {len(clips)} đoạn của {len(people)} người {source_count}")

# %% [markdown]
# ## Cell 4. Gắn LoRA và học
#
# LoRA được gắn bằng `torch.nn.utils.parametrize`: trọng số `in_proj_weight` và `out_proj.weight` của mọi lớp `MultiheadAttention` trong nhánh âm thanh được thay bằng `W + (B A) · α/r`, với A khởi tạo ngẫu nhiên, B bằng 0. Toàn bộ ImageBind còn lại đông cứng.
#
# Mỗi bước chọn 64 người khác nhau, mỗi người một đoạn ngẫu nhiên, rồi tính InfoNCE đối xứng giữa vector mặt đích và vector giọng có LoRA với nhiệt độ 0.05. Tốc độ học tăng tuyến tính trong 60 bước rồi giữ nguyên. Vì mô hình chạy fp16, loss được nhân 256 trước khi lan truyền ngược rồi chia lại; bước nào có gradient vô hạn thì bỏ qua. Mỗi khối của nhánh âm thanh được bọc gradient checkpointing để vừa bộ nhớ.

# %%
print("[cell] 4. gắn LoRA, học", flush=True)
import torch.nn.utils.parametrize as parametrize
from torch.utils.checkpoint import checkpoint


class LoRAWeight(nn.Module):
    def __init__(self, out_features, in_features, rank, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.randn(rank, in_features, dtype=torch.float32) / rank)
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        self.scale = alpha / rank

    def forward(self, W):
        return W + (self.B @ self.A).to(W.dtype) * self.scale


for p in imagebind.parameters():
    p.requires_grad_(False)
lora_params = []
audio_trunk = imagebind.modality_trunks[MODALITY.AUDIO]
for module in audio_trunk.modules():
    if isinstance(module, nn.MultiheadAttention):
        for owner, attr in ((module, "in_proj_weight"), (module.out_proj, "weight")):
            lora = LoRAWeight(*getattr(owner, attr).shape, RANK, ALPHA).to(DEVICE)
            parametrize.register_parametrization(owner, attr, lora)
            lora_params += [lora.A, lora.B]
print(f"LoRA: {len(lora_params) // 2} ma trận, {sum(p.numel() for p in lora_params) / 1e6:.2f} M tham số")

for block in audio_trunk.blocks:
    original = block.forward

    def checkpointed(*args, _forward=original, **kwargs):
        if torch.is_grad_enabled():
            return checkpoint(_forward, *args, use_reentrant=False, **kwargs)
        return _forward(*args, **kwargs)

    block.forward = checkpointed


def symmetric_infonce(face, voice, tau):
    face, voice = F.normalize(face, dim=-1), F.normalize(voice, dim=-1)
    logits = face @ voice.T / tau
    target = torch.arange(len(face), device=face.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


optimizer = torch.optim.AdamW(lora_params, lr=LEARNING_RATE, weight_decay=0.0)
batch = min(BATCH_PERSONS, len(people))
skipped, losses, start_time = 0, [], time.time()
for step in range(STEPS):
    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE * min(1.0, (step + 1) / WARMUP)
    persons = rng.choice(len(people), batch, replace=False)
    picks = [rng.choice(clips_of[p]) for p in persons]
    x = torch.stack([clips[i] for i in picks]).to(DEVICE)
    voice = imagebind({MODALITY.AUDIO: x})[MODALITY.AUDIO].float()
    loss = symmetric_infonce(face_target[torch.tensor(persons, device=DEVICE)], voice, TAU)
    optimizer.zero_grad()
    (loss * LOSS_SCALE).backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in lora_params):
        skipped += 1
        continue
    for p in lora_params:
        p.grad /= LOSS_SCALE
    optimizer.step()
    losses.append(float(loss))
    if step % 100 == 0 or step == STEPS - 1:
        print(f"  bước {step}/{STEPS}: loss {loss.item():.4f}, bỏ {skipped} bước [{time.time() - start_time:.0f} s]", flush=True)

if LORA_FROM:
    saved = torch.load(find_file("lora_c1.pt"), map_location="cpu")
    assert len(saved["params"]) == len(lora_params)
    with torch.no_grad():
        for p, value in zip(lora_params, saved["params"]):
            p.copy_(value.to(DEVICE))
    print("đã nạp LoRA đã học:", saved.get("steps"), "bước,", saved.get("persons"), "người", flush=True)

torch.save({"params": [p.detach().cpu() for p in lora_params], "rank": RANK, "alpha": ALPHA, "steps": STEPS,
            "clips": len(clips), "persons": len(people), "skipped": skipped}, OUT / "lora_c1.pt")

# %% [markdown]
# ## Cell 5. Trích đặc trưng `imagebind_c1`
#
# ImageBind có LoRA được chạy trên mọi file giọng của bản 4 và MAV-Celeb, cả train lẫn dev, với cùng cửa sổ và cùng cách chia đoạn như bản `imagebind_full` của notebook 02. Kết quả ghi vào `voice_imagebind_c1/`.

# %%
print("[cell] 5. trích imagebind_c1", flush=True)
rows = manifest[(manifest["kind"] == "voice") & manifest["source"].isin(EXTRACT_SOURCES)].reset_index(drop=True)
if SMOKE:
    rows = rows.groupby(["split", "source"]).head(10).reset_index(drop=True)
matrix = np.full((len(rows), 1024), np.nan, np.float32)
imagebind.eval()
with torch.inference_mode():
    for i, r in enumerate(rows.itertuples()):
        wave = load_wave(r.relpath, r.split, r.source)
        if wave is not None:
            x = imagebind_clips(wave)[None].half().to(DEVICE)
            matrix[i] = imagebind({MODALITY.AUDIO: x})[MODALITY.AUDIO].float().cpu().numpy()[0]
        if i % 5000 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
folder = OUT / "voice_imagebind_c1"
folder.mkdir(exist_ok=True)
np.save(folder / "voice_imagebind_c1.npy", matrix)
rows[["relpath", "split", "source", "person"]].to_csv(folder / "voices_index.csv", index=False)
json.dump({"clips": len(clips), "persons": len(people), "by_source": source_count, "skipped_steps": skipped,
           "loss_every_100": losses[::100]}, open(OUT / "lora_c1_log.json", "w", encoding="utf-8"), indent=1)
print("xong:", matrix.shape, "->", folder)
