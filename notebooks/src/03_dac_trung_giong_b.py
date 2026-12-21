# %% [markdown]
# # 03. Đặc trưng giọng, nhóm B (WeSpeaker)
#
# Notebook này chạy sáu encoder nhận dạng người nói của bộ công cụ WeSpeaker, đều đông cứng. Hai bản SimAM-ResNet100 học trên VoxBlink2 (`sam100p` là bản học sẵn, `sam100f` là bản tinh chỉnh tiếp trên VoxCeleb2) vào đầu ISPA và đầu T3. Bản SimAM-ResNet100 tinh chỉnh tải từ Hugging Face (`sam`, chỉ nhìn 60 giây đầu), ResNet221 và ResNet293 bản large-margin, và ECAPA-TDNN 1024 kênh vào khối giọng của bộ chiếu cặp LPCA.
#
# Cửa sổ âm thanh giống notebook 02: file MAV-Celeb của train lấy 12 giây giữa, file VoxCeleb2 và VoxBlink là đoạn 3 giây sẵn có, file bản 4 và file dev dùng nguyên.
#
# Cần gắn bộ dữ liệu r01 (README mục 3) và bật Internet. Cả sáu encoder mất khoảng 10 giờ trên máy hai GPU T4 cho 165 nghìn file, sát giới hạn 12 giờ của một phiên Kaggle, nên chia thành vài lượt; biến môi trường `ENCODERS` cho phép mỗi encoder chạy trong một notebook riêng, còn `SHARD` và `NSHARD` chia danh sách file thành nhiều phần (notebook 20–22 tự ghép, nhưng notebook 04 cần `sam100p` và `sam100f` nguyên một file). Mỗi encoder ghi vào thư mục `voice_<tên>/`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Gói `wespeaker` được cài ở một commit cố định và không kéo phụ thuộc. Một vài module của nó (frontend SSL, phân đoạn người nói) cần thư viện ta không dùng, nên ô này thay chúng bằng module rỗng trước khi import. Mọi encoder đều là một thư mục chứa `avg_model.pt` và `config.yaml`, nạp bằng `wespeaker.load_model`. Bốn mô hình lấy từ file zip chính thức trên ModelScope (đúng nguồn mà hub của WeSpeaker dùng), hai mô hình lấy từ Hugging Face.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, danh sách file giọng", flush=True)
print("[boot] 03: đặc trưng giọng nhóm B (WeSpeaker)", flush=True)

import os, glob, json, math, subprocess, sys, types, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# ---------------- Cấu hình ----------------
ENCODERS = os.environ.get("ENCODERS", "sam,sam100p,sam100f,r221,rn293,ecapa1024").split(",")
DIMS = {"sam": 256, "sam100p": 256, "sam100f": 256, "r221": 256, "rn293": 256, "ecapa1024": 192}
MAX_SEC = {"sam": 60}            # `sam` chỉ nhìn 60 giây đầu (như hệ đã nộp); các encoder khác nhìn cả cửa sổ
USE_FP16 = os.environ.get("FP16", "1") == "1"   # autocast fp16 trên GPU, tính lại fp32 khi vector ra không hữu hạn
MAV_TRAIN_WINDOW_SEC = 12
NUM_WORKERS = 4
SHARD = int(os.environ.get("SHARD", "0"))       # chia danh sách file thành NSHARD phần, lượt này chạy phần SHARD
NSHARD = int(os.environ.get("NSHARD", "1"))
SMOKE = os.environ.get("SMOKE", "0") == "1"
OUT = Path("/kaggle/working") if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else Path("out_03")
CACHE = Path("/tmp/r01_cache") if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else OUT / "cache"   # trọng số tải về nằm ngoài output
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAV_SOURCES = ("mavceleb_v1", "mavceleb_v2")

# nguồn trọng số: (zip trên ModelScope, số byte) hoặc (url file .pt, url file .yaml) trên Hugging Face
MODELSCOPE_TREE = "https://modelscope.cn/api/v1/datasets/wenet/wespeaker_pretrained_models/oss/tree"
MODELSCOPE_FILE = "https://modelscope.cn/api/v1/datasets/wenet/wespeaker_pretrained_models/repo?Revision=master&FilePath="
CHECKPOINTS = {
    "sam100p": ("modelscope", "voxblink2_samresnet100.zip", 186890339),
    "sam100f": ("modelscope", "voxblink2_samresnet100_ft.zip", 186890839),
    "rn293": ("modelscope", "voxceleb_resnet293_LM.zip", 124116126),
    "ecapa1024": ("modelscope", "voxceleb_ECAPA1024_LM.zip", 67665905),
    "sam": ("huggingface", "https://huggingface.co/MCplayer/voxblink2_samresnet100_ft/resolve/main/models/voxblink2_samresnet100_ft/avg_model.pt",
            "https://huggingface.co/MCplayer/voxblink2_samresnet100_ft/resolve/main/models/voxblink2_samresnet100_ft/config.yaml"),
    "r221": ("huggingface", "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet221-LM/resolve/main/voxceleb_resnet221_LM.pt",
             "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet221-LM/resolve/main/voxceleb_resnet221_LM.yaml"),
}

for package in ("kaldiio", "silero-vad"):
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", package], check=True)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps",
                "git+https://github.com/wenet-e2e/wespeaker.git@9fecd6cb4f47475d01761d87c826298dff4ef18c"], check=True)
for module, attr in (("wespeaker.frontend.s3prl", "S3prlFrontend"), ("wespeaker.frontend.whisper_encoder", "whisper_encoder"),
                     ("wespeaker.frontend.w2vbert", "W2VBertFrontend"), ("wespeaker.diar.umap_clusterer", "cluster"),
                     ("wespeaker.diar.extract_emb", "subsegment")):
    stub = types.ModuleType(module)
    setattr(stub, attr, None)
    sys.modules.setdefault(module, stub)
import wespeaker


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]


def find_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn bộ dữ liệu r01 hoặc đặt DATA_ROOT")


def find_file(name):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(name)


TRAIN_BASE, DEV_BASE = find_base("train"), find_base("dev")


BASES = {"train": TRAIN_BASE, "dev": DEV_BASE}


def media_path(relpath):
    top = relpath.split("/", 1)[0]
    if top not in BASES:                 # thư mục khác train/ và dev/, ví dụ hindi/
        BASES[top] = find_base(top)
    return str(BASES[top] / relpath)


manifest = pd.read_csv(find_file(os.environ.get("MANIFEST_NAME", "MANIFEST.csv")))   # MANIFEST_hi.csv: chỉ giọng Hindi
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
if SMOKE:
    voices = voices.groupby(["split", "source"]).head(20).reset_index(drop=True)
if NSHARD > 1:
    voices = voices.iloc[SHARD::NSHARD].reset_index(drop=True)
print("thiết bị:", DEVICE, "| wespeaker:", wespeaker.__file__)
print("file giọng:", len(voices), voices.groupby(["split", "source"]).size().to_dict())

# %% [markdown]
# ## Cell 2. Tải mô hình
#
# `model_folder` đưa mỗi encoder về một thư mục `avg_model.pt` + `config.yaml`. Với ModelScope, ta đọc danh sách file của kho để lấy link tải, kiểm số byte rồi giải nén, bỏ các mục `__MACOSX`. Bản ResNet293 đặt tên cặp file theo tên mô hình, nên hàm đổi tên về dạng chuẩn.

# %%
print("[cell] 2. tải mô hình WeSpeaker", flush=True)
import requests


def download(url, dest, size=None):
    dest = Path(dest)
    if not (dest.exists() and (size is None or dest.stat().st_size == size)):
        torch.hub.download_url_to_file(url, str(dest) + ".part", progress=False)
        os.replace(str(dest) + ".part", dest)
    assert size is None or dest.stat().st_size == size, f"{dest.name}: {dest.stat().st_size} byte, cần {size}"
    return dest


def model_folder(name):
    folder = CACHE / "wespeaker" / name
    if (folder / "avg_model.pt").exists() and (folder / "config.yaml").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    kind, a, b = CHECKPOINTS[name]
    if kind == "huggingface":
        download(a, folder / "avg_model.pt")
        download(b, folder / "config.yaml")
        return folder
    tree = requests.get(MODELSCOPE_TREE, timeout=120).json()["Data"]
    urls = [item["Url"] for item in tree if item.get("Key") == a]
    # API tree của ModelScope có lúc trả danh sách rỗng: khi đó tải thẳng theo tên file, số byte vẫn được kiểm ở download
    url = urls[0] if urls else MODELSCOPE_FILE + a
    archive = download(url, folder / a, b)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if not member.startswith("__MACOSX") and not member.endswith("/"):
                (folder / Path(member).name).write_bytes(z.read(member))
    weights, configs = sorted(folder.glob("*.pt")), sorted(folder.glob("*.yaml"))
    if not (folder / "avg_model.pt").exists() and len(weights) == 1:
        weights[0].rename(folder / "avg_model.pt")
    if not (folder / "config.yaml").exists() and len(configs) == 1:
        configs[0].rename(folder / "config.yaml")
    assert (folder / "avg_model.pt").exists() and (folder / "config.yaml").exists(), f"{a}: nội dung lạ"
    return folder


for name in ENCODERS:
    print(" ", name, "->", model_folder(name), flush=True)

# %% [markdown]
# ## Cell 3. Đọc âm thanh
#
# Giống notebook 02: sóng mono 16 kHz, áp cửa sổ theo nguồn, file hỏng hoặc im lặng thành `None`. Đầu vào của mạng là phổ fbank 80 dải tính trên sóng đã nhân 32 768 (thang int16), khung 25 ms, bước 10 ms, cửa sổ Hamming, rồi trừ trung bình theo thời gian của chính đoạn đó. Hàm `fbank` dưới đây chép đúng các bước của `compute_features` trong WeSpeaker và chạy ngay trong các tiến trình đọc file của DataLoader, nên GPU không phải chờ CPU tính phổ. Với encoder chỉ nhìn một đoạn đầu (`sam`, 60 giây), phổ của đoạn cắt được tính thêm khi file dài hơn.

# %%
print("[cell] 3. đọc âm thanh", flush=True)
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
    if split in ("train", "hindi") and source in MAV_SOURCES:     # giọng Hindi cắt như giọng MAV train
        keep = MAV_TRAIN_WINDOW_SEC * 16000
        if len(wave) > keep:
            start = (len(wave) - keep) // 2
            wave = wave[start:start + keep]
    if len(wave) < 16000:
        wave = np.tile(wave, math.ceil(16000 / len(wave)))[:16000]
    return np.ascontiguousarray(wave, dtype=np.float32)


def fbank(wave):
    feat = kaldi.fbank(torch.from_numpy(wave * 32768.0)[None], num_mel_bins=80, frame_length=25, frame_shift=10,
                       sample_frequency=16000, window_type="hamming")
    return (feat - feat.mean(0))[None]               # [1, khung, 80]


CUT_LIMITS = sorted({MAX_SEC[name] for name in ENCODERS if name in MAX_SEC})


class VoiceFiles(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows.to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        wave = load_wave(r["relpath"], r["split"], r["source"])
        if wave is None:
            return None
        feats = {None: fbank(wave)}
        for limit in CUT_LIMITS:
            if len(wave) > limit * 16000:
                feats[limit] = fbank(wave[:limit * 16000])
        return feats


def keep_as_is(sample):
    return sample


loader = torch.utils.data.DataLoader(VoiceFiles(voices), batch_size=None, num_workers=NUM_WORKERS,
                                     shuffle=False, collate_fn=keep_as_is, pin_memory=DEVICE.type == "cuda")

# %% [markdown]
# ## Cell 4. Trích đặc trưng
#
# Mọi encoder được nạp cùng lúc, nên mỗi file chỉ phải đọc một lần. Máy Kaggle có hai GPU T4; encoder thứ *k* nằm trên GPU *k* mod 2, và mỗi file được đưa vào mọi encoder trước khi chờ kết quả, nên hai GPU tính song song. Mạng chạy ở fp16 (autocast) cho nhanh; nếu vector ra có giá trị không hữu hạn (tràn số ở lớp gộp thống kê), file đó được tính lại ở fp32. Số file phải tính lại được in ở cuối. Mỗi file đến từ DataLoader kèm phổ fbank của cửa sổ đầy đủ và, nếu file dài hơn 60 giây, phổ của bản cắt cho `sam`. Mọi encoder phải dùng frontend fbank, vì phổ được tính chung một lần. Encoder trả về một tuple khi có hai lớp embedding; ta lấy phần tử cuối, như WeSpeaker làm khi suy luận.

# %%
print("[cell] 4. trích đặc trưng", flush=True)
import time
GPUS = [f"cuda:{k}" for k in range(torch.cuda.device_count())] or ["cpu"]
HALF = USE_FP16 and DEVICE.type == "cuda"
models = {}
for k, name in enumerate(ENCODERS):
    speaker = wespeaker.load_model(str(model_folder(name)))
    speaker.set_device(GPUS[k % len(GPUS)])
    speaker.model.eval()
    assert speaker.model.frontend_type == "fbank", f"{name}: frontend không phải fbank"
    models[name] = speaker
    print(f"  {name}: {sum(p.numel() for p in speaker.model.parameters()) / 1e6:.1f} M tham số, {speaker.device}, fp16 {HALF}", flush=True)

matrices = {name: np.full((len(voices), DIMS[name]), np.nan, np.float32) for name in ENCODERS}

fp32_reruns = {name: 0 for name in ENCODERS}


def embed(speaker, x, half):
    with torch.autocast("cuda", dtype=torch.float16, enabled=half):
        out = speaker.model(x)
    out = out[-1] if isinstance(out, tuple) else out
    return out[0].reshape(-1).float()


start = time.time()
with torch.inference_mode():
    for i, feats in enumerate(loader):
        if feats is not None:
            pending = {}
            for name, speaker in models.items():        # phát lệnh cho mọi GPU trước, rồi mới chờ kết quả
                limit = MAX_SEC.get(name)
                x = feats[limit] if limit in feats else feats[None]
                x = x.to(speaker.device, non_blocking=True)
                pending[name] = (x, embed(speaker, x, HALF))
            for name, (x, vec) in pending.items():
                if HALF and not bool(torch.isfinite(vec).all()):
                    vec = embed(models[name], x, False)
                    fp32_reruns[name] += 1
                matrices[name][i] = vec.cpu().numpy()
        if i % 5000 == 0:
            print(f"  {i}/{len(voices)}  ({(time.time() - start) / 60:.0f} phút)", flush=True)

for name, matrix in matrices.items():
    folder = OUT / f"voice_{name}"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"voice_{name}.npy", matrix)
    voices[["relpath", "split", "source", "person"]].to_csv(folder / "voices_index.csv", index=False)
    print(f"  {name}: {matrix.shape}, {int((~np.isfinite(matrix).all(1)).sum())} file hỏng, "
          f"{fp32_reruns[name]} file tính lại fp32 -> {folder}", flush=True)

json.dump({"encoders": ENCODERS, "n_voices": int(len(voices)), "smoke": SMOKE, "fp16": HALF, "fp32_reruns": fp32_reruns},
          open(OUT / "manifest_03.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("xong:", sorted(p.name for p in OUT.iterdir()))
