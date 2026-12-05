# %% [markdown]
# # Dòng 4. SOTA 1: XM-ALIGN (Fang và cộng sự, 2025)
#
# Bài XM-ALIGN (arXiv 2512.06757, FAME 2026) học hai encoder từ đầu: IResNet-18 cho ảnh mặt và ECAPA-TDNN 1 024 kênh cho giọng, cả hai ra vectơ 512 chiều. Hai mất mát cùng lúc: một bộ phân loại danh tính **dùng chung** cho cả hai phía (cùng một ma trận trọng số, mất mát cross-entropy cho vectơ mặt và cho vectơ giọng), và mất mát bình phương sai số giữa vectơ mặt và vectơ giọng của cùng mẫu, nhân hệ số λ. Khi chấm, điểm của một cặp là cosine giữa hai vectơ. Dòng này thay cho phương pháp của Chen và cộng sự 2024, bị bỏ ngày 27/11 vì không tải được checkpoint CAV-MAE.
#
# Notebook chép đúng code công khai của tác giả (github.com/PunkMale/XM-ALIGN, giấy phép MIT, commit ghi trong `Experiment/REPRO-01/ref_xmalign/COMMIT.txt`): kiến trúc hai encoder, bộ nạp dữ liệu, tăng cường, Adam lr 0.001, weight decay 2e-5, lr nhân 0.97 sau mỗi 5 epoch, lô 128, đoạn giọng 2 giây, ảnh 112 × 112, lấy trung bình trọng số của 5 epoch cuối. Cấu hình theo file `conf/#8` của tác giả, cấu hình tốt nhất trong bài (bộ phân loại chung, mất mát bình phương sai số, λ = 1.0), 500 epoch như bài báo.
#
# Những chỗ khác bài, ghi trước trong `Experiment/REPRO-01/README.md` §10: học trên cùng tập train như mọi dòng (người có nhãn cộng người phụ VoxCeleb2 và VoxBlink); một epoch có `N_EPOCH` = 23 643 file giọng rút không lặp từ toàn bộ train, như dòng 5; có trần thời gian 9.5 giờ (hết giờ thì lấy trung bình 5 epoch cuối đã học và ghi số epoch thật); giọng MUSAN bị lọc bỏ mọi file được ghi là tiếng Bengali hoặc Assam.
#
# Cần gắn ba dataset: `ngnnguynchn/flag2027-1354-traindev-p`, `nhattruongdev/musan-noise` (MUSAN) và `bnarayanareddy/rir-noises-dataset` (RIRS_NOISES, đáp ứng xung phòng mô phỏng). Không cần Internet vì không tải trọng số học trước. GPU T4 × 2: giọng trên GPU 0, mặt trên GPU 1. Mỗi lượt chạy một seed (biến môi trường `SEED`). Kết quả là `scores_row4_s<seed>.csv`, `results_row4_s<seed>.json` và trọng số `row4_s<seed>.pt`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Cell đọc cấu hình, đặt seed và tìm ba dataset. Hàm `find_dir` dò tới độ sâu 6 dưới `/kaggle/input`, vì Kaggle có thể gắn dataset ở `/kaggle/input/<tên>/` hoặc `/kaggle/input/datasets/<chủ>/<tên>/`.

# %%
print("[cell] 1. chuẩn bị: cấu hình, seed, tìm dữ liệu", flush=True)
print("[boot] dòng 4: XM-ALIGN", flush=True)
import os, glob, json, math, random, time, copy
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from scipy import signal
from torchvision import transforms
from sklearn.metrics import roc_curve

# ---------------- Cấu hình (conf/#8 của tác giả) ----------------
SEED = int(os.environ.get("SEED", "1"))
ROW = f"row4_s{SEED}"
MAX_EPOCH = int(os.environ.get("MAX_EPOCH", "500"))
LR, LR_DECAY, LR_STEP, WEIGHT_DECAY = 0.001, 0.97, 5, 2e-5
BATCH_SIZE = 128
FRAME_LEN = 200                          # 200 khung 10 ms: 200 × 160 + 240 mẫu = 2.015 giây
EMBEDDING_DIM = 512
ALIGNMENT_WEIGHT = 1.0                   # λ của mất mát bình phương sai số
N_AVERAGE = 5                            # trung bình trọng số của 5 epoch cuối
BUDGET_HOURS = float(os.environ.get("BUDGET_H", "9.5"))
NUM_WORKERS = 4
N_BOOTSTRAP = 1000
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử nhanh để kiểm code
if SMOKE:
    MAX_EPOCH, BATCH_SIZE, N_BOOTSTRAP, NUM_WORKERS = 6, 8, 20, 2

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_row4")
OUT.mkdir(parents=True, exist_ok=True)
SOURCE_NAME = {"v4": "btc_v4", "mav_v1": "mavceleb_v1", "mav_v2": "mavceleb_v2"}
AUX_SOURCES = ["voxceleb2", "voxblink"]
GPU_AUDIO = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
GPU_FACE = torch.device("cuda:1") if torch.cuda.device_count() > 1 else GPU_AUDIO
SEARCH_ROOTS = [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_dir(*names):
    # Thư mục đầu tiên có đường dẫn kết thúc bằng names (vd. "train", "split_tables").
    for root in SEARCH_ROOTS:
        for depth in range(7):
            hits = sorted(glob.glob(os.path.join(root, *["*"] * depth, *names)))
            hits = [h for h in hits if os.path.isdir(h)]
            if hits:
                return Path(hits[0])
    raise FileNotFoundError("/".join(names))


set_seed(SEED)
TRAIN_BASE = find_dir("train", "split_tables").parent.parent
DEV_BASE = find_dir("dev", "split_tables").parent.parent
MUSAN_ROOT = find_dir("musan", "noise").parent
RIR_ROOT = find_dir("simulated_rirs")
print("seed", SEED, "| GPU giọng", GPU_AUDIO, "| GPU mặt", GPU_FACE)
print("MUSAN:", MUSAN_ROOT, "| RIR:", RIR_ROOT)

# %% [markdown]
# ## Cell 2. Bảng media và tập người học
#
# Mọi dòng của bảng học trên cùng một tập train: người có nhãn (bản 4, MAV-Celeb bản 1 và 2) cộng người phụ VoxCeleb2 và VoxBlink, khoá người phụ là `nguồn|người` như notebook 09. Mỗi người là một lớp của bộ phân loại chung. Mỗi epoch rút `N_EPOCH` file giọng không lặp từ toàn bộ train (bằng số file giọng của người có nhãn, như dòng 5), mỗi file ghép với một ảnh mặt của cùng người, ở video khác khi có (`face_for`). Lô được chia ngẫu nhiên như `DataLoader(shuffle=True)` của tác giả, bỏ lô lẻ cuối.

# %%
print("[cell] 2. bảng media, tập người học", flush=True)


def dataset_path(split_relpath, split):
    source, rest = split_relpath.split("/", 1)
    base = TRAIN_BASE if split == "train" else DEV_BASE
    return str(base / split / SOURCE_NAME[source] / rest)


manifest = pd.read_csv(TRAIN_BASE / "train/split_tables/manifest.csv")
manifest["path"] = [dataset_path(p, "train") for p in manifest["relpath"]]
faces = manifest[manifest["kind"] == "face"].reset_index(drop=True)
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
if SMOKE:
    keep = manifest.groupby("src")["person"].apply(lambda s: sorted(set(s))[:6]).explode()
    faces = faces[faces["person"].isin(keep)].groupby("person").head(4).reset_index(drop=True)
    voices = voices[voices["person"].isin(keep)].groupby("person").head(3).reset_index(drop=True)
N_EPOCH = len(voices)   # số file giọng mỗi epoch = số file giọng của người có nhãn


def find_manifest():
    for root in SEARCH_ROOTS:
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, "MANIFEST.csv"))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError("không thấy MANIFEST.csv của dataset flag2027-1354-traindev-p")


def aux_media():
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
PERSONS = sorted(voices["person"].unique())
LABEL_OF = {p: i for i, p in enumerate(PERSONS)}
N_CLASS = len(PERSONS)
FACE_PATH = faces["path"].to_numpy()
FACE_VIDEO = faces["video"].astype(str).to_numpy()
VOICE_PATH = voices["path"].to_numpy()
VOICE_PERSON = voices["person"].to_numpy()
VOICE_VIDEO = voices["video"].astype(str).to_numpy()
VOICE_LABEL = np.array([LABEL_OF[p] for p in VOICE_PERSON])

trials = pd.read_csv(DEV_BASE / "dev/split_tables/trials.csv")
if SMOKE:
    trials = trials.groupby(["cell", "protocol", "label"]).head(10).reset_index(drop=True)
trials["face_path"] = [dataset_path(p, "dev") for p in trials["face"]]
trials["voice_path"] = [dataset_path(p, "dev") for p in trials["voice"]]


def face_for(voice_k, rng):
    candidates = face_index_by_person[VOICE_PERSON[voice_k]]
    other = candidates[FACE_VIDEO[candidates] != VOICE_VIDEO[voice_k]]
    candidates = other if len(other) else candidates
    return int(candidates[rng.integers(len(candidates))])


print(f"train: {N_CLASS} người (lớp), {len(faces)} mặt, {len(voices)} giọng; mỗi epoch {N_EPOCH} file giọng; "
      f"dev: {len(trials)} cặp", flush=True)

# %% [markdown]
# ## Cell 3. Tăng cường dữ liệu như code của tác giả
#
# Giọng: lấy ngẫu nhiên một đoạn 2 giây (file ngắn hơn thì lặp lại cho đủ), rồi luôn áp một trong bốn kiểu với xác suất bằng nhau: vang phòng (chập với một đáp ứng xung phòng mô phỏng của RIRS_NOISES), cộng nhạc MUSAN (SNR 5–15 dB), cộng 3–8 người nói MUSAN (SNR 13–20 dB), cộng tiếng ồn MUSAN (SNR 0–15 dB). File không phải 16 kHz được đổi về 16 kHz, file nhiều kênh lấy trung bình kênh.
#
# Giọng MUSAN là sách nói LibriVox nhiều ngôn ngữ và các phiên điều trần của chính phủ Mỹ. File LibriVox nào được ghi là tiếng Bengali hoặc Assam trong `ANNOTATIONS` bị bỏ, vì luật cuộc thi cấm học trên giọng tiếng Bengali; nếu không đọc được `ANNOTATIONS` thì bỏ cả phần LibriVox.
#
# Mặt: đọc bằng OpenCV (thứ tự kênh BGR, như tác giả), đổi cỡ 112 × 112, lật ngang với xác suất 0.5, làm mờ Gauss (nhân 5 × 9, σ 0.1–5), chuyển ảnh xám với xác suất 0.2, đưa về [0, 1].

# %%
print("[cell] 3. tăng cường giọng (MUSAN, RIR) và mặt", flush=True)
NOISE_SNR = {"noise": [0, 15], "speech": [13, 20], "music": [5, 15]}
NUM_NOISE = {"noise": [1, 1], "speech": [3, 8], "music": [1, 1]}
AUDIO_LENGTH = FRAME_LEN * 160 + 240
BANNED_LANGUAGES = {"bengali", "bangla", "assamese"}


def musan_lists():
    lists = {}
    for kind in ("noise", "speech", "music"):
        lists[kind] = sorted(glob.glob(str(MUSAN_ROOT / kind / "*" / "*.wav")))
    dropped = 0
    librivox = MUSAN_ROOT / "speech" / "librivox"
    annotations = librivox / "ANNOTATIONS"
    if annotations.exists():
        banned = set()
        languages = {}
        for line in annotations.read_text(encoding="utf-8", errors="replace").splitlines():
            tokens = line.lower().split()
            if not tokens:
                continue
            for t in tokens[1:]:
                languages[t] = languages.get(t, 0) + 1
            if BANNED_LANGUAGES & set(tokens[1:]):
                banned.add(Path(tokens[0]).stem)
        before = len(lists["speech"])
        lists["speech"] = [f for f in lists["speech"] if Path(f).stem not in banned]
        dropped = before - len(lists["speech"])
        print("  nhãn trong ANNOTATIONS của LibriVox (từ, số dòng):", dict(sorted(languages.items(), key=lambda kv: -kv[1])[:30]))
    else:
        before = len(lists["speech"])
        lists["speech"] = [f for f in lists["speech"] if "/librivox/" not in f.replace("\\", "/")]
        dropped = before - len(lists["speech"])
        print("  không thấy ANNOTATIONS của LibriVox: bỏ cả phần LibriVox")
    print(f"  MUSAN: noise {len(lists['noise'])}, speech {len(lists['speech'])} (bỏ {dropped}), music {len(lists['music'])}")
    return lists


NOISE_LIST = musan_lists()
RIR_FILES = sorted(glob.glob(str(RIR_ROOT / "*" / "*" / "*.wav")))
print(f"  RIR: {len(RIR_FILES)} file")
assert RIR_FILES and all(NOISE_LIST.values()), "thiếu file MUSAN hoặc RIR"


def read_segment(path, length, rng):
    # Một đoạn `length` mẫu ở 16 kHz, bắt đầu ngẫu nhiên; file ngắn hơn được lặp lại (numpy.pad 'wrap' như tác giả).
    info = sf.info(path)
    sr = info.samplerate
    need = int(math.ceil(length * sr / 16000))
    if info.frames <= need:
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
    else:
        start = int(rng.random() * (info.frames - need))
        wave, sr = sf.read(path, start=start, stop=start + need, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if sr != 16000:
        wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, 16000).numpy()
    if len(wave) <= length:
        wave = np.pad(wave, (0, length - len(wave) + 1), "wrap")
    start = int(rng.random() * (len(wave) - length))
    return wave[start:start + length].astype(np.float64)


def add_reverb(audio, rng):
    rir, _ = sf.read(RIR_FILES[rng.integers(len(RIR_FILES))])
    rir = rir if rir.ndim == 1 else rir[:, 0]
    rir = rir.astype(np.float32) / np.sqrt(np.sum(rir.astype(np.float64) ** 2))
    return signal.convolve(audio, rir, mode="full")[:len(audio)]


def add_noise(audio, kind, rng):
    clean_db = 10 * np.log10(np.mean(audio ** 2) + 1e-4)
    k = rng.integers(NUM_NOISE[kind][0], NUM_NOISE[kind][1] + 1)
    chosen = rng.choice(len(NOISE_LIST[kind]), size=min(k, len(NOISE_LIST[kind])), replace=False)
    total = np.zeros_like(audio)
    for i in chosen:
        noise = read_segment(NOISE_LIST[kind][i], len(audio), rng)
        noise_db = 10 * np.log10(np.mean(noise ** 2) + 1e-4)
        snr = rng.uniform(NOISE_SNR[kind][0], NOISE_SNR[kind][1])
        total += np.sqrt(10 ** ((clean_db - noise_db - snr) / 10)) * noise
    return audio + total


def augment_audio(audio, rng):
    kind = rng.integers(1, 5)                       # 1..4 như random.randint(1, 4) của tác giả
    if kind == 1:
        return add_reverb(audio, rng)
    return add_noise(audio, {2: "music", 3: "speech", 4: "noise"}[kind], rng)


FACE_AUGMENT = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor()])


class PairFiles(torch.utils.data.Dataset):
    # Một mẫu = (đoạn giọng đã tăng cường, ảnh mặt đã tăng cường, nhãn, đọc được?).
    def __init__(self, voice_idx, face_idx, epoch_seed):
        self.voice_idx, self.face_idx, self.epoch_seed = voice_idx, face_idx, epoch_seed

    def __len__(self):
        return len(self.voice_idx)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.epoch_seed, i))
        v, f = self.voice_idx[i], self.face_idx[i]
        try:
            audio = augment_audio(read_segment(VOICE_PATH[v], AUDIO_LENGTH, rng), rng)
            frame = cv2.imread(FACE_PATH[f])
            face = FACE_AUGMENT(cv2.resize(frame, (112, 112)))
            ok = bool(np.isfinite(audio).all())
        except Exception:
            audio, face, ok = np.zeros(AUDIO_LENGTH), torch.zeros(3, 112, 112), False
        return torch.from_numpy(np.nan_to_num(audio).astype(np.float32)), face, int(VOICE_LABEL[v]), ok


def epoch_loader(epoch, rng):
    voice_idx = rng.choice(len(VOICE_PATH), min(N_EPOCH, len(VOICE_PATH)), replace=False)
    face_idx = np.array([face_for(k, rng) for k in voice_idx])
    data = PairFiles(voice_idx, face_idx, epoch_seed=SEED * 100000 + epoch)
    return torch.utils.data.DataLoader(data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                                       drop_last=True, pin_memory=torch.cuda.is_available(), persistent_workers=False)

# %% [markdown]
# ## Cell 4. Hai encoder và bộ phân loại chung
#
# Code chép từ `module/audiomodel.py`, `module/visualmodel.py` và `module/loss.py` của tác giả (giấy phép MIT, © 2025 Zhihua Fang); IResNet gốc của InsightFace. Chỉ sửa một điểm không đổi phép tính: hàm che phổ của ECAPA tạo mặt nạ trên đúng thiết bị của tensor thay vì gọi `.cuda()`, vì hai encoder nằm trên hai GPU.
#
# ECAPA-TDNN: tiền nhấn 0.97, phổ mel 80 dải (cửa sổ Hamming 25 ms, bước 10 ms, 20–7 600 Hz), log, trừ trung bình theo thời gian; khi học có che ngẫu nhiên tới 10 % trục thời gian và 10 % trục tần số. Ba khối Res2Net có nén-kích thích, gộp thống kê có chú ý, ra 512 chiều. IResNet-18: bốn tầng khối cơ bản (2, 2, 2, 2), lớp kết nối đầy đủ ra 512 chiều. Bộ phân loại chung là một ma trận `N_CLASS × 512` không bias, khởi tạo Xavier.

# %%
print("[cell] 4. ECAPA-TDNN 1024, IResNet-18, bộ phân loại chung", flush=True)


class SEModule(nn.Module):
    def __init__(self, channels, bottleneck=128):
        super().__init__()
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0), nn.ReLU(),
                                nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0), nn.Sigmoid())

    def forward(self, input):
        return input * self.se(input)


class Bottle2neck(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=None, dilation=None, scale=8):
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        num_pad = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size=kernel_size, dilation=dilation, padding=num_pad) for _ in range(self.nums)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.width = width
        self.se = SEModule(planes)

    def forward(self, x):
        residual = x
        out = self.bn1(self.relu(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.bns[i](self.relu(self.convs[i](sp)))
            out = sp if i == 0 else torch.cat((out, sp), 1)
        out = torch.cat((out, spx[self.nums]), 1)
        out = self.bn3(self.relu(self.conv3(out)))
        out = self.se(out)
        out += residual
        return out


class PreEmphasis(nn.Module):
    def __init__(self, coef=0.97):
        super().__init__()
        self.coef = coef
        self.register_buffer("flipped_filter", torch.FloatTensor([-self.coef, 1.]).unsqueeze(0).unsqueeze(0))

    def forward(self, input):
        input = F.pad(input.unsqueeze(1), (1, 0), "reflect")
        return F.conv1d(input, self.flipped_filter).squeeze(1)


class ECAPA_TDNN(nn.Module):
    def __init__(self, embedding_size=512):
        super().__init__()
        C = 1024
        self.torchfbank = nn.Sequential(PreEmphasis(), torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, win_length=400, hop_length=160, f_min=20, f_max=7600, window_fn=torch.hamming_window, n_mels=80))
        self.conv1 = nn.Conv1d(80, C, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(C)
        self.layer1 = Bottle2neck(C, C, kernel_size=3, dilation=2, scale=8)
        self.layer2 = Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8)
        self.layer3 = Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        self.layer4 = nn.Conv1d(3 * C, 1536, kernel_size=1)
        self.attention = nn.Sequential(nn.Conv1d(4608, 256, kernel_size=1), nn.ReLU(), nn.BatchNorm1d(256), nn.Tanh(),
                                       nn.Conv1d(256, 1536, kernel_size=1), nn.Softmax(dim=2))
        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, embedding_size)
        self.bn6 = nn.BatchNorm1d(embedding_size)

    def forward(self, x, aug=False):
        with torch.no_grad():
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = self.torchfbank(x) + 1e-6
                x = x.log()
                x = x - torch.mean(x, dim=-1, keepdim=True)
                if aug:
                    x = self.mask(x, max_fmask=0.1, max_tmask=0.1)
        x = self.bn1(self.relu(self.conv1(x)))
        x1 = self.layer1(x)
        x2 = self.layer2(x + x1)
        x3 = self.layer3(x + x1 + x2)
        x = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))
        t = x.size()[-1]
        global_x = torch.cat((x, torch.mean(x, dim=2, keepdim=True).repeat(1, 1, t),
                              torch.sqrt(torch.var(x, dim=2, keepdim=True).clamp(min=1e-4)).repeat(1, 1, t)), dim=1)
        w = self.attention(global_x)
        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, dim=2) - mu ** 2).clamp(min=1e-4))
        x = self.bn5(torch.cat((mu, sg), 1))
        return self.bn6(self.fc6(x))

    def mask(self, x, max_fmask, max_tmask):
        b, f, t = x.shape
        orig_shape = x.shape
        dev = x.device
        if max_tmask != 0:
            max_tmask = int(max_tmask * t)
            tmask_len = torch.randint(0, max_tmask, (b, 1)).unsqueeze(2).to(dev)
            tmask_pos = torch.randint(0, max(1, t - int(tmask_len.max())), (b, 1)).unsqueeze(2).to(dev)
            arange = torch.arange(t, device=dev).view(1, 1, -1)
            mask = ((tmask_pos <= arange) * (arange < (tmask_pos + tmask_len))).any(dim=1).unsqueeze(1)
            x = x.masked_fill_(mask, 0.0).view(*orig_shape)
        if max_fmask != 0:
            max_fmask = int(max_fmask * f)
            fmask_len = torch.randint(0, max_fmask, (b, 1)).unsqueeze(2).to(dev)
            fmask_pos = torch.randint(0, max(1, f - int(fmask_len.max())), (b, 1)).unsqueeze(2).to(dev)
            arange = torch.arange(f, device=dev).view(1, 1, -1)
            mask = ((fmask_pos <= arange) * (arange < (fmask_pos + fmask_len))).any(dim=1).unsqueeze(2)
            x = x.masked_fill_(mask, 0.0).view(*orig_shape)
        return x


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class IBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05)
        self.conv1 = conv3x3(inplanes, planes)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-05)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-05)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.bn3(self.conv2(self.prelu(self.bn2(self.conv1(self.bn1(x))))))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return out


class IResNet(nn.Module):
    fc_scale = 7 * 7

    def __init__(self, layers=(2, 2, 2, 2), dropout=0, num_features=512):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes, eps=1e-05)
        self.prelu = nn.PReLU(self.inplanes)
        self.layer1 = self._make_layer(64, layers[0], stride=2)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.bn2 = nn.BatchNorm2d(512, eps=1e-05)
        self.dropout = nn.Dropout(p=dropout, inplace=True)
        self.fc = nn.Linear(512 * self.fc_scale, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-05)
        nn.init.constant_(self.features.weight, 1.0)
        self.features.weight.requires_grad = False
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.1)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(conv1x1(self.inplanes, planes, stride), nn.BatchNorm2d(planes, eps=1e-05))
        layers = [IBasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [IBasicBlock(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.prelu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.bn2(x), 1)
        x = self.dropout(x)
        x = self.fc(x.float())
        return self.features(x)


class SharedSoftmax(nn.Module):
    # Softmax của tác giả: logit = x · Wᵀ, không bias; cùng một W cho vectơ giọng và vectơ mặt (share_head: True).
    def __init__(self, n_class, emb_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(n_class, emb_dim))
        nn.init.xavier_normal_(self.weight, gain=1)

    def forward(self, x, label):
        output = F.linear(x, self.weight)
        loss = F.cross_entropy(output, label)
        acc = (output.argmax(1) == label).float().mean()
        return loss, acc


set_seed(SEED)
speaker_encoder = ECAPA_TDNN(embedding_size=EMBEDDING_DIM).to(GPU_AUDIO)
face_encoder = IResNet(num_features=EMBEDDING_DIM).to(GPU_FACE)
classifier = SharedSoftmax(N_CLASS, EMBEDDING_DIM).to(GPU_AUDIO)
modules = nn.ModuleDict({"speaker_encoder": speaker_encoder, "face_encoder": face_encoder, "classifier": classifier})
optimizer = torch.optim.Adam(modules.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
print(f"ECAPA {sum(p.numel() for p in speaker_encoder.parameters()) / 1e6:.2f} M tham số, "
      f"IResNet-18 {sum(p.numel() for p in face_encoder.parameters()) / 1e6:.2f} M, bộ phân loại {N_CLASS} × {EMBEDDING_DIM}", flush=True)

# %% [markdown]
# ## Cell 5. Học
#
# Mỗi bước: vectơ giọng và vectơ mặt qua cùng bộ phân loại, cộng hai mất mát cross-entropy với λ × trung bình theo lô của tổng bình phương sai số giữa hai vectơ (`mse_loss(reduction='none').sum(dim=1)` của tác giả). Học bằng độ chính xác hỗn hợp như tác giả. Tốc độ học của epoch e là 0.001 × 0.97^⌊(e − 1) / 5⌋, đúng như `StepLR(step_size=5)` gọi `step(epoch − 1)` ở đầu mỗi epoch.
#
# Notebook in một dòng mỗi epoch (mất mát, độ chính xác phân loại hai phía, thời gian) và giữ bản sao trọng số của 5 epoch gần nhất trong bộ nhớ. Học dừng ở `MAX_EPOCH` hoặc khi epoch kế tiếp sẽ vượt trần thời gian; khi đó trọng số cuối là trung bình của 5 bản sao.

# %%
print("[cell] 5. học", flush=True)
scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
recent = deque(maxlen=N_AVERAGE)
rng = np.random.default_rng(SEED)
start_time = time.time()
epoch_seconds = []
epochs_done, stopped = 0, False
history = []
for epoch in range(1, MAX_EPOCH + 1):
    lr = LR * LR_DECAY ** ((epoch - 1) // LR_STEP)
    for group in optimizer.param_groups:
        group["lr"] = lr
    modules.train()
    t0 = time.time()
    sums = np.zeros(5)
    n_steps, n_bad = 0, 0
    for speech, face, labels, ok in epoch_loader(epoch, rng):
        n_bad += int((~ok).sum())
        if ok.sum() < 2:
            continue
        speech, face, labels = speech[ok], face[ok], labels[ok]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=GPU_AUDIO.type, enabled=torch.cuda.is_available()):
            a_emb = speaker_encoder(speech.to(GPU_AUDIO, non_blocking=True), aug=True)
            v_emb = face_encoder(face.to(GPU_FACE, non_blocking=True)).to(GPU_AUDIO)
            y = labels.to(GPU_AUDIO)
            loss_a, acc_a = classifier(a_emb, y)
            loss_v, acc_v = classifier(v_emb, y)
            loss_align = ALIGNMENT_WEIGHT * F.mse_loss(a_emb.float(), v_emb.float(), reduction="none").sum(dim=1).mean()
            loss = loss_a + loss_v + loss_align
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        sums += [float(loss), float(loss_a), float(loss_v), float(acc_a), float(acc_v)]
        n_steps += 1
    epoch_seconds.append(time.time() - t0)
    epochs_done = epoch
    m = sums / max(n_steps, 1)
    history.append({"epoch": epoch, "lr": lr, "loss": m[0], "loss_voice": m[1], "loss_face": m[2], "acc_voice": m[3], "acc_face": m[4],
                    "seconds": epoch_seconds[-1], "unreadable": n_bad})
    elapsed_h = (time.time() - start_time) / 3600
    print(f"  epoch {epoch}/{MAX_EPOCH}: lr {lr:.5f} loss {m[0]:.3f} (giọng {m[1]:.3f}, mặt {m[2]:.3f}) "
          f"acc giọng {100 * m[3]:.1f} % mặt {100 * m[4]:.1f} %, {epoch_seconds[-1]:.0f} s, đã {elapsed_h:.2f} h, file hỏng {n_bad}", flush=True)
    recent.append({k: v.detach().to("cpu", copy=True) for k, v in modules.state_dict().items()})
    if epoch == 1:
        print(f"  dự kiến {MAX_EPOCH} epoch: {epoch_seconds[0] * MAX_EPOCH / 3600:.1f} h (trần {BUDGET_HOURS} h)", flush=True)
    if epoch < MAX_EPOCH and elapsed_h + 1.1 * np.mean(epoch_seconds[-5:]) / 3600 > BUDGET_HOURS:
        stopped = True
        print(f"  dừng vì trần thời gian sau {epoch} epoch", flush=True)
        break

averaged = {}
for k, v in recent[-1].items():
    averaged[k] = torch.stack([s[k].float() for s in recent]).mean(0).to(v.dtype) if v.is_floating_point() else v
modules.load_state_dict(averaged)
print(f"trọng số cuối = trung bình {len(recent)} epoch cuối ({epochs_done - len(recent) + 1}–{epochs_done})", flush=True)
pd.DataFrame(history).to_csv(OUT / f"history_{ROW}.csv", index=False)

# %% [markdown]
# ## Cell 6. Chấm dev và bảng EER
#
# Như tác giả: giọng đưa nguyên file vào ECAPA (không cắt, không tăng cường), ảnh đọc bằng OpenCV, đổi cỡ 112 × 112, chia 255; hai vectơ chuẩn hoá L2. Tác giả xếp hạng bằng bình phương khoảng cách giữa hai vectơ đã chuẩn hoá, bằng 2 − 2 × cosine, nên ta lưu cosine (cao là cùng người). Bảng EER gồm bốn cột (Urdu thay Bangla) và VAL4, kèm khoảng tin cậy bootstrap theo người mặt, cùng hàm với dòng 5.

# %%
print("[cell] 6. chấm dev, bảng EER, lưu kết quả", flush=True)


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:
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


def full_wave(path):
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if sr != 16000:
        wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, 16000).numpy()
    if len(wave) < 400:
        wave = np.pad(wave, (0, 400 - len(wave)), "wrap")
    return wave


modules.eval()
face_files, voice_files = sorted(set(trials["face_path"])), sorted(set(trials["voice_path"]))
with torch.no_grad():
    zv = []
    for path in voice_files:
        zv.append(F.normalize(speaker_encoder(torch.from_numpy(full_wave(path))[None].to(GPU_AUDIO)), dim=1).float().cpu())
    zf = []
    for lo in range(0, len(face_files), 64):
        batch = [torch.from_numpy(np.transpose(cv2.resize(cv2.imread(p), (112, 112)), (2, 0, 1)).copy()).float().div_(255)
                 for p in face_files[lo:lo + 64]]
        zf.append(F.normalize(face_encoder(torch.stack(batch).to(GPU_FACE)), dim=1).float().cpu())
zv, zf = torch.cat(zv).numpy(), torch.cat(zf).numpy()
fi = {p: i for i, p in enumerate(face_files)}
vi = {p: i for i, p in enumerate(voice_files)}
scores = trials[["key", "cell", "protocol", "label", "face_person"]].copy()
scores["score"] = (zf[trials["face_path"].map(fi).to_numpy()] * zv[trials["voice_path"].map(vi).to_numpy()]).sum(axis=1)

table = pd.DataFrame({f"seed {SEED}": eer_table(scores, "score")}).T
ci = bootstrap_ci(scores, "score", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4: {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")
scores.to_csv(OUT / f"scores_{ROW}.csv", index=False)
json.dump({"row": ROW, "seed": SEED, "epochs_done": epochs_done, "budget_stop": stopped, "max_epoch": MAX_EPOCH,
           "alignment_weight": ALIGNMENT_WEIGHT, "n_class": N_CLASS, "n_epoch_voices": N_EPOCH,
           "musan_files": {k: len(v) for k, v in NOISE_LIST.items()}, "rir_files": len(RIR_FILES),
           "table": table.round(4).to_dict(orient="index"), "ci95": ci},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
torch.save({k: v for k, v in modules.state_dict().items() if not k.startswith("classifier")}, OUT / f"{ROW}.pt")
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
