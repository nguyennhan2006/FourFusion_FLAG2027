# %% [markdown]
# # 02. Đặc trưng giọng, nhóm A
#
# Notebook này chạy ba encoder giọng đông cứng: ECAPA-TDNN mà Ban tổ chức dùng cho file đặc trưng giọng, bộ ước tuổi và giới wav2vec2 của audeering, và encoder của Whisper-large-v3. Sáu encoder nhận dạng người nói của WeSpeaker nằm ở notebook 03.
#
# Cần gắn bộ dữ liệu r01 (README mục 3) và bật Internet. Whisper là phần nặng nhất (khoảng 9,5 giờ GPU cho 165 nghìn file); hai encoder còn lại mỗi cái hơn 1 giờ. Biến môi trường `ENCODERS` cho phép mỗi encoder chạy trong một notebook riêng, còn `SHARD` và `NSHARD` chia danh sách file thành nhiều phần chạy song song (notebook 20–22 tự ghép các phần theo `relpath`, miễn là chúng nằm cùng độ sâu thư mục). Mỗi encoder ghi vào thư mục `voice_<tên>/` gồm `voice_<tên>.npy` và `voices_index.csv`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Cửa sổ âm thanh theo nguồn giống hệ đã nộp. File MAV-Celeb của tập train được cắt lấy 12 giây ở giữa, vì hệ đã nộp trích chúng từ một bộ đệm cắt như vậy. File VoxCeleb2 và VoxBlink trong dataset đã là đoạn 3 giây. File bản 4 và mọi file dev được dùng nguyên, giống file thi thật. File ngắn hơn 1 giây được lặp lại cho đủ 1 giây.
#
# ECAPA và Whisper chạy trên mọi nguồn vì chúng vào khối giọng của bộ chiếu cặp LPCA, vốn học trên cả người VoxCeleb2 và VoxBlink. Bộ ước tuổi chỉ cần cho người có nhãn.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, danh sách file giọng", flush=True)
print("[boot] 02: đặc trưng giọng nhóm A", flush=True)

import os, glob, json, math, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------- Cấu hình ----------------
ENCODERS = os.environ.get("ENCODERS", "ecapa_btc,age_gender,whisper").split(",")
SHARD = int(os.environ.get("SHARD", "0"))       # chia danh sách file thành NSHARD phần, lượt này chạy phần SHARD
NSHARD = int(os.environ.get("NSHARD", "1"))
LABELLED = ["btc_v4", "mavceleb_v1", "mavceleb_v2"]
SOURCES = {"ecapa_btc": None, "whisper": None, "age_gender": LABELLED}
MAV_TRAIN_WINDOW_SEC = 12        # file MAV-Celeb của train: lấy 12 giây ở giữa
WHISPER_MAX_SEC = 30             # Whisper chỉ nhìn 30 giây đầu
WHISPER_BATCH = 16
NUM_WORKERS = 4
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử: 20 file mỗi nguồn
OUT = Path("/kaggle/working") if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else Path("out_02")
CACHE = Path("/tmp/r01_cache") if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else OUT / "cache"   # trọng số tải về nằm ngoài output
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AGE_GENDER_ID, AGE_GENDER_REV = "audeering/wav2vec2-large-robust-24-ft-age-gender", "bad2737f529168bc3d3fcd97edfaba9583c7d36d"
WHISPER_ID, WHISPER_REV = "openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"
MAV_SOURCES = ("mavceleb_v1", "mavceleb_v2")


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


def download(url, name):
    dest = CACHE / name
    if not dest.exists():
        torch.hub.download_url_to_file(url, str(dest) + ".part", progress=False)
        os.replace(str(dest) + ".part", dest)
    return dest


manifest = pd.read_csv(find_file(os.environ.get("MANIFEST_NAME", "MANIFEST.csv")))   # MANIFEST_hi.csv: chỉ giọng Hindi
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
if SMOKE:
    voices = voices.groupby(["split", "source"]).head(20).reset_index(drop=True)
if NSHARD > 1:
    voices = voices.iloc[SHARD::NSHARD].reset_index(drop=True)
print("thiết bị:", DEVICE)
print("file giọng:", len(voices), voices.groupby(["split", "source"]).size().to_dict())

# %% [markdown]
# ## Cell 2. Đọc âm thanh và hàm trích chung
#
# `load_wave` đọc một file thành sóng mono 16 kHz rồi áp cửa sổ của nguồn. File hỏng hoặc im lặng trả về `None` và thành một dòng NaN trong ma trận đặc trưng. Việc đọc file chạy song song trong `DataLoader`, còn mạng xử lý từng file một, nên đặc trưng của một file không phụ thuộc file khác.
#
# `extract` nhận một hàm `embed(wave)` trả về vector và ghi ma trận cùng file chỉ mục.

# %%
print("[cell] 2. đọc âm thanh, hàm trích chung", flush=True)
import soundfile as sf
import torchaudio.functional as AF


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


class VoiceFiles(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows.to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return load_wave(r["relpath"], r["split"], r["source"])


def rows_for(name):
    sources = SOURCES[name]
    return voices if sources is None else voices[voices["source"].isin(sources)].reset_index(drop=True)


def keep_as_is(sample):
    # batch_size=None: DataLoader trả từng file; hàm này giữ nguyên mảng numpy (mặc định nó đổi sang tensor)
    return sample


def wave_loader(rows):
    return torch.utils.data.DataLoader(VoiceFiles(rows), batch_size=None, num_workers=NUM_WORKERS,
                                       shuffle=False, collate_fn=keep_as_is)


def save(name, rows, matrix):
    folder = OUT / f"voice_{name}"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"voice_{name}.npy", matrix.astype(np.float32))
    rows[["relpath", "split", "source", "person"]].to_csv(folder / "voices_index.csv", index=False)
    n_bad = int((~np.isfinite(matrix).all(1)).sum())
    print(f"  {name}: {matrix.shape}, {n_bad} file hỏng -> {folder}", flush=True)


@torch.inference_mode()
def extract(name, embed, dim):
    rows = rows_for(name)
    matrix = np.full((len(rows), dim), np.nan, np.float32)
    for i, wave in enumerate(wave_loader(rows)):
        if wave is not None:
            matrix[i] = embed(wave)
        if i % 5000 == 0:
            print(f"  {name}: {i}/{len(rows)}", flush=True)
    save(name, rows, matrix)


def free_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 3. ECAPA-TDNN của Ban tổ chức
#
# Ban tổ chức tạo file đặc trưng giọng 192 chiều bằng mô hình ECAPA-TDNN `yangwang825/ecapa-tdnn-vox2` của SpeechBrain, học trên VoxCeleb2. Ta chạy lại đúng mô hình đó trên cả file, để có cùng đặc trưng cho mọi nguồn chứ không riêng bản 4.

# %%
print("[cell] 3. ECAPA-TDNN của Ban tổ chức", flush=True)

if "ecapa_btc" in ENCODERS:
    try:
        import speechbrain
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "speechbrain"], check=True)
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    ecapa = EncoderClassifier.from_hparams(source="yangwang825/ecapa-tdnn-vox2", savedir=str(CACHE / "sb_btc"),
                                           run_opts={"device": str(DEVICE)}, local_strategy=LocalStrategy.COPY)
    extract("ecapa_btc", lambda w: ecapa.encode_batch(torch.from_numpy(w)[None]).squeeze().float().cpu().numpy(), 192)
    del ecapa
    free_gpu()

# %% [markdown]
# ## Cell 4. Tuổi và giới từ giọng
#
# Mô hình wav2vec2-large của audeering có hai đầu ra: tuổi (thang 0–1, ta nhân 100) và xác suất ba lớp nữ, nam, trẻ em. Lớp `AgeGender` dưới đây chép theo thẻ mô hình: lấy trung bình trạng thái ẩn theo thời gian rồi qua hai đầu nhỏ. Mỗi file cho bốn cột: tuổi, p(nữ), p(nam), p(trẻ em). Cột p(nam) là điều kiện `pv` của bộ trộn, tuổi là `agev`.

# %%
print("[cell] 4. tuổi và giới từ giọng (audeering)", flush=True)

if "age_gender" in ENCODERS:
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class Head(nn.Module):
        def __init__(self, config, n_out):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, n_out)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class AgeGender(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age = Head(config, 1)
            self.gender = Head(config, 3)
            self.post_init()

        def forward(self, x):
            hidden = self.wav2vec2(x)[0].mean(1)
            return self.age(hidden), torch.softmax(self.gender(hidden), 1)

    ag_processor = Wav2Vec2FeatureExtractor.from_pretrained(AGE_GENDER_ID, revision=AGE_GENDER_REV)
    ag_model = AgeGender.from_pretrained(AGE_GENDER_ID, revision=AGE_GENDER_REV).to(DEVICE).eval()

    def ag_embed(wave):
        x = ag_processor(wave, sampling_rate=16000, return_tensors="pt")["input_values"].to(DEVICE)
        age, gender = ag_model(x)
        return np.r_[100 * age.float().cpu().numpy()[0], gender.float().cpu().numpy()[0]]

    extract("age_gender", ag_embed, 4)
    del ag_model
    free_gpu()

# %% [markdown]
# ## Cell 5. Encoder của Whisper-large-v3
#
# Whisper luôn nhận 30 giây phổ mel; đoạn ngắn hơn được đệm im lặng. Ta chạy encoder ở fp16 rồi lấy trung bình trên các khung ứng với phần âm thanh thật, tức `⌈thời lượng / 30 × 1500⌉` khung đầu. Vì mọi đầu vào cùng dài 30 giây và encoder không dùng mặt nạ, chạy theo lô 16 file cho cùng kết quả như chạy từng file. Vector có 1 280 chiều và vào khối giọng của LPCA.

# %%
print("[cell] 5. encoder Whisper-large-v3", flush=True)

if "whisper" in ENCODERS:
    from transformers import WhisperFeatureExtractor, WhisperModel
    wh_processor = WhisperFeatureExtractor.from_pretrained(WHISPER_ID, revision=WHISPER_REV)
    wh_encoder = WhisperModel.from_pretrained(WHISPER_ID, revision=WHISPER_REV, torch_dtype=torch.float16).encoder.to(DEVICE).eval()
    rows = rows_for("whisper")
    matrix = np.full((len(rows), wh_encoder.config.d_model), np.nan, np.float32)

    @torch.inference_mode()
    def whisper_batch(indices, waves):
        waves = [w[:WHISPER_MAX_SEC * 16000] for w in waves]
        x = wh_processor(waves, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE, torch.float16)
        hidden = wh_encoder(x).last_hidden_state.float()
        for j, (i, w) in enumerate(zip(indices, waves)):
            n = max(1, min(hidden.shape[1], math.ceil(len(w) / 16000 / 30 * hidden.shape[1])))
            matrix[i] = hidden[j, :n].mean(0).cpu().numpy()

    pending_i, pending_w = [], []
    for i, wave in enumerate(wave_loader(rows)):
        if wave is not None:
            pending_i.append(i)
            pending_w.append(wave)
        if len(pending_w) == WHISPER_BATCH:
            whisper_batch(pending_i, pending_w)
            pending_i, pending_w = [], []
        if i % 5000 == 0:
            print(f"  whisper: {i}/{len(rows)}", flush=True)
    if pending_w:
        whisper_batch(pending_i, pending_w)
    save("whisper", rows, matrix)
    del wh_encoder
    free_gpu()

json.dump({"encoders": ENCODERS, "n_voices": int(len(voices)), "smoke": SMOKE},
          open(OUT / "manifest_02.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("xong:", sorted(p.name for p in OUT.iterdir()))
