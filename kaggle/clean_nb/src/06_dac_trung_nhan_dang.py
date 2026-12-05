# %% [markdown]
# # 06. Đặc trưng nhận dạng cho bộ chiếu tiếng Anh (dòng 9)
#
# Dòng 9 là hệ đã nộp Evaluation 13.54: dòng 7 cộng bộ chiếu nhận dạng cho tiếng Anh. Bộ chiếu này nhận đầu vào từ các encoder nhận dạng người đông cứng. Phía mặt có VGG-Face fc7 (notebook 01), AdaFace IR-101 và ArcFace R100. Phía giọng có ECAPA của Ban tổ chức (notebook 02) và ECAPA của SpeechBrain, lấy cả vectơ 192 chiều lẫn đầu ra 6 144 chiều của tầng gộp thống kê. Notebook này trích ba đặc trưng còn thiếu, bằng đúng cách đã làm ra đặc trưng của hệ đã nộp (`kaggle/flag_extract.py`, `kaggle/flag_models.py`, `Experiment/XJF-01/extract_eval.py`).
#
# Bộ chiếu chỉ học trên người có nhãn (bản 4, MAV-Celeb bản 1 và 2), không dùng người phụ VoxCeleb2 / VoxBlink, nên notebook chỉ trích cho người có nhãn của train và cho toàn bộ dev. Cần gắn dataset `ngnnguynchn/flag2027-1354-traindev-p` và bật Internet để tải trọng số; một GPU T4, khoảng một giờ. Mỗi đặc trưng ghi vào một thư mục `face_<tên>/` hoặc `voice_<tên>/` theo cùng quy ước với notebook 01 và 02 (ma trận `.npy` cộng file chỉ mục, dòng *i* ứng với dòng *i*).

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Cell cài ba thư viện chưa có sẵn trên ảnh Kaggle (insightface cho bộ phát hiện mặt và ArcFace, onnxruntime-gpu để chạy hai mô hình ONNX đó trên GPU; omegaconf, fvcore, iopath, einops cho bản phát hành AdaFace), rồi đọc bảng `MANIFEST.csv` và giữ lại ảnh, giọng của người có nhãn cùng mọi file dev.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, danh sách file", flush=True)
print("[boot] 06: đặc trưng nhận dạng", flush=True)
import os, glob, json, math, subprocess, sys, time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "-q", "install", "onnxruntime-gpu", "onnx", "omegaconf", "fvcore", "iopath", "einops"], check=True)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps", "insightface==2.0"], check=True)
try:
    import speechbrain
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "speechbrain"], check=True)

import numpy as np
import pandas as pd
import soundfile as sf
import cv2
import torch
import torchaudio.functional as AF

# ---------------- Cấu hình ----------------
LABELLED = ["btc_v4", "mavceleb_v1", "mavceleb_v2"]
MAV_SOURCES = ["mavceleb_v1", "mavceleb_v2"]
MAV_TRAIN_WINDOW_SEC = 12        # như notebook 02: file MAV-Celeb của train lấy 12 giây ở giữa
DET_SIZE, DET_THRESH = (224, 224), 0.3
ADAFACE_ID = "minchul/cvlface_adaface_ir101_webface12m"
ECAPA_ID = "speechbrain/spkrec-ecapa-voxceleb"
NUM_WORKERS = 4
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử: 20 file mỗi (split, nguồn, loại)
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_06")
CACHE = Path("/tmp/r01_cache") if Path("/kaggle/working").exists() else OUT / "cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]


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
    raise FileNotFoundError(name)


TRAIN_BASE, DEV_BASE = find_base("train"), find_base("dev")


def media_path(relpath):
    return str((TRAIN_BASE if relpath.startswith("train/") else DEV_BASE) / relpath)


manifest = pd.read_csv(find_file("MANIFEST.csv"))
manifest = manifest[manifest["kind"].isin(["face", "voice"])
                    & ((manifest["split"] == "dev") | manifest["source"].isin(LABELLED))].reset_index(drop=True)
if SMOKE:
    manifest = manifest.groupby(["split", "source", "kind"]).head(20).reset_index(drop=True)
faces = manifest[manifest["kind"] == "face"].reset_index(drop=True)
voices = manifest[manifest["kind"] == "voice"].reset_index(drop=True)
print("thiết bị:", DEVICE)
print("ảnh mặt:", len(faces), faces.groupby(["split", "source"]).size().to_dict())
print("giọng:", len(voices), voices.groupby(["split", "source"]).size().to_dict())

# %% [markdown]
# ## Cell 2. Phát hiện và căn mặt
#
# Bộ phát hiện SCRFD của gói `buffalo_l` (insightface) chạy trên ảnh 224 × 224 với ngưỡng 0.3. Khi ảnh có nhiều khuôn mặt, ta chọn mặt lớn và gần tâm nhất, vì các ảnh đã được cắt quanh người nói. Năm điểm mốc của mặt đó đưa ảnh về khuôn ArcFace 112 × 112. Ảnh không thấy mặt thì cắt bỏ 15 % mỗi cạnh rồi đổi cỡ. Hàm `align_face` chép đúng từ `kaggle/flag_extract.py`; ArcFace và AdaFace dùng chung ảnh đã căn, như ở hệ đã nộp.

# %%
print("[cell] 2. phát hiện và căn mặt (SCRFD buffalo_l)", flush=True)
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.utils import face_align

providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
app = FaceAnalysis(name="buffalo_l", root=str(CACHE / "insightface"), allowed_modules=["detection", "recognition"], providers=providers)
app.prepare(ctx_id=0 if DEVICE.type == "cuda" else -1, det_size=DET_SIZE, det_thresh=DET_THRESH)
arcface = app.models["recognition"]
print("onnxruntime:", providers, "| ArcFace chạy trên", arcface.session.get_providers(), flush=True)


def align_face(det_model, img):
    faces_found = det_model.detect(img, max_num=0, metric="default")
    bboxes, kpss = faces_found if isinstance(faces_found, tuple) else (faces_found, None)
    if bboxes is not None and len(bboxes) and kpss is not None:
        h, w = img.shape[:2]
        ctr = np.array([w / 2, h / 2])
        area = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        dist = np.linalg.norm((bboxes[:, :2] + bboxes[:, 2:4]) / 2 - ctr, axis=1)
        j = int(np.argmax(area - 2.0 * dist ** 2))
        return face_align.norm_crop(img, landmark=kpss[j], image_size=112), True
    h, w = img.shape[:2]
    m = int(min(h, w) * 0.15)
    return cv2.resize(img[m:h - m, m:w - m], (112, 112)), False


class ImageFiles(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])
        return img if img is not None else np.zeros((112, 112, 3), np.uint8), img is not None


loader = torch.utils.data.DataLoader(ImageFiles([media_path(r) for r in faces["relpath"]]), batch_size=None,
                                     num_workers=NUM_WORKERS, shuffle=False, collate_fn=lambda s: s)
crops = np.zeros((len(faces), 112, 112, 3), np.uint8)
detected = np.zeros(len(faces), bool)
readable = np.zeros(len(faces), bool)
for i, (img, ok) in enumerate(loader):
    readable[i] = ok
    if ok:
        crops[i], detected[i] = align_face(app.det_model, img)
    if i % 5000 == 0:
        print(f"  căn mặt: {i}/{len(faces)} [{time.time() - T0:.0f} s]", flush=True)
faces["readable"], faces["detected"] = readable, detected
print(f"  thấy mặt {100 * detected.mean():.1f} %, không đọc được {int((~readable).sum())} ảnh", flush=True)
print("  tỉ lệ thấy mặt theo nguồn:", faces.groupby(["split", "source"])["detected"].mean().round(3).to_dict())


def save_face(name, matrix):
    matrix = matrix.astype(np.float32)
    matrix[~readable] = np.nan
    folder = OUT / f"face_{name}"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"face_{name}.npy", matrix)
    faces[["relpath", "split", "source", "person", "detected"]].to_csv(folder / "faces_index.csv", index=False)
    print(f"  {name}: {matrix.shape} -> {folder}", flush=True)

# %% [markdown]
# ## Cell 3. ArcFace R100
#
# Mô hình nhận dạng của gói `buffalo_l` (ResNet-100 học trên WebFace600K bằng mất mát ArcFace) nhận ảnh đã căn theo thứ tự kênh BGR, tự chuẩn hoá và cho vectơ 512 chiều. Ta chạy theo lô 64 ảnh; kết quả không phụ thuộc lô vì mô hình ONNX ở chế độ suy luận.

# %%
print("[cell] 3. ArcFace R100 (buffalo_l)", flush=True)
emb = [arcface.get_feat(list(crops[lo:lo + 64])) for lo in range(0, len(crops), 64)]
save_face("arcface", np.concatenate(emb).reshape(len(crops), -1))
del emb

# %% [markdown]
# ## Cell 4. AdaFace IR-101
#
# Bản phát hành CVLFace của AdaFace IR-101 (học trên WebFace12M) dựng bằng chính hàm `get_model` của kho trên Hugging Face, như `kaggle/flag_models.py`. Ảnh đã căn đổi sang RGB và đưa về [−1, 1]; mạng giữ độ chính xác 32 bit.

# %%
print("[cell] 4. AdaFace IR-101 (CVLFace)", flush=True)
import yaml
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

path = snapshot_download(ADAFACE_ID, cache_dir=str(CACHE / "hf"))
cwd = os.getcwd()
os.chdir(path)
sys.path.insert(0, path)     # bản phát hành import `models` và đọc cấu hình theo đường dẫn tương đối
try:
    from models import get_model
    adaface = get_model(OmegaConf.create(yaml.safe_load(open("pretrained_model/model.yaml"))))
    adaface.load_state_dict_from_path("pretrained_model/model.pt")
finally:
    os.chdir(cwd)
    sys.path.remove(path)
adaface = adaface.to(DEVICE).eval()

emb = []
with torch.no_grad():
    for lo in range(0, len(crops), 64):
        rgb = torch.from_numpy(crops[lo:lo + 64][..., ::-1].copy()).permute(0, 3, 1, 2).contiguous().float().div(255)
        out = adaface(((rgb - 0.5) / 0.5).to(DEVICE))
        out = out[0] if isinstance(out, (tuple, list)) else out
        emb.append(out.float().cpu().numpy())
save_face("adaface", np.concatenate(emb))
del emb, adaface, crops
torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 5. ECAPA của SpeechBrain: vectơ 192 chiều và tầng gộp 6 144 chiều
#
# Mô hình `speechbrain/spkrec-ecapa-voxceleb` (học trên VoxCeleb1 và 2) cho vectơ người nói 192 chiều. Một hook trên tầng gộp thống kê có chú ý (`asp`) lấy thêm đầu ra 6 144 chiều của tầng đó, như lớp `Ecapa` trong `kaggle/flag_extract.py`. Âm thanh đọc như notebook 02: một kênh, 16 kHz, file MAV-Celeb của train lấy 12 giây ở giữa, file ngắn hơn một giây được lặp cho đủ một giây. Mỗi file chạy riêng (độ dài tương đối 1.0), nên kết quả không phụ thuộc file khác.

# %%
print("[cell] 5. ECAPA SpeechBrain 192 + 6144", flush=True)
import torchaudio
for name, f in [("list_audio_backends", lambda: ["soundfile"]), ("get_audio_backend", lambda: "soundfile"),
                ("set_audio_backend", lambda *a, **k: None)]:
    if not hasattr(torchaudio, name):
        setattr(torchaudio, name, f)
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

ecapa = EncoderClassifier.from_hparams(source=ECAPA_ID, savedir=str(CACHE / "sb_ecapa"), run_opts={"device": str(DEVICE)},
                                       local_strategy=LocalStrategy.COPY)
ecapa.eval()
pooled = {}
ecapa.mods.embedding_model.asp.register_forward_hook(lambda module, inputs, output: pooled.__setitem__("x", output))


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
    if split == "train" and source in MAV_SOURCES:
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


e192 = np.full((len(voices), 192), np.nan, np.float32)
e6144 = np.full((len(voices), 6144), np.nan, np.float32)
loader = torch.utils.data.DataLoader(VoiceFiles(voices), batch_size=None, num_workers=NUM_WORKERS, shuffle=False,
                                     collate_fn=lambda s: s)
with torch.no_grad():
    for i, wave in enumerate(loader):
        if wave is not None:
            x = torch.from_numpy(wave)[None].to(DEVICE)
            rel = torch.ones(1, device=DEVICE)
            feats = ecapa.mods.mean_var_norm(ecapa.mods.compute_features(x), rel)
            e192[i] = ecapa.mods.embedding_model(feats, rel).squeeze().float().cpu().numpy()
            e6144[i] = pooled["x"].squeeze().float().cpu().numpy()
        if i % 5000 == 0:
            print(f"  ecapa: {i}/{len(voices)} [{time.time() - T0:.0f} s]", flush=True)
for name, matrix in (("ecapa_sb192", e192), ("ecapa_sb6144", e6144)):
    folder = OUT / f"voice_{name}"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"voice_{name}.npy", matrix)
    voices[["relpath", "split", "source", "person"]].to_csv(folder / "voices_index.csv", index=False)
    print(f"  {name}: {matrix.shape}, {int((~np.isfinite(matrix).all(1)).sum())} file hỏng -> {folder}", flush=True)

json.dump({"n_faces": int(len(faces)), "n_voices": int(len(voices)), "face_detected": float(detected.mean()),
           "providers": providers, "smoke": SMOKE, "seconds": round(time.time() - T0)},
          open(OUT / "manifest_06.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("xong:", sorted(p.name for p in OUT.iterdir()), flush=True)
