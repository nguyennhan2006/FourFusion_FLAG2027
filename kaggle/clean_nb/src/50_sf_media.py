# %% [markdown]
# # 50. EXTSF-01: media và cặp thử SpeakingFaces
#
# Notebook này chuẩn bị tập kiểm ngoài của `Experiment/EXTSF-01/README.md` (ghi luật 29/11). SpeakingFaces (HF `issai/Speaking_Faces`, CC BY 4.0) có 140 người đọc câu lệnh tiếng Anh trong phòng lab, hai phiên cách nhau ít nhất hai tuần. Không mô hình nào của dự án từng thấy những người này; ở đây chỉ dùng để chấm.
#
# Với mỗi câu lệnh, notebook lấy khung RGB giữa câu, cắt mặt bằng YuNet theo khung FLAG (như FLAG_69) và lưu PNG; lấy wav `mic1_audio_cmd_trim` và đổi về 16 kHz mono. Sau đó dựng `MANIFEST_sf.csv` và `oof_trials_sf.csv` theo đúng khuôn dataset Hindi (`Experiment/ABL-01/make_hindi.py`).
#
# Cần Internet. Không cần GPU. Token HF (`HF_TOKEN`, qua `kapi.py push --secret`) chỉ để tránh giới hạn tần suất; repo không gated. Đặt `SMOKE=1` để chạy thử trên 4 người.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Cấu hình được cố định trước khi có điểm: khung FLAG, ngưỡng mặt 64 px, giọng ít nhất 1 giây, 5 fold theo người phân tầng theo giới, 1 500 cặp cho mỗi fold × protocol × nhãn, hạt giống cặp thử 0.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, danh sách người", flush=True)
print("[boot] 50: EXTSF-01, media và cặp thử SpeakingFaces", flush=True)

import os, io, re, json, math, time, zipfile, hashlib, threading, shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import requests, cv2
import soundfile as sf
from PIL import Image
from scipy.signal import resample_poly
from huggingface_hub import HfFileSystem

T0 = time.time()
SMOKE = os.environ.get("SMOKE", "0") == "1"
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_50")
STAGE = Path("/tmp/sf_stage") if Path("/kaggle/working").exists() else WORK / "stage"
for d in (WORK, STAGE):
    d.mkdir(parents=True, exist_ok=True)

# ---------------- Cấu hình ----------------
SF_REV = "eb2f82264d967f761981a683ecae6992a930dfa2"          # ghim 2/11 (SPKF-01)
SF_ROOT = f"datasets/issai/Speaking_Faces@{SF_REV}"
TARGET_SR, MIN_BOX, MIN_VSEC = 16000, 64, 1.0
FLAG_FRAME = dict(h=0.698, cx=0.501, cy=0.378)               # khung mặt của ảnh FLAG v4 train (DCUR-01)
THREADS = int(os.environ.get("THREADS", "8"))
N_FOLDS, PER_CELL, TRIAL_SEED = 5, 1500, 0
SMOKE_SUBS, SMOKE_CMDS = 4, 6
if SMOKE:
    PER_CELL, N_FOLDS = 20, 2

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("không có HF_TOKEN:", type(e).__name__, flush=True)
FS = HfFileSystem(token=HF_TOKEN or None)
with FS.open(f"{SF_ROOT}/metadata/subjects.csv", "rb") as fh:
    META = pd.read_csv(fh)
GENDER = {int(s): str(g).lower() for s, g in zip(META["Sub_ID"], META["Gender"])}
SUBS = sorted(int(Path(p).name.split("_")[1]) for p in FS.ls(f"{SF_ROOT}/image_audio", detail=False) if p.endswith("_ia.zip"))
if SMOKE:
    SUBS = SUBS[:SMOKE_SUBS]

YUNET = Path("/tmp/face_detection_yunet_2023mar.onnx")
if not YUNET.exists():
    YUNET.write_bytes(requests.get("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
                                   "face_detection_yunet_2023mar.onnx", timeout=120).content)
assert YUNET.stat().st_size > 100_000, "tải YuNet lỗi"
print(f"người trên HF: {len(SUBS)} | metadata {len(META)} dòng, giới {pd.Series(GENDER).value_counts().to_dict()} | "
      f"cv2 {cv2.__version__} | token HF: {'có' if HF_TOKEN else 'không'} | SMOKE={SMOKE}", flush=True)

# %% [markdown]
# ## Cell 2. Cắt mặt, đo chất lượng, đọc một người
#
# Mỗi người nằm trong một file zip 4–8 GB trên HF; notebook chỉ đọc đúng các thành viên cần (đọc theo đoạn), không tải cả file. Tên thành viên có dạng `<người>_<phiên>_2_<vị trí>_<câu>[_<khung>]_<…>`. Mặt được chọn là mặt YuNet gần tâm ảnh nhất, cắt vuông theo tỉ lệ của ảnh mặt FLAG rồi đưa về 224 × 224.

# %%
print("[cell] 2. hàm cắt mặt, đo chất lượng, đọc một người", flush=True)

PAT = re.compile(r"(\d+)_(\d)_2_(\d)_(\d+)(?:_(\d+))?_(\d)\.(wav|png)$")
_DT = threading.local()


def detector():
    if not hasattr(_DT, "d"):
        _DT.d = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 5000)
    return _DT.d


def pick_face(rgb):
    H, W = rgb.shape[:2]
    d = detector()
    d.setInputSize((W, H))
    _, faces = d.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if faces is None or not len(faces):
        return None, float("inf")
    c = faces[:, :2] + faces[:, 2:4] / 2
    dist = np.hypot(c[:, 0] - W / 2, c[:, 1] - H / 2) / max(W, H)
    i = int(np.argmin(dist))
    f = faces[i]
    return (float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])), float(dist[i])


def flag_crop(rgb, box):
    H, W = rgb.shape[:2]
    x, y, w, h = box[:4]
    S = h / FLAG_FRAME["h"]
    x0, y0 = int(round(x + w / 2 - FLAG_FRAME["cx"] * S)), int(round(y + h / 2 - FLAG_FRAME["cy"] * S))
    s = max(1, int(round(S)))
    canvas = np.zeros((s, s, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + s), min(H, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    inside = (sx1 - sx0) * (sy1 - sy0) / float(s * s)
    return Image.fromarray(canvas).resize((224, 224), Image.BICUBIC), inside


def sharpness(im):
    g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g[40:200, 40:184], cv2.CV_64F).var())


def audio_quality(w):
    n = len(w) // 160
    e = np.maximum(10 * np.log10(np.square(w[:n * 160].reshape(n, 160)).mean(1) + 1e-10), -70.0)
    p10, p95 = np.percentile(e, [10, 95]) if n else (np.nan, np.nan)
    return dict(sec=round(len(w) / TARGET_SR, 3), rms_db=float(10 * np.log10(np.mean(w ** 2) + 1e-10)), snr_proxy=float(p95 - p10))


def subject_job(sub):
    z = zipfile.ZipFile(FS.open(f"{SF_ROOT}/image_audio/sub_{sub}_ia.zip", "rb", block_size=1 << 20))
    wav, rgb = {}, {}
    for i in z.infolist():
        m = PAT.search(i.filename)
        if not m:
            continue
        _, t, p, c, fr, _, _ = m.groups()
        folder, key = i.filename.split("/")[-2], (int(t), int(p), int(c))
        if folder == "mic1_audio_cmd_trim":
            wav[key] = i.filename
        elif folder == "rgb_image_cmd":
            rgb.setdefault(key, []).append((int(fr), i.filename))
    keys = sorted(wav)
    if SMOKE:                              # chạy thử: vài câu của mỗi phiên, để có người đủ hai phiên
        keys = [k for k in keys if k[0] == 1][:SMOKE_CMDS // 2] + [k for k in keys if k[0] == 2][:SMOKE_CMDS // 2]
    rows = []
    for t, p, c in keys:
        video = f"sf{sub:03d}_s{t}"
        stem = f"{p}_{c:03d}"
        base = dict(sub=sub, session=t, pos=p, cmd=c)
        x, sr = sf.read(io.BytesIO(z.read(wav[(t, p, c)])), dtype="float32", always_2d=True)
        g = math.gcd(TARGET_SR, sr)
        w = np.ascontiguousarray(resample_poly(x.mean(1), TARGET_SR // g, sr // g).astype(np.float32))
        q = audio_quality(w)
        if q["sec"] >= MIN_VSEC:
            rel = f"sf/speakingfaces/voices/sf{sub:03d}/{video}/{stem}.wav"
            (STAGE / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(STAGE / rel, np.clip(w, -1, 1), TARGET_SR, subtype="PCM_16")
            rows.append({**base, "kind": "voice", "relpath": rel, **q})
        frames = sorted(rgb.get((t, p, c), []))
        if not frames:
            continue
        frame, name = frames[len(frames) // 2]
        im0 = cv2.cvtColor(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        box, dist = pick_face(im0)
        if box is None or box[3] < MIN_BOX:
            continue
        im, inside = flag_crop(im0, box)
        rel = f"sf/speakingfaces/faces/sf{sub:03d}/{video}/{stem}.png"
        (STAGE / rel).parent.mkdir(parents=True, exist_ok=True)
        im.save(STAGE / rel)
        rows.append({**base, "kind": "face", "relpath": rel, "frame": frame, "box_h": box[3], "score": box[4],
                     "hint_dist": dist, "inside": inside, "sharp": sharpness(im)})
    return sub, rows, len(keys)


def subject_job_retry(sub):
    for k in range(5):                     # HF giới hạn tần suất (429) khi đọc theo đoạn: chờ thêm một phút mỗi lần
        try:
            return subject_job(sub)
        except Exception as e:
            print(f"!! người {sub} lần {k + 1}: {type(e).__name__} {str(e)[:200]}", flush=True)
            time.sleep(60 * (k + 1))
    return sub, [], -1

# %% [markdown]
# ## Cell 3. Đọc mọi người
#
# Tám luồng đọc song song. Mỗi người xong thì in một dòng tiến độ; người đọc lỗi sau năm lần thử được ghi lại và bỏ qua.

# %%
print("[cell] 3. đọc mọi người (song song)", flush=True)

ROWS, FAILED = [], []
with ThreadPoolExecutor(THREADS) as pool:
    futures = [pool.submit(subject_job_retry, s) for s in SUBS]
    for k, fut in enumerate(as_completed(futures), 1):
        sub, rows, n_cmd = fut.result()
        if n_cmd < 0:
            FAILED.append(sub)
        ROWS += rows
        nf, nv = sum(r["kind"] == "face" for r in rows), sum(r["kind"] == "voice" for r in rows)
        print(f"  [{k}/{len(SUBS)}] người {sub}: {n_cmd} câu, {nf} mặt, {nv} giọng ({(time.time() - T0) / 60:.1f} phút)", flush=True)
Q = pd.DataFrame(ROWS)
print(f"xong: {len(Q)} file, người lỗi {FAILED}", flush=True)

# %% [markdown]
# ## Cell 4. Bảng mục
#
# `MANIFEST_sf.csv` có cùng cột với `MANIFEST_hi.csv`: split `sf`, nguồn `speakingfaces`, người `sf<số>`, cùng số byte và sha256 của từng file để kiểm lại về sau.

# %%
print("[cell] 4. bảng mục MANIFEST_sf.csv", flush=True)


def digest(rel):
    b = (STAGE / rel).read_bytes()
    return len(b), hashlib.sha256(b).hexdigest()


Q["person"] = [f"sf{s:03d}" for s in Q["sub"]]
Q["bytes"], Q["sha256"] = zip(*[digest(r) for r in Q["relpath"]])
manifest = Q.assign(split="sf", source="speakingfaces")[["split", "source", "kind", "relpath", "person", "bytes", "sha256"]]
manifest.to_csv(WORK / "MANIFEST_sf.csv", index=False)
Q.to_csv(WORK / "sf_quality.csv", index=False)
both = Q.groupby(["person", "kind"])["session"].nunique().unstack(fill_value=0)
eligible = sorted(both.index[(both.get("face", 0) == 2) & (both.get("voice", 0) == 2)])
print(f"mặt {int((Q['kind'] == 'face').sum())}, giọng {int((Q['kind'] == 'voice').sum())}; "
      f"người có mặt và giọng ở cả hai phiên: {len(eligible)}/{Q['person'].nunique()}", flush=True)

# %% [markdown]
# ## Cell 5. Fold và cặp thử
#
# Người đủ điều kiện (có mặt và giọng ở cả hai phiên) được chia 5 fold, phân tầng theo giới. Trong mỗi fold, mỗi protocol, mỗi nhãn lấy 1 500 cặp. Cặp dương ghép giọng của một người với mặt của chính người đó ở phiên kia (khác ngày). Cặp âm lấy mặt của người khác trong cùng fold; ở ô g người đó phải cùng giới. Fold chỉ quyết định mô hình fold nào chấm cặp; không mô hình nào thấy người SpeakingFaces.

# %%
print("[cell] 5. fold và cặp thử oof_trials_sf.csv", flush=True)

rng = np.random.default_rng(TRIAL_SEED)
gender_of = {p: GENDER[int(p[2:])] for p in eligible}
fold_of = {}
for g in sorted(set(gender_of.values())):
    people = [p for p in eligible if gender_of[p] == g]
    people = [people[i] for i in rng.permutation(len(people))]
    for i, p in enumerate(people):
        fold_of[p] = i % N_FOLDS + 1
faces = Q[(Q["kind"] == "face") & Q["person"].isin(eligible)]
voices = Q[(Q["kind"] == "voice") & Q["person"].isin(eligible)]
faces_of, voices_of = dict(tuple(faces.groupby("person"))), dict(tuple(voices.groupby("person")))
trials = []
for fold in range(1, N_FOLDS + 1):
    people = sorted(p for p in eligible if fold_of[p] == fold)
    for protocol in ("ng", "g"):
        for label in (1, 0):
            for _ in range(PER_CELL):
                a = people[rng.integers(len(people))]
                v = voices_of[a].iloc[rng.integers(len(voices_of[a]))]
                if label == 1:
                    pool = faces_of[a][faces_of[a]["session"] != v["session"]]
                    b = a
                else:
                    cand = [p for p in people if p != a and (protocol == "ng" or gender_of[p] == gender_of[a])]
                    if not cand:                   # chỉ xảy ra khi chạy thử với vài người
                        continue
                    b = cand[rng.integers(len(cand))]
                    pool = faces_of[b]
                f = pool.iloc[rng.integers(len(pool))]
                trials.append(dict(fold=fold, cell="sf_en", protocol=protocol, label=label, face=f["relpath"], voice=v["relpath"],
                                   face_person=b, voice_person=a, same_gender=int(gender_of[a] == gender_of[b])))
T = pd.DataFrame(trials)
T.insert(0, "key", [f"sf{i:06d}" for i in range(len(T))])
T.to_csv(WORK / "oof_trials_sf.csv", index=False)
pos = T[T["label"] == 1]
print(T.groupby(["protocol", "label"]).size().to_dict(), flush=True)
print(f"fold × giới: {pd.crosstab(pd.Series(fold_of), pd.Series(gender_of)).to_dict()}", flush=True)
print(f"cặp dương khác phiên: {(pos['face'].str.split('/').str[4] != pos['voice'].str.split('/').str[4]).mean():.3f}; "
      f"ô g cùng giới: {T.loc[T['protocol'] == 'g', 'same_gender'].mean():.3f}; "
      f"ô ng âm cùng giới: {T.loc[(T['protocol'] == 'ng') & (T['label'] == 0), 'same_gender'].mean():.3f}", flush=True)

# %% [markdown]
# ## Cell 6. Đóng gói
#
# Media được nén vào `sf.zip` (không nén lại vì PNG và wav đã gọn), giữ nguyên đường dẫn `sf/speakingfaces/…` như trong bảng mục. Kèm tóm tắt các kiểm của README §7 (K3 phần phủ) và một README ngắn cho dataset.

# %%
print("[cell] 6. đóng gói sf.zip và tóm tắt", flush=True)

with zipfile.ZipFile(WORK / "sf.zip", "w", zipfile.ZIP_STORED) as zf:
    for rel in manifest["relpath"]:
        zf.write(STAGE / rel, rel)
    zf.writestr("sf/split_tables/manifest.csv", manifest.to_csv(index=False))   # notebook 02 / 03 tìm thư mục media qua <top>/split_tables
shutil.rmtree(STAGE, ignore_errors=True)
summary = dict(source=SF_ROOT, smoke=SMOKE, subjects_on_hf=len(SUBS), failed=FAILED, n_faces=int((Q["kind"] == "face").sum()),
               n_voices=int((Q["kind"] == "voice").sum()), eligible=len(eligible), n_trials=len(T),
               k3_people_ge_120=len(eligible) >= 120,
               voice_sec_median=float(Q.loc[Q["kind"] == "voice", "sec"].median()),
               face_box_median=float(Q.loc[Q["kind"] == "face", "box_h"].median()),
               face_inside_median=float(Q.loc[Q["kind"] == "face", "inside"].median()),
               minutes=round((time.time() - T0) / 60, 1))
json.dump(summary, open(WORK / "sf_summary.json", "w"), indent=1)
(WORK / "README.md").write_text(
    "# flag2027-r01-sf-p (EXTSF-01)\n\nSpeakingFaces (Abdrakhmanova et al., Sensors 2021; HF issai/Speaking_Faces @ "
    f"{SF_REV[:7]}, CC BY 4.0): one face crop (PNG, FLAG framing) and one 16 kHz voice per command, 140 subjects, two sessions.\n"
    "Used ONLY to score an external test cell (sf_en). No model or fuser learns from these files.\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False), flush=True)
print(f"sf.zip: {(WORK / 'sf.zip').stat().st_size / 1e9:.2f} GB; tổng {(time.time() - T0) / 60:.1f} phút", flush=True)
