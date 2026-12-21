# %% [markdown]
# # 55. EXTV3-01: media của MAV-Celeb v3 (English + German)
#
# Notebook này chuẩn bị tập kiểm ngoài thứ hai của `Experiment/EXTV3-01/README.md` (ghi luật 12/12). MAV-Celeb v3, phần `v3_train` của bản phát hành (Google Drive, khoảng 1,7 GB): 50 người nổi tiếng, phỏng vấn YouTube bằng tiếng Anh và tiếng Đức. Không mô hình nào của dự án học trên những người này; ở đây chỉ dùng để chấm. Bản phát hành không có tiếng Bengali.
#
# Bản phát hành đã có sẵn ảnh mặt cắt theo từng video, cùng kiểu với MAV-Celeb v1 / v2. Vì vậy mặt được lấy giống hệt cách bảng mục chính lấy mặt MAV v1 / v2 (lọc F2 của REPRO-01): tám khung cách đều mỗi video (`np.linspace` trên danh sách khung đã xếp), giữ nguyên byte JPEG. Giọng được đổi về 16 kHz mono và cắt 12 giây ở giữa nếu dài hơn, đúng cửa sổ mà các notebook trích áp cho giọng MAV của ô OOF (`MAV_TRAIN_WINDOW_SEC`).
#
# Cặp thử chưa dựng ở đây: chúng cần giới và kết quả kiểm trùng người, hai thứ chỉ có sau khi trích đặc trưng mặt (README §2–§4). Cần Internet, không cần GPU. Đặt `SMOKE=1` để chạy thử trên 3 người.

# %% [markdown]
# ## Cell 1. Chuẩn bị và tải bản phát hành
#
# Tải zip `v3_train` từ Google Drive (id cố định trong `kaggle/flag_extract.py`), kiểm đó là zip thật, rồi liệt kê thành viên. Bản phát hành không có file metadata (không có bảng giới), nên giới sẽ lấy theo ước lượng giới mặt (README §2).

# %%
print("[cell] 1. chuẩn bị, tải zip v3_train", flush=True)
print("[boot] 55: EXTV3-01, media MAV-Celeb v3", flush=True)

import os, io, json, time, zipfile, hashlib, shutil, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

T0 = time.time()
SMOKE = os.environ.get("SMOKE", "0") == "1"
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_55")
STAGE = Path("/tmp/v3_stage") if Path("/kaggle/working").exists() else WORK / "stage"
ZIP = Path("/tmp/mavceleb_v3_train.zip") if Path("/kaggle/working").exists() else WORK / "mavceleb_v3_train.zip"
for d in (WORK, STAGE):
    d.mkdir(parents=True, exist_ok=True)

# ---------------- Cấu hình (cố định trước khi có điểm) ----------------
DRIVE_ID = "1ZH3JVBEMtEmfKc24EZ7R1ZWXf4hZIkgq"          # v3_train, kaggle/flag_extract.py EXT_SOURCES
URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"
FRAMES_PER_VIDEO = 8                                     # như khung MAV v1 / v2 của bảng mục chính (flag2027-ext-meta)
TARGET_SR, WINDOW_SEC = 16000, 12                        # MAV_TRAIN_WINDOW_SEC của notebook 02 / 03 / 05
SMOKE_IDS = 3

for attempt in range(3):
    subprocess.run(["curl", "-sSL", "--retry", "5", "-o", str(ZIP), URL], check=False)
    try:
        Z = zipfile.ZipFile(ZIP)
        break
    except zipfile.BadZipFile:
        print(f"lần {attempt + 1}: chưa phải zip: {open(ZIP, 'rb').read(200)!r}", flush=True)
        time.sleep(30)
else:
    raise RuntimeError("không tải được v3_train (hạn mức Drive?)")
infos = [i for i in Z.infolist() if not i.is_dir()]
print(f"zip {ZIP.stat().st_size / 1e9:.2f} GB, {len(infos)} file ({(time.time() - T0) / 60:.1f} phút)", flush=True)
other = [i.filename for i in infos if not i.filename.lower().endswith((".jpg", ".wav"))]
print("file không phải media (metadata):", other[:20], flush=True)

# %% [markdown]
# ## Cell 2. Bảng file và EDA
#
# Đường dẫn có dạng `<faces|voices>/<người>/<English|German>/<video>/<file>`. In số người, số video và số file theo ngôn ngữ, số người có đủ hai ngôn ngữ.

# %%
print("[cell] 2. bảng file, EDA", flush=True)

rows = []
for i in infos:
    parts = i.filename.split("/")
    if len(parts) != 5 or parts[0] not in ("faces", "voices"):
        continue
    rows.append(dict(member=i.filename, kind="face" if parts[0] == "faces" else "voice", spk=parts[1], lang=parts[2],
                     video=parts[3], file=parts[4], zip_bytes=i.file_size))
L = pd.DataFrame(rows)
if SMOKE:
    L = L[L["spk"].isin(sorted(L["spk"].unique())[:SMOKE_IDS])].reset_index(drop=True)
eda = L.groupby(["kind", "lang"]).agg(persons=("spk", "nunique"), videos=("video", "nunique"), files=("member", "size"))
print(eda.to_string(), flush=True)
both = L.groupby("spk")["lang"].nunique()
print(f"người: {L['spk'].nunique()}; có đủ hai ngôn ngữ: {int((both == 2).sum())}", flush=True)

# %% [markdown]
# ## Cell 3. Chọn khung mặt và đổi giọng
#
# Mặt: với mỗi (người, ngôn ngữ, video), xếp tên khung rồi lấy tối đa tám khung tại `round(linspace(0, n − 1, 8))`, đúng quy tắc đã chọn khung MAV v1 / v2 của bảng mục chính (đã kiểm trên máy: quy tắc này cho lại đúng 2 791 khung của lượt trích v3 cũ). Giọng: mọi file; đổi về 16 kHz mono, cắt 12 giây ở giữa nếu dài hơn, ghi PCM 16 bit.

# %%
print("[cell] 3. chọn khung mặt, đổi giọng", flush=True)

F = L[L["kind"] == "face"].sort_values("member")
pick = []
for _, g in F.groupby(["spk", "lang", "video"], sort=True):
    names = sorted(g["member"])
    sel = np.unique(np.linspace(0, len(names) - 1, min(FRAMES_PER_VIDEO, len(names))).round().astype(int))
    pick += [names[j] for j in sel]
V = L[L["kind"] == "voice"].sort_values("member")
out_rows = []
for k, m in enumerate(pick):
    rel = f"v3/mavceleb_v3/{m}"
    (STAGE / rel).parent.mkdir(parents=True, exist_ok=True)
    (STAGE / rel).write_bytes(Z.read(m))
    out_rows.append(dict(member=m, relpath=rel, kind="face"))
print(f"mặt: {len(pick)} khung từ {F.groupby(['spk', 'lang', 'video']).ngroups} video ({(time.time() - T0) / 60:.1f} phút)", flush=True)
for k, m in enumerate(V["member"]):
    x, sr = sf.read(io.BytesIO(Z.read(m)), dtype="float32", always_2d=True)
    w = x.mean(1)
    if sr != TARGET_SR:
        g = int(np.gcd(TARGET_SR, sr))
        w = resample_poly(w, TARGET_SR // g, sr // g).astype(np.float32)
    sec_raw = len(w) / TARGET_SR
    keep = WINDOW_SEC * TARGET_SR
    if len(w) > keep:
        s0 = (len(w) - keep) // 2
        w = w[s0:s0 + keep]
    rel = f"v3/mavceleb_v3/{m}"
    (STAGE / rel).parent.mkdir(parents=True, exist_ok=True)
    sf.write(STAGE / rel, np.clip(w, -1, 1), TARGET_SR, subtype="PCM_16")
    out_rows.append(dict(member=m, relpath=rel, kind="voice", sr_raw=sr, sec_raw=round(sec_raw, 3),
                         sec=round(len(w) / TARGET_SR, 3), rms_db=float(10 * np.log10(np.mean(w ** 2) + 1e-10))))
    if (k + 1) % 500 == 0:
        print(f"  giọng {k + 1}/{len(V)} ({(time.time() - T0) / 60:.1f} phút)", flush=True)
Q = pd.DataFrame(out_rows).merge(L[["member", "spk", "lang", "video"]], on="member")
print(f"giọng: {int((Q['kind'] == 'voice').sum())} file; tần số gốc {Q['sr_raw'].dropna().astype(int).value_counts().to_dict()}; "
      f"giây gốc trung vị {Q['sec_raw'].median():.1f}, sau cắt trung vị {Q['sec'].median():.1f}", flush=True)

# %% [markdown]
# ## Cell 4. Bảng mục MANIFEST_v3.csv
#
# Cùng cột với `MANIFEST_sf.csv`: split `v3`, nguồn `mavceleb_v3`, người `v3|<id>` (như cách đặt tên người MAV v1 / v2), số byte và sha256 từng file. `v3_files.csv` giữ thêm ngôn ngữ, video, độ dài giọng cho EDA và cho bước dựng cặp thử.

# %%
print("[cell] 4. bảng mục MANIFEST_v3.csv", flush=True)


def digest(rel):
    b = (STAGE / rel).read_bytes()
    return len(b), hashlib.sha256(b).hexdigest()


Q["person"] = "v3|" + Q["spk"]
Q["bytes"], Q["sha256"] = zip(*[digest(r) for r in Q["relpath"]])
Q = Q.sort_values(["kind", "relpath"]).reset_index(drop=True)
manifest = Q.assign(split="v3", source="mavceleb_v3")[["split", "source", "kind", "relpath", "person", "bytes", "sha256"]]
manifest.to_csv(WORK / "MANIFEST_v3.csv", index=False)
Q.drop(columns=["member"]).to_csv(WORK / "v3_files.csv", index=False)
eda2 = Q.groupby(["kind", "lang"]).agg(persons=("spk", "nunique"), videos=("video", "nunique"), files=("relpath", "size"))
print(eda2.to_string(), flush=True)

# %% [markdown]
# ## Cell 5. Đóng gói
#
# Media nén (không nén lại) vào `v3.zip`, giữ đường dẫn `v3/mavceleb_v3/…` như trong bảng mục, kèm `v3/split_tables/manifest.csv` để notebook 01–05 tìm thư mục media.

# %%
print("[cell] 5. đóng gói v3.zip và tóm tắt", flush=True)

with zipfile.ZipFile(WORK / "v3.zip", "w", zipfile.ZIP_STORED) as zf:
    for rel in manifest["relpath"]:
        zf.write(STAGE / rel, rel)
    zf.writestr("v3/split_tables/manifest.csv", manifest.to_csv(index=False))
shutil.rmtree(STAGE, ignore_errors=True)
ZIP.unlink(missing_ok=True)
summary = dict(drive_id=DRIVE_ID, smoke=SMOKE, zip_members=len(infos), metadata_files=other,
               persons=int(Q["spk"].nunique()), persons_both_languages=int((Q.groupby("spk")["lang"].nunique() == 2).sum()),
               eda={f"{k}/{l}": v for (k, l), v in eda2["files"].items()},
               videos={f"{k}/{l}": v for (k, l), v in eda2["videos"].items()},
               n_faces=int((Q["kind"] == "face").sum()), n_voices=int((Q["kind"] == "voice").sum()),
               voice_sec_raw_median=float(Q["sec_raw"].median()), voice_sec_median=float(Q["sec"].median()),
               minutes=round((time.time() - T0) / 60, 1))
json.dump(summary, open(WORK / "v3_summary.json", "w"), indent=1, default=int)
(WORK / "README.md").write_text(
    "# flag2027-r01-v3-p (EXTV3-01)\n\nMAV-Celeb v3, part v3_train of the <account> (English + German YouTube interviews, 50 ids).\n"
    "Faces: 8 evenly spaced <account> face crops per video (JPEG bytes unchanged); voices: 16 kHz mono, centre 12 s.\n"
    "Used ONLY to score an external test (cells v3_en, v3_de). No model or fuser learns from these files. Private.\n",
    encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, default=int), flush=True)
print(f"v3.zip: {(WORK / 'v3.zip').stat().st_size / 1e9:.2f} GB; tổng {(time.time() - T0) / 60:.1f} phút", flush=True)
