# %% [markdown]
# # Dòng 3. ImageBind (zero-shot)
#
# ImageBind (Girdhar và cộng sự, CVPR 2023) học một không gian chung cho sáu phương thức, trong đó có ảnh và âm thanh, bằng cách căn mỗi phương thức với ảnh. Mô hình chưa từng học nhận người, nên dòng này đo xem không gian chung đó, dùng nguyên trạng, nối được mặt với giọng tới đâu.
#
# Không có bước học nào. Điểm của một cặp là cosine giữa vectơ ảnh mặt (nhánh VISION) và vectơ giọng (nhánh AUDIO) của ImageBind-Huge. Ảnh dùng tiền xử lý chuẩn của ImageBind (224 × 224, nội suy bicubic, cắt giữa). Giọng dùng bộ nạp âm thanh chuẩn: ba đoạn 2 giây đặt đều từ đầu tới cuối file, mỗi đoạn thành fbank 128 × 204, rồi lấy trung bình vectơ của ba đoạn. Hai vectơ này do notebook đặc trưng tính sẵn.
#
# Cần gắn dataset `ngnnguynchn/flag2027-1354-traindev-p` và output của notebook đặc trưng (`face_imagebind.npy`, `voice_imagebind.npy`). Chạy trên CPU khoảng 1 phút. Kết quả là `scores_row3_ib.csv` và `results_row3_ib.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Notebook dùng lại các hàm tìm đường dẫn của dòng 1. Không có seed vì không có gì để học.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, tìm dữ liệu", flush=True)
print("[boot] dòng 3: ImageBind zero-shot", flush=True)

import os, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

# ---------------- Cấu hình ----------------
ROW = "row3_ib"
FACE_FEATURE, VOICE_FEATURE = "imagebind", "imagebind"
N_BOOTSTRAP = 1000
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử nhanh để kiểm code: ít vòng bootstrap
if SMOKE:
    N_BOOTSTRAP = 20

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_" + ROW)
OUT.mkdir(parents=True, exist_ok=True)
SOURCE_NAME = {"v4": "btc_v4", "mav_v1": "mavceleb_v1", "mav_v2": "mavceleb_v2"}


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]


def find_base(split):
    # Trả về thư mục B sao cho B/<split>/split_tables tồn tại (split là "train" hoặc "dev").
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


def find_file(name):
    # Tìm một file đặc trưng theo tên trong các dataset / output đã gắn.
    roots = [r for r in (os.environ.get("FEATURE_ROOT", ""),) if r] + search_roots()
    for root in roots:
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"không thấy {name}: hãy gắn output của notebook đặc trưng")


DEV_BASE = find_base("dev")
print("dev:", DEV_BASE / "dev")

# %% [markdown]
# ## Cell 2. Đọc cặp thử và đặc trưng ImageBind
#
# Cặp thử dev lấy từ `dev/split_tables/trials.csv`, đổi đường dẫn sang đường dẫn trong dataset như dòng 1. Mỗi file đặc trưng đi kèm một file chỉ mục cùng thư mục, cho biết dòng nào của ma trận ứng với file media nào.

# %%
print("[cell] 2. đọc cặp thử dev và đặc trưng ImageBind", flush=True)


def dataset_path(split_relpath, split):
    # "v4/faces/English/id001/00001.jpg" -> "train/btc_v4/faces/English/id001/00001.jpg"
    source, rest = split_relpath.split("/", 1)
    return f"{split}/{SOURCE_NAME[source]}/{rest}"


def load_feature(kind, name):
    # kind = "face" hoặc "voice"; trả về ma trận đặc trưng và từ điển đường dẫn -> số dòng.
    matrix_path = find_file(f"{kind}_{name}.npy")
    index = pd.read_csv(matrix_path.parent / f"{kind}s_index.csv")
    matrix = np.load(matrix_path).astype("float32")
    assert len(matrix) == len(index), f"{matrix_path.name}: số dòng khác file chỉ mục"
    return matrix, dict(zip(index["relpath"], range(len(index))))


trials = pd.read_csv(DEV_BASE / "dev/split_tables/trials.csv")
trials["face_path"] = [dataset_path(p, "dev") for p in trials["face"]]
trials["voice_path"] = [dataset_path(p, "dev") for p in trials["voice"]]
face_feat, face_row = load_feature("face", FACE_FEATURE)
voice_feat, voice_row = load_feature("voice", VOICE_FEATURE)
print("đặc trưng: mặt", face_feat.shape, "| giọng", voice_feat.shape)
print("cặp thử dev:", len(trials))

# %% [markdown]
# ## Cell 3. Chấm điểm và bảng EER
#
# Hai vectơ được chuẩn hoá về độ dài 1, nên tích vô hướng của chúng là cosine. Bảng EER, cách gộp ô và khoảng tin cậy bootstrap theo người mặt giống hệt dòng 1; vì chỉ có một lượt chấm nên bảng chỉ có một dòng.

# %%
print("[cell] 3. cosine ImageBind, bảng EER, lưu kết quả", flush=True)


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    # EER (%): điểm trên đường ROC nơi tỉ lệ nhận nhầm = tỉ lệ từ chối nhầm.
    false_accept, true_accept, _ = roc_curve(labels, scores)
    false_reject = 1 - true_accept
    i = np.argmin(np.abs(false_reject - false_accept))
    return 100 * (false_accept[i] + false_reject[i]) / 2

COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}


def eer_table(table, score_column):
    # EER của bốn cột và VAL4 cho một cột điểm.
    row = {}
    for name, (protocol, cells) in COLUMNS.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    row["VAL4"] = np.mean([row[c] for c in COLUMNS])
    return row


def bootstrap_ci(table, score_column, n, seed=0):
    # Khoảng tin cậy 95 % của bốn cột và VAL4, rút lại người mặt có hoàn lại.
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    samples = []
    for _ in range(n):
        sample = pd.concat([by_person[p] for p in rng.choice(people, len(people))])
        samples.append(eer_table(sample, score_column))
    samples = pd.DataFrame(samples)
    return {c: (float(samples[c].quantile(0.025)), float(samples[c].quantile(0.975))) for c in samples.columns}


face = face_feat[[face_row[p] for p in trials["face_path"]]]
voice = voice_feat[[voice_row[p] for p in trials["voice_path"]]]
face = face / np.linalg.norm(face, axis=1, keepdims=True)
voice = voice / np.linalg.norm(voice, axis=1, keepdims=True)
scores = trials[["key", "cell", "protocol", "label", "face_person"]].copy()
scores["score"] = (face * voice).sum(axis=1)

table = pd.DataFrame({"zero-shot": eer_table(scores, "score")}).T
ci = bootstrap_ci(scores, "score", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4: {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")
scores.to_csv(OUT / f"scores_{ROW}.csv", index=False)
json.dump({"row": ROW, "table": table.round(4).to_dict(orient="index"), "ci95": ci},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
