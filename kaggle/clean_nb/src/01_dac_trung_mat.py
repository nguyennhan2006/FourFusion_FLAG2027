# %% [markdown]
# # 01. Đặc trưng mặt
#
# Notebook này chạy năm encoder mặt đông cứng trên mọi ảnh mặt của dataset REPRO-01 và lưu một ma trận đặc trưng cho mỗi encoder. Các notebook học về sau chỉ đọc những ma trận này, nên ảnh chỉ phải giải mã một lần.
#
# Năm encoder là VGG-Face (lớp fc7, đặc trưng của Ban tổ chức), ImageBind-huge nhánh ảnh, CLIP ViT-L/14, FaRL ViT-B/16 bản ep16 và bộ ước tuổi ViT của nateraw. Ô cuối dùng đặc trưng ImageBind để học một bộ đoán giới từ người train có nhãn, rồi gán giới cho người VoxCeleb2 và VoxBlink, vốn không có nhãn trong dataset.
#
# Cần gắn dataset `<owner>/flag2027-1354-traindev-p` và bật Internet để tải trọng số. Trên một GPU T4, cả notebook mất khoảng 3 giờ. Mỗi encoder ghi vào một thư mục con `face_<tên>/` gồm `face_<tên>.npy` và `faces_index.csv`, dòng thứ *i* của ma trận ứng với dòng thứ *i* của file chỉ mục.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Biến môi trường `ENCODERS` (các tên cách nhau bằng dấu phẩy) cho phép mỗi notebook Kaggle chỉ chạy một encoder, nhờ vậy năm encoder chạy song song trên nhiều tài khoản. `SHARD` và `NSHARD` chia danh sách ảnh thành nhiều phần cho encoder chậm; các phần được ghép lại theo `relpath` trước khi vào notebook sau. Encoder ImageBind không chia phần, vì ô cuối học bộ đoán giới trên toàn bộ ảnh có nhãn. Bảng `MANIFEST.csv` ở gốc dataset liệt kê mọi file kèm người và nguồn. Kaggle có thể giải nén `train.zip` và `dev.zip` vào hai thư mục khác nhau, nên `media_path` ghép đường dẫn tương đối với đúng gốc của từng phần.
#
# Mỗi encoder chỉ chạy trên các nguồn nó thật sự cần. Bộ ước tuổi chỉ dùng cho người có nhãn (bản 4 và MAV-Celeb). Bốn encoder còn lại chạy trên mọi ảnh: các đầu học lớn cần cả người VoxCeleb2 và VoxBlink, và VGG-Face cũng vậy vì dòng 1–2 của bảng học trên cùng tập train như mọi dòng khác.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, danh sách ảnh", flush=True)
print("[boot] 01: đặc trưng mặt", flush=True)

import os, glob, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

# ---------------- Cấu hình ----------------
ENCODERS = os.environ.get("ENCODERS", "vggface,imagebind,clip,farl16,age").split(",")
SHARD = int(os.environ.get("SHARD", "0"))       # chia danh sách file thành NSHARD phần, lượt này chạy phần SHARD
NSHARD = int(os.environ.get("NSHARD", "1"))
LABELLED = ["btc_v4", "mavceleb_v1", "mavceleb_v2"]             # nguồn có nhãn người và giới
TEST_ONLY = ["speakingfaces", "mavceleb_v3"]   # nguồn chỉ có trong manifest phụ để chấm (EXTSF-01, EXTV3-01); manifest chính không có, lượt chính không đổi
SOURCES = {"vggface": None, "age": LABELLED + TEST_ONLY,
           "imagebind": None, "clip": None, "farl16": None}       # None = mọi nguồn
BATCH_SIZE = 64
NUM_WORKERS = 4
SMOKE = os.environ.get("SMOKE", "0") == "1"   # chạy thử: 40 ảnh mỗi nguồn
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_01")
CACHE = Path("/tmp/r01_cache") if Path("/kaggle/working").exists() else OUT / "cache"   # trọng số tải về nằm ngoài output
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# địa chỉ trọng số (bản cố định)
VGG_URL = "https://www.robots.ox.ac.uk/~albanie/models/pytorch-mcn/vgg_face_dag.pth"
IMAGEBIND_URL = ("https://huggingface.co/PKU-Alignment/AnyRewardModel/resolve/"
                 "40c7e2ade237848a194b2b77517da024c4ec8532/imagebind/imagebind_huge.pth")
CLIP_ID, CLIP_REV = "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"
FARL_URL = "https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights/FaRL-Base-Patch16-LAIONFace20M-ep16.pth"
AGE_ID, AGE_REV = "nateraw/vit-age-classifier", "4b5acc345d9692c3ff4f45d250531afd3a3da0ef"


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input") if r]


def find_base(split):
    # Trả về thư mục B sao cho B/<split>/split_tables tồn tại.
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
BASES = {"train": TRAIN_BASE, "dev": DEV_BASE}
MANIFEST_NAME = os.environ.get("MANIFEST_NAME", "MANIFEST.csv")   # MANIFEST_sf.csv: chỉ ảnh SpeakingFaces (EXTSF-01)


def media_path(relpath):
    # "train/btc_v4/faces/..." -> đường dẫn thật trên đĩa; thư mục khác train/ và dev/ (ví dụ sf/ của EXTSF-01) tìm qua split_tables
    top = relpath.split("/", 1)[0]
    if top not in BASES:
        BASES[top] = find_base(top)
    return str(BASES[top] / relpath)


def download(url, name):
    dest = CACHE / name
    if not dest.exists():
        torch.hub.download_url_to_file(url, str(dest) + ".part", progress=False)
        os.replace(str(dest) + ".part", dest)
    return dest


manifest = pd.read_csv(find_file(MANIFEST_NAME))
faces = manifest[manifest["kind"] == "face"].reset_index(drop=True)
if SMOKE:
    faces = faces.groupby(["split", "source"]).head(40).reset_index(drop=True)
if NSHARD > 1:
    assert "imagebind" not in ENCODERS, "bộ đoán giới cần toàn bộ ảnh ImageBind"
    faces = faces.iloc[SHARD::NSHARD].reset_index(drop=True)
print("thiết bị:", DEVICE)
print("ảnh mặt:", len(faces), faces.groupby(["split", "source"]).size().to_dict())

# %% [markdown]
# ## Cell 2. Hàm trích chung
#
# Mỗi encoder được mô tả bằng hai hàm: `prepare` biến một ảnh PIL thành tensor, `embed` biến một lô tensor thành ma trận đặc trưng. Hàm `extract` đọc ảnh song song bằng `DataLoader`, chạy `embed` theo lô rồi ghi kết quả. Đặc trưng của một ảnh không phụ thuộc ảnh khác trong lô, vì mọi ảnh đều được đưa về cùng kích thước trước khi vào mạng.
#
# Ảnh không đọc được cho ra một dòng NaN. Các notebook học về sau thay dòng NaN bằng trung bình của train.

# %%
print("[cell] 2. hàm trích chung", flush=True)


class ImageFiles(torch.utils.data.Dataset):
    def __init__(self, paths, prepare):
        self.paths, self.prepare = paths, prepare

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return self.prepare(Image.open(self.paths[i]).convert("RGB")), True
        except Exception:
            return self.prepare(Image.new("RGB", (224, 224))), False


def rows_for(name):
    sources = SOURCES[name]
    return faces if sources is None else faces[faces["source"].isin(sources)].reset_index(drop=True)


@torch.inference_mode()
def extract(name, prepare, embed):
    rows = rows_for(name)
    paths = [media_path(r) for r in rows["relpath"]]
    loader = torch.utils.data.DataLoader(ImageFiles(paths, prepare), batch_size=BATCH_SIZE,
                                         num_workers=NUM_WORKERS, shuffle=False)
    chunks, ok_flags = [], []
    for step, (x, ok) in enumerate(loader):
        chunks.append(embed(x).float().cpu().numpy())
        ok_flags.append(ok.numpy())
        if step % 200 == 0:
            print(f"  {name}: {min((step + 1) * BATCH_SIZE, len(paths))}/{len(paths)}", flush=True)
    matrix = np.concatenate(chunks).astype(np.float32)
    ok = np.concatenate(ok_flags)
    matrix[~ok] = np.nan
    folder = OUT / f"face_{name}"
    folder.mkdir(exist_ok=True)
    np.save(folder / f"face_{name}.npy", matrix)
    rows[["relpath", "split", "source", "person"]].to_csv(folder / "faces_index.csv", index=False)
    print(f"  {name}: {matrix.shape}, không đọc được {int((~ok).sum())} ảnh -> {folder}", flush=True)
    return matrix, rows


def free_gpu():
    # gọi sau khi đã `del` mô hình: trả bộ nhớ GPU trước khi nạp encoder kế tiếp
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# %% [markdown]
# ## Cell 3. VGG-Face
#
# Đây là mạng VGG-Face của Parkhi và cộng sự (2015), bản chuyển sang PyTorch của dự án pytorch-mcn. Ta lấy lớp fc7 sau ReLU (4 096 chiều). Ảnh được đổi về 224 × 224, trừ trung bình màu của tập huấn luyện gốc rồi đảo sang thứ tự BGR. Cách chuẩn bị này cho ra đúng file đặc trưng mặt mà Ban tổ chức phát (cos 1.0000 trên dev cũ), nên dòng baseline dùng được đặc trưng này thay cho file CSV.

# %%
print("[cell] 3. VGG-Face fc7", flush=True)
import torch.nn as nn
import torch.nn.functional as F

VGG_MEAN_RGB = np.array([129.186279296875, 104.76238250732422, 93.59396362304688], dtype=np.float32)


class VggFace(nn.Module):
    # Tên lớp theo bản vgg_face_dag; forward trả về fc7 sau ReLU.
    def __init__(self):
        super().__init__()
        plan = [(3, 64), (64, 64), "P", (64, 128), (128, 128), "P", (128, 256), (256, 256), (256, 256), "P",
                (256, 512), (512, 512), (512, 512), "P", (512, 512), (512, 512), (512, 512), "P"]
        block, idx, self.order = 1, 1, []
        for item in plan:
            if item == "P":
                self.order.append(None)
                block, idx = block + 1, 1
            else:
                name = f"conv{block}_{idx}"
                setattr(self, name, nn.Conv2d(item[0], item[1], 3, 1, 1))
                self.order.append(name)
                idx += 1
        self.fc6, self.fc7, self.fc8 = nn.Linear(25088, 4096), nn.Linear(4096, 4096), nn.Linear(4096, 2622)

    def forward(self, x):
        for name in self.order:
            x = F.max_pool2d(x, 2, 2) if name is None else torch.relu(getattr(self, name)(x))
        return torch.relu(self.fc7(torch.relu(self.fc6(x.flatten(1)))))


def vgg_prepare(img):
    a = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype=np.float32) - VGG_MEAN_RGB
    return torch.from_numpy(a[:, :, ::-1].transpose(2, 0, 1).copy())


if "vggface" in ENCODERS:
    vgg = VggFace()
    vgg.load_state_dict(torch.load(download(VGG_URL, "vgg_face_dag.pth"), map_location="cpu"))
    vgg = vgg.to(DEVICE).eval()
    extract("vggface", vgg_prepare, lambda x: vgg(x.to(DEVICE)))
    del vgg
    free_gpu()

# %% [markdown]
# ## Cell 4. ImageBind, nhánh ảnh
#
# ImageBind-huge (Girdhar và cộng sự, CVPR 2023) đưa ảnh và âm thanh vào cùng một không gian 1 024 chiều. Ta chỉ cài phần mô hình của gói `imagebind` (không cài phụ thuộc xử lý video) và chỉ giữ hai nhánh ảnh và âm thanh để tiết kiệm bộ nhớ. Trọng số tải từ bản sao trên Hugging Face, ghim theo commit, vì link gốc của Meta đã chết từ 12/11.
#
# Ảnh được đổi cạnh ngắn về 224 bằng nội suy bicubic, cắt giữa 224 × 224 và chuẩn hoá theo trung bình và độ lệch của CLIP. Mô hình chạy fp16.

# %%
print("[cell] 4. ImageBind nhánh ảnh", flush=True)
from torchvision import transforms as T

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def load_imagebind():
    # Cài gói (không kéo phụ thuộc) rồi nạp như một package rỗng để khỏi chạy imagebind/__init__.py.
    import importlib.util, types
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
    state = torch.load(download(IMAGEBIND_URL, "imagebind_huge.pth"), map_location="cpu", mmap=True)
    state = {k: v.half() for k, v in state.items() if ".vision" in k or ".audio" in k}
    result = model.load_state_dict(state, strict=False)
    assert not result.missing_keys, result.missing_keys[:5]
    return model.eval().to(DEVICE), ModalityType


if "imagebind" in ENCODERS:
    imagebind, MODALITY = load_imagebind()
    ib_prepare = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                            T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
    extract("imagebind", ib_prepare,
            lambda x: imagebind({MODALITY.VISION: x.half().to(DEVICE)})[MODALITY.VISION])
    del imagebind
    free_gpu()

# %% [markdown]
# ## Cell 5. CLIP ViT-L/14
#
# CLIP ViT-L/14 của OpenAI, ghim theo commit trên Hugging Face. Ta lấy `image_embeds`, tức vector ảnh sau lớp chiếu (768 chiều), và chạy fp32. Bộ xử lý ảnh đi kèm mô hình lo việc đổi cỡ, cắt giữa và chuẩn hoá. Đặc trưng này vào khối mặt của bộ chiếu cặp RFX và của đầu T3.

# %%
print("[cell] 5. CLIP ViT-L/14", flush=True)

if "clip" in ENCODERS:
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    clip_processor = CLIPImageProcessor.from_pretrained(CLIP_ID, revision=CLIP_REV)
    clip_model = CLIPVisionModelWithProjection.from_pretrained(CLIP_ID, revision=CLIP_REV).to(DEVICE).eval()
    extract("clip", lambda img: clip_processor(images=img, return_tensors="pt")["pixel_values"][0],
            lambda x: clip_model(pixel_values=x.to(DEVICE)).image_embeds)
    del clip_model
    free_gpu()

# %% [markdown]
# ## Cell 6. FaRL ViT-B/16 (ep16)
#
# FaRL (Zheng và cộng sự, CVPR 2022) là CLIP ViT-B/16 học tiếp trên 20 triệu ảnh mặt LAION-Face. Ta dùng bản dừng ở epoch 16. Trọng số FaRL chỉ thay phần nhánh ảnh, nên cần dựng khung CLIP gốc của OpenAI trước. Gói `clip` của OpenAI không cài được bằng pip trên image Kaggle hiện tại (thiếu `pkg_resources`), vì vậy ta clone repo ở commit cố định và sửa đúng một dòng import.
#
# Đặc trưng là vector ảnh 512 chiều. Ô này kiểm rằng file FaRL phủ đủ mọi tensor của nhánh ảnh trước khi chạy.

# %%
print("[cell] 6. FaRL ViT-B/16 ep16", flush=True)


def import_openai_clip():
    folder = CACHE / "openai_clip"
    if not (folder / "clip").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/openai/CLIP.git", str(folder)], check=True)
        subprocess.run(["git", "-C", str(folder), "checkout", "-q", "d50d76daa670286dd6cacf3bcd80b5e4823fc8e1"], check=True)
        code = folder / "clip/clip.py"
        code.write_text(code.read_text().replace("from pkg_resources import packaging", "import packaging, packaging.version"))
    for package in ("ftfy", "regex"):
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", package], check=True)
    sys.path.insert(0, str(folder))
    import clip
    return clip


if "farl16" in ENCODERS:
    openai_clip = import_openai_clip()
    farl, farl_prepare = openai_clip.load("ViT-B/16", device="cpu", download_root=str(CACHE / "clip"))
    farl_state = torch.load(download(FARL_URL, "FaRL-ep16.pth"), map_location="cpu", weights_only=False)["state_dict"]
    visual_keys = [k for k in farl.state_dict() if k.startswith("visual.")]
    covered = [k for k in visual_keys if k in farl_state and farl_state[k].shape == farl.state_dict()[k].shape]
    assert len(covered) == len(visual_keys), f"FaRL chỉ phủ {len(covered)}/{len(visual_keys)} tensor nhánh ảnh"
    farl.load_state_dict(farl_state, strict=False)
    farl_visual = farl.visual.float().to(DEVICE).eval()
    extract("farl16", farl_prepare, lambda x: farl_visual(x.to(DEVICE)))
    del farl_visual, farl
    free_gpu()

# %% [markdown]
# ## Cell 7. Ước tuổi từ mặt
#
# Bộ phân loại tuổi ViT của nateraw chia tuổi thành chín nhóm. Ta lưu mười cột: cột đầu là tuổi kỳ vọng (xác suất từng nhóm nhân với tuổi giữa nhóm), chín cột sau là xác suất từng nhóm. Tuổi mặt được dùng làm điều kiện của bộ trộn và làm luồng "tuổi mặt khớp tuổi giọng".

# %%
print("[cell] 7. ước tuổi từ mặt", flush=True)
AGE_MID = torch.tensor([1, 6, 15, 25, 35, 45, 55, 65, 75], dtype=torch.float32)

if "age" in ENCODERS:
    from transformers import AutoImageProcessor, ViTForImageClassification
    age_processor = AutoImageProcessor.from_pretrained(AGE_ID, revision=AGE_REV)
    age_model = ViTForImageClassification.from_pretrained(AGE_ID, revision=AGE_REV).to(DEVICE).eval()

    def age_embed(x):
        probs = torch.softmax(age_model(pixel_values=x.to(DEVICE)).logits.float(), -1).cpu()
        return torch.cat([(probs @ AGE_MID)[:, None], probs], 1)

    extract("age", lambda img: age_processor(img, return_tensors="pt")["pixel_values"][0], age_embed)
    del age_model
    free_gpu()

# %% [markdown]
# ## Cell 8. Giới đoán từ mặt
#
# Dataset chỉ có nhãn giới cho người bản 4 và MAV-Celeb. Ta học một hồi quy logistic trên đặc trưng ImageBind đã chuẩn hoá độ dài, chỉ với ảnh của người train có nhãn, rồi đoán xác suất là nam cho mọi ảnh. Cột này có hai vai trò. Nó là điều kiện `pf` của bộ trộn trong hệ đầy đủ, và trung bình theo người cho ra giới của người VoxCeleb2 và VoxBlink, cần khi lấy mẫu cân bằng giới. Hệ gốc lấy giới của hai nguồn này từ metadata, file mà dataset không chứa; đây là một điểm khác cần ghi lại.

# %%
print("[cell] 8. giới đoán từ mặt", flush=True)
from sklearn.linear_model import LogisticRegression

ib_file = OUT / "face_imagebind/face_imagebind.npy"
if ib_file.exists() and MANIFEST_NAME == "MANIFEST.csv":      # manifest phụ (EXTSF-01) không có người train để học bộ đoán
    ib = np.load(ib_file)
    ib_rows = pd.read_csv(OUT / "face_imagebind/faces_index.csv")
    unit = ib / (np.linalg.norm(ib, axis=1, keepdims=True) + 1e-8)
    unit = np.nan_to_num(unit)
    persons = pd.read_csv(TRAIN_BASE / "train/split_tables/persons.csv")
    gender_of = dict(zip(persons["person"], persons["gender"]))
    labelled = (ib_rows["split"] == "train") & ib_rows["person"].isin(gender_of) & np.isfinite(ib).all(1)
    y = (ib_rows.loc[labelled, "person"].map(gender_of) == "M").astype(int).to_numpy()
    probe = LogisticRegression(C=1.0, max_iter=5000).fit(unit[labelled], y)
    p_male = probe.predict_proba(unit)[:, 1].astype(np.float32)[:, None]
    p_male[~np.isfinite(ib).all(1)] = np.nan
    folder = OUT / "face_pmale"
    folder.mkdir(exist_ok=True)
    np.save(folder / "face_pmale.npy", p_male)
    ib_rows.to_csv(folder / "faces_index.csv", index=False)

    is_aux = ib_rows["source"].isin(["voxceleb2", "voxblink"]).to_numpy()
    aux = ib_rows[is_aux].assign(p=p_male[is_aux, 0])
    person_gender = aux.groupby(["source", "person"])["p"].mean().reset_index()
    person_gender["gender"] = np.where(person_gender["p"] >= 0.5, "M", "F")
    person_gender.to_csv(OUT / "aux_person_gender.csv", index=False)
    print(f"  bộ đoán học trên {int(labelled.sum())} ảnh; độ chính xác trên chính ảnh học {probe.score(unit[labelled], y):.3f}")
    print("  người phụ theo giới:", person_gender.groupby(["source", "gender"]).size().to_dict())
else:
    print("  bỏ qua: chưa có đặc trưng ImageBind trong lượt này")

json.dump({"encoders": ENCODERS, "n_faces": int(len(faces)), "smoke": SMOKE},
          open(OUT / "manifest_01.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("xong:", sorted(p.name for p in OUT.iterdir()))
