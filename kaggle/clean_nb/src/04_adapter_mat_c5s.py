# %% [markdown]
# # 04. Adapter mặt C5s
#
# CLIP ViT-L/14 nhận ra người khá tốt nhưng không được học để khớp mặt với giọng. Notebook này gắn một adapter LoRA vào nửa sau của CLIP (khối 12–23, cả lớp chú ý lẫn MLP) và học nó trên người VoxCeleb2 và VoxBlink sao cho vector mặt gần vector giọng của cùng người. Giọng ở đây là đích cố định: ghép hai đặc trưng SimAM-ResNet100 (`sam100p`, `sam100f`) rồi qua một lớp tuyến tính học cùng adapter. Sau khi học, notebook trích đặc trưng `clipc5s` cho mọi ảnh mặt.
#
# Công thức giống adapter C5s của hệ gốc, chỉ khác dữ liệu: ta học lại trên tập train mới, nên người dev không có mặt trong lúc học. Người giữ ra 300 người VoxCeleb2 chỉ để theo dõi EER trong lúc học.
#
# Cần gắn dataset `ngnnguynchn/flag2027-1354-traindev-p`, output của notebook 01 (để lấy giới của người phụ) và notebook 03 (`voice_sam100p`, `voice_sam100f`). Bật Internet. Học 4 600 bước mất khoảng 2–4 giờ trên một GPU, trích đặc trưng thêm khoảng 40 phút.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Mọi con số của công thức nằm trong khối Cấu hình. Mỗi bước lấy 16 người VoxCeleb2 và 16 người VoxBlink, cân bằng giới, mỗi người 4 cặp mặt–giọng, trong đó ảnh mặt lấy từ video khác video của giọng khi có thể.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, dữ liệu", flush=True)
print("[boot] 04: adapter mặt C5s", flush=True)

import os, glob, json, math, time, random
import concurrent.futures as cf
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from PIL import Image

# ---------------- Cấu hình ----------------
RANK, ALPHA = 16, 32
BLOCKS = list(range(12, 24))          # khối của CLIP ViT-L được gắn LoRA
IDS_PER_STEP = 32                     # 16 VoxCeleb2 + 16 VoxBlink
PAIRS_PER_ID = 4
STEPS = 4600
TAU = 0.05
LR_LORA, LR_PROJ = 1e-4, 1e-3
WEIGHT_DECAY = 1e-2
WARMUP = 200
HELD_OUT = 300                        # số người VoxCeleb2 giữ ra để theo dõi
SEED = 0
FLIP = 0.5                            # xác suất lật ngang ảnh mặt khi học
SAME_GENDER_WEIGHT = 0.5              # trọng số của số hạng chỉ so người cùng giới
LORA_ATTN = True                      # False: LoRA chỉ ở MLP (adapter B3 của FACELORA-03, khối 18–23)
FEAT_NAME = "clipc5s"                 # tên khối đặc trưng ra (face_<FEAT_NAME>.npy) và file adapter (<FEAT_NAME>_adapter.pt)
# IDEAREPRO-01 B2 (05/12): biến môi trường ABL (JSON) đè các hằng số ở trên, như notebook 20 / 21; không đặt thì công thức gốc.
for abl_key, abl_value in json.loads(os.environ.get("ABL", "{}")).items():
    assert abl_key in globals(), f"ABL: không có hằng số {abl_key}"
    globals()[abl_key] = abl_value
ADAPTER_FILE = "c5s_adapter.pt" if FEAT_NAME == "clipc5s" else f"{FEAT_NAME}_adapter.pt"
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    STEPS, HELD_OUT, IDS_PER_STEP = 4, 4, 8
C5S_FROM = os.environ.get("C5S_FROM", "0") == "1"      # 1: không học, nạp c5s_adapter.pt của lượt 04 chính rồi chỉ trích (EXTSF-01)
MANIFEST_NAME = os.environ.get("MANIFEST_NAME", "MANIFEST.csv")   # ảnh trích ở Cell 5; MANIFEST_sf.csv: chỉ ảnh SpeakingFaces
if C5S_FROM:
    STEPS = 0

CLIP_ID, CLIP_REV = "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_04")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUX_SOURCES = ("voxceleb2", "voxblink")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
rng = np.random.RandomState(SEED)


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
    if top not in BASES:                 # thư mục khác train/ và dev/, ví dụ sf/ của EXTSF-01
        BASES[top] = find_base(top)
    return str(BASES[top] / relpath)


def video_of(relpath):
    # VoxCeleb2 / VoxBlink: <split>/<nguồn>/<faces|voices>/<người>/<video>/<file>
    return relpath.split("/")[4]


def load_feature(kind, name):
    path = find_file(f"{kind}_{name}.npy")
    index = pd.read_csv(path.parent / f"{kind}s_index.csv")
    matrix = np.load(path).astype(np.float32)
    assert len(matrix) == len(index)
    return matrix, index


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


manifest = pd.read_csv(find_file("MANIFEST.csv"))
aux_gender = pd.read_csv(find_file("aux_person_gender.csv"))
gender_of = {f"{s}|{p}": g for s, p, g in zip(aux_gender["source"], aux_gender["person"], aux_gender["gender"])}
print("thiết bị:", DEVICE, "| giới đã biết:", len(gender_of))

# %% [markdown]
# ## Cell 2. Bảng mặt, bảng giọng và người học
#
# Mỗi người phụ được gọi bằng khoá `nguồn|người`, vì mã người của VoxCeleb2 và VoxBlink trùng dạng `idNNNNN`. Đích giọng của một đoạn là `[sam100p đã chuẩn hoá ‖ sam100f đã chuẩn hoá]`, 512 chiều.
#
# VoxBlink thu thập tự động nên có đoạn giọng không phải của người đó. Như hệ gốc, ta tính cos giữa mỗi đoạn và trung bình các đoạn còn lại của cùng người (theo `sam100f`); ngưỡng là phân vị 1 % của giá trị này trên VoxCeleb2, đoạn VoxBlink nào thấp hơn thì bỏ. Chỉ người có cả mặt, giọng và giới mới được học.

# %%
print("[cell] 2. bảng mặt, bảng giọng, người học", flush=True)
faces = manifest[(manifest["kind"] == "face") & manifest["source"].isin(AUX_SOURCES)].reset_index(drop=True)
faces["id"] = faces["source"] + "|" + faces["person"].astype(str)
faces["video"] = [video_of(r) for r in faces["relpath"]]

sam_p, sam_p_index = load_feature("voice", "sam100p")
sam_f, _ = load_feature("voice", "sam100f")
voices = sam_p_index.copy()
voices["target_row"] = np.arange(len(voices))
voices = voices[voices["source"].isin(AUX_SOURCES) & np.isfinite(sam_p).all(1) & np.isfinite(sam_f).all(1)].reset_index(drop=True)
voices["id"] = voices["source"] + "|" + voices["person"].astype(str)
voices["video"] = [video_of(r) for r in voices["relpath"]]
VOICE_TARGET = np.hstack([unit(sam_p), unit(sam_f)])[voices["target_row"].to_numpy()].astype(np.float32)


def leave_one_out_cos(vectors, ids):
    out = np.full(len(vectors), np.nan, np.float32)
    for _, idx in pd.Series(np.arange(len(vectors))).groupby(np.asarray(ids)).indices.items():
        if len(idx) < 2:
            continue
        total = vectors[idx].sum(0)
        others = unit((total[None] - vectors[idx]) / (len(idx) - 1))
        out[idx] = (vectors[idx] * others).sum(1)
    return out


sam_f_unit = unit(sam_f[voices["target_row"].to_numpy()])
loo = leave_one_out_cos(sam_f_unit, voices["id"])
threshold = float(np.nanquantile(loo[voices["source"] == "voxceleb2"], 0.01))
noisy = (voices["source"] == "voxblink") & (loo < threshold)
voices = voices[~noisy.to_numpy()].reset_index(drop=True)
VOICE_TARGET = VOICE_TARGET[~noisy.to_numpy()]
print(f"ngưỡng lọc nhiễu VoxBlink {threshold:.4f}: bỏ {int(noisy.sum())} đoạn giọng")

FACE_OF = faces.groupby("id").indices
VOICE_OF = voices.groupby("id").indices
ids = sorted(s for s in set(FACE_OF) & set(VOICE_OF) if s in gender_of)
vox_ids = [s for s in ids if s.startswith("voxceleb2|")]
held = sorted(rng.choice(vox_ids, min(HELD_OUT, len(vox_ids) // 10), replace=False))
POOL = {"voxceleb2": [s for s in vox_ids if s not in set(held)],
        "voxblink": [s for s in ids if s.startswith("voxblink|")]}
print(f"người học: VoxCeleb2 {len(POOL['voxceleb2'])} (+ {len(held)} giữ ra), VoxBlink {len(POOL['voxblink'])}")
print(f"ảnh mặt {len(faces)}, đoạn giọng {len(voices)}")

# %% [markdown]
# ## Cell 3. CLIP ViT-L với adapter LoRA
#
# Một lớp `LoRALinear` giữ nguyên lớp tuyến tính gốc (đông cứng) và cộng thêm `x · (B A)ᵀ · α/r`. Ma trận B khởi tạo bằng 0 nên ở bước đầu mô hình trùng CLIP gốc. Ta gắn LoRA hạng 16 vào bốn phép chiếu q, k, v, out của lớp chú ý và hai lớp fc1, fc2 của MLP, ở mười hai khối cuối. Các khối này được bọc gradient checkpointing để vừa bộ nhớ GPU.
#
# Hàm `encode` cho ra vector ảnh 768 chiều giống `get_image_features` của CLIP. Phía giọng là một lớp tuyến tính 512 → 768, bias khởi tạo bằng 0.

# %%
print("[cell] 3. CLIP ViT-L + LoRA", flush=True)
from transformers import CLIPModel, CLIPImageProcessor


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + F.linear(x, self.B @ self.A) * self.scale


class Checkpointed(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.block, *args, use_reentrant=False, **kwargs)
        return self.block(*args, **kwargs)


processor = CLIPImageProcessor.from_pretrained(CLIP_ID, revision=CLIP_REV)
clip_full = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV, torch_dtype=torch.float32)
vision = nn.ModuleDict(dict(model=clip_full.vision_model, proj=clip_full.visual_projection)).float()
del clip_full
for p in vision.parameters():
    p.requires_grad_(False)
layers = vision["model"].encoder.layers
for i in BLOCKS:
    attention, mlp = layers[i].self_attn, layers[i].mlp
    for name in ("q_proj", "k_proj", "v_proj", "out_proj") if LORA_ATTN else ():
        setattr(attention, name, LoRALinear(getattr(attention, name), RANK, ALPHA))
    for name in ("fc1", "fc2"):
        setattr(mlp, name, LoRALinear(getattr(mlp, name), RANK, ALPHA))
    layers[i] = Checkpointed(layers[i])
vision = vision.to(DEVICE)
voice_proj = nn.Linear(VOICE_TARGET.shape[1], 768).to(DEVICE)
with torch.no_grad():
    voice_proj.bias.zero_()


def encode(x):
    return vision["proj"](vision["model"](pixel_values=x).pooler_output)


lora_params = [p for p in vision.parameters() if p.requires_grad]
print(f"tham số học: LoRA {sum(p.numel() for p in lora_params) / 1e6:.2f} M, lớp chiếu giọng {sum(p.numel() for p in voice_proj.parameters()) / 1e6:.2f} M")


def load_face(row, flip=False):
    try:
        x = processor(images=Image.open(media_path(faces.at[row, "relpath"])).convert("RGB"), return_tensors="pt")["pixel_values"][0]
    except Exception:
        x = torch.zeros(3, 224, 224)
    return torch.flip(x, dims=[2]) if flip else x


pool_threads = cf.ThreadPoolExecutor(8)

# %% [markdown]
# ## Cell 4. Học adapter
#
# Mỗi bước tính ma trận tương đồng giữa 128 vector mặt và 128 vector giọng của lô, chia cho nhiệt độ τ = 0.05. Hàm mất mát là InfoNCE nhiều dương: với mỗi mặt, mọi giọng của cùng người đều là đáp án đúng, và ngược lại; ta lấy trung bình hai chiều. Thêm một số hạng như vậy tính riêng trong nhóm nam và trong nhóm nữ, trọng số 0.5, để mô hình không dựa vào giới, vì ở ô "g" cặp sai luôn cùng giới.
#
# Tốc độ học tăng tuyến tính trong 200 bước đầu rồi giảm theo cosine. EER trên người giữ ra (mặt và giọng khác video) được in ở bước 0, 1 000, giữa chừng và cuối để thấy adapter có học hay không.

# %%
print("[cell] 4. học adapter", flush=True)
from sklearn.metrics import roc_curve


def pick_ids(pool, n):
    men = [s for s in pool if gender_of[s] == "M"]
    women = [s for s in pool if gender_of[s] != "M"]
    half = n // 2
    return list(rng.choice(men, min(half, len(men)), replace=False)) + list(rng.choice(women, min(n - half, len(women)), replace=False))


def sample_batch():
    chosen = pick_ids(POOL["voxceleb2"], IDS_PER_STEP // 2) + pick_ids(POOL["voxblink"], IDS_PER_STEP - IDS_PER_STEP // 2)
    face_rows, voice_rows, labels, male = [], [], [], []
    for j, person in enumerate(chosen):
        person_faces = FACE_OF[person]
        for _ in range(PAIRS_PER_ID):
            v = int(rng.choice(VOICE_OF[person]))
            other_video = [i for i in person_faces if faces.at[i, "video"] != voices.at[v, "video"]] or list(person_faces)
            face_rows.append(int(rng.choice(other_video)))
            voice_rows.append(v)
            labels.append(j)
            male.append(gender_of[person] == "M")
    flips = rng.rand(len(face_rows)) < FLIP
    images = torch.stack(list(pool_threads.map(load_face, face_rows, flips)))
    return images, torch.from_numpy(VOICE_TARGET[voice_rows]), torch.tensor(labels), torch.tensor(male)


def multi_positive_infonce(sim, labels):
    same = (labels[:, None] == labels[None, :]).float()

    def one_direction(logits):
        log_prob = logits - torch.logsumexp(logits, 1, keepdim=True)
        return -((log_prob * same).sum(1) / same.sum(1)).mean()

    return 0.5 * (one_direction(sim) + one_direction(sim.t()))


def eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return round(100 * float(fpr[i] + 1 - tpr[i]) / 2, 2)


@torch.no_grad()
def held_out_eer():
    if len(held) < 2:
        return None
    vision.eval()
    voice_proj.eval()
    check_rng = np.random.RandomState(1)
    face_rows = sorted({int(i) for s in held for i in FACE_OF[s][:6]})
    face_vec = {}
    for start in range(0, len(face_rows), 64):
        chunk = face_rows[start:start + 64]
        x = torch.stack(list(pool_threads.map(load_face, chunk))).to(DEVICE)
        with torch.autocast("cuda", enabled=DEVICE.type == "cuda"):
            e = F.normalize(encode(x).float(), dim=1).cpu().numpy()
        face_vec.update(zip(chunk, e))
    scores, labels = [], []
    for s in held:
        for v in VOICE_OF[s][:4]:
            vv = F.normalize(voice_proj(torch.from_numpy(VOICE_TARGET[[v]]).to(DEVICE)).float(), dim=1).cpu().numpy()[0]
            same = [i for i in FACE_OF[s][:6] if faces.at[i, "video"] != voices.at[v, "video"]]
            if same:
                scores.append(float(face_vec[int(check_rng.choice(same))] @ vv)); labels.append(1)
            other = held[check_rng.randint(len(held))]
            if other != s and gender_of[other] == gender_of[s]:
                scores.append(float(face_vec[int(check_rng.choice(FACE_OF[other][:6]))] @ vv)); labels.append(0)
    return eer(np.array(scores), np.array(labels)) if len(set(labels)) == 2 else None


optimizer = torch.optim.AdamW([{"params": lora_params, "lr": LR_LORA},
                               {"params": voice_proj.parameters(), "lr": LR_PROJ}], weight_decay=WEIGHT_DECAY)
schedule = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(STEPS, 1)))))
scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
log = {"loss": [], "held_out_eer_g": {0: held_out_eer()}}
print("EER cùng giới trên người giữ ra, trước khi học:", log["held_out_eer_g"][0], flush=True)
start_time = time.time()
for step in range(1, STEPS + 1):
    vision.train()
    voice_proj.train()
    images, targets, labels, male = sample_batch()
    images, targets, labels, male = images.to(DEVICE), targets.to(DEVICE), labels.to(DEVICE), male.to(DEVICE)
    with torch.autocast("cuda", enabled=DEVICE.type == "cuda"):
        f = F.normalize(encode(images).float(), dim=1)
        v = F.normalize(voice_proj(targets).float(), dim=1)
        sim = f @ v.t() / TAU
        loss = multi_positive_infonce(sim, labels)
        for group in (male, ~male):
            if group.sum() > 2:
                loss = loss + SAME_GENDER_WEIGHT * multi_positive_infonce(sim[group][:, group], labels[group])
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    schedule.step()
    log["loss"].append(float(loss))
    if step % 50 == 0 or step == STEPS:
        print(f"  bước {step}/{STEPS}: loss {np.mean(log['loss'][-50:]):.4f} [{time.time() - start_time:.0f} s]", flush=True)
    if step in (1000, STEPS // 2, STEPS):
        log["held_out_eer_g"][step] = held_out_eer()
        print(f"  EER cùng giới trên người giữ ra ở bước {step}: {log['held_out_eer_g'][step]}", flush=True)

# %% [markdown]
# ## Cell 5. Lưu adapter và trích đặc trưng `clipc5s`
#
# Ta lưu riêng các ma trận A, B của LoRA và lớp chiếu giọng (`c5s_adapter.pt`). Sau đó chạy CLIP đã gắn adapter trên mọi ảnh mặt của dataset, cả train lẫn dev, theo cùng cách chuẩn bị ảnh của CLIP, không lật ảnh. Vector lưu ở dạng chưa chuẩn hoá; các notebook sau tự chuẩn hoá độ dài.

# %%
print("[cell] 5. lưu adapter, trích clipc5s cho mọi ảnh", flush=True)
if C5S_FROM:
    saved = torch.load(find_file(ADAPTER_FILE), map_location="cpu")
    result = vision.load_state_dict(saved["lora"], strict=False)
    assert not result.unexpected_keys and not [k for k in result.missing_keys if k.endswith((".A", ".B"))], "khoá LoRA không khớp"
    voice_proj.load_state_dict(saved["voice_proj"])
    print("đã nạp adapter đã học:", saved["config"], flush=True)
torch.save({"lora": {k: v.cpu() for k, v in vision.state_dict().items() if k.endswith((".A", ".B"))},
            "voice_proj": voice_proj.state_dict(),
            "config": dict(rank=RANK, alpha=ALPHA, blocks=BLOCKS, attn=LORA_ATTN, steps=STEPS, tau=TAU, seed=SEED)}, OUT / ADAPTER_FILE)
json.dump({"loss_every_50": log["loss"][::50], "held_out_eer_g": log["held_out_eer_g"],
           "pools": {k: len(v) for k, v in POOL.items()}, "held_out": len(held), "noise_threshold": threshold},
          open(OUT / ADAPTER_FILE.replace("_adapter.pt", "_train_log.json"), "w", encoding="utf-8"), indent=1)

source_manifest = manifest if MANIFEST_NAME == "MANIFEST.csv" else pd.read_csv(find_file(MANIFEST_NAME))
all_faces = source_manifest[source_manifest["kind"] == "face"].reset_index(drop=True)
if SMOKE:
    all_faces = all_faces.groupby(["split", "source"]).head(20).reset_index(drop=True)


class FaceFiles(torch.utils.data.Dataset):
    def __init__(self, relpaths):
        self.relpaths = relpaths

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        try:
            img = Image.open(media_path(self.relpaths[i])).convert("RGB")
            return processor(images=img, return_tensors="pt")["pixel_values"][0], True
        except Exception:
            return torch.zeros(3, 224, 224), False


vision.eval()
loader = torch.utils.data.DataLoader(FaceFiles(list(all_faces["relpath"])), batch_size=64, num_workers=4, shuffle=False)
chunks, ok_flags = [], []
with torch.no_grad():
    for step, (x, ok) in enumerate(loader):
        chunks.append(encode(x.to(DEVICE)).float().cpu().numpy())
        ok_flags.append(ok.numpy())
        if step % 200 == 0:
            print(f"  {FEAT_NAME}: {min((step + 1) * 64, len(all_faces))}/{len(all_faces)}", flush=True)
matrix = np.concatenate(chunks).astype(np.float32)
matrix[~np.concatenate(ok_flags)] = np.nan
folder = OUT / f"face_{FEAT_NAME}"
folder.mkdir(exist_ok=True)
np.save(folder / f"face_{FEAT_NAME}.npy", matrix)
all_faces[["relpath", "split", "source", "person"]].to_csv(folder / "faces_index.csv", index=False)
print("xong:", matrix.shape, "->", folder)
