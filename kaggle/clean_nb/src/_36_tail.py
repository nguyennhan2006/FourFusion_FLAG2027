# %% [markdown]
# # 36. MORPHPLS-01: hình dạng mặt (landmark, bỏ kích thước) có hiệp biến với giọng không
#
# Notebook đo theo luật ghi trước ở `Experiment/MORPHPLS-01/README.md` (28/11), chỉ trên người phụ VoxCeleb2 / VoxBlink (đã lọc giọng Bengali theo người), chia học / giữ ra như notebook 33 / 34:
#
# - landmark MediaPipe Face Mesh (478 điểm có mống mắt) trên tối đa 4 ảnh của một video; chồng Procrustes 3 chiều; bỏ tăng trưởng không đều trong từng giới;
# - giọng: trung bình đoạn giọng của người ở video khác, khối `sam` và `ecapa_btc`;
# - tương quan chính tắc có điều chuẩn (học / giữ ra), 2B-PLS và hệ số RV sửa đổi (Smilde 2009) với hoán vị trong tầng giới × nguồn; đối chứng dương là khối mặt CLIP.
#
# Notebook không suy ra chỉ số cơ thể, sức khoẻ hay dân tộc của ai. Không dùng dev hay dữ liệu Evaluation. Landmark và đặc trưng người phụ chỉ nằm trong bộ nhớ; output chỉ có thống kê gộp.
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`. CPU và Internet (cài MediaPipe). Đặt `SMOKE=1` để chạy thử.

# %% [markdown]
# ## Cell 4. Chọn người, video và trích landmark
#
# Mỗi người: video A là video có nhiều ảnh mặt nhất trong số video mà người đó còn đoạn giọng ở video khác. Tối đa 4 ảnh của video A đưa qua MediaPipe Face Mesh ở chế độ ảnh tĩnh, song song theo số lõi CPU.

# %%
print("[cell] 4. chọn người, video và trích landmark", flush=True)
import subprocess, sys
from concurrent.futures import ProcessPoolExecutor
try:
    import mediapipe as mp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "mediapipe"], check=True)
    import mediapipe as mp
LEGACY_MESH = hasattr(mp, "solutions")       # mediapipe bản mới chỉ còn API Tasks (FaceLandmarker, cùng 478 điểm)
FL_MODEL = WORK / "face_landmarker.task"
if not LEGACY_MESH and not FL_MODEL.exists():
    import urllib.request
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                               "face_landmarker.task", FL_MODEL)
print("mediapipe", mp.__version__, "API cũ" if LEGACY_MESH else "API Tasks", flush=True)
from PIL import Image
N_TRAIN36, N_HELD36, N_IMG, N_PC_SHAPE, N_PC_VOICE, N_BOOT36, N_PERM36 = 6000, 4000, 4, 40, 64, 1000, 1000
if SMOKE:
    N_TRAIN36, N_HELD36, N_BOOT36, N_PERM36 = 250, 150, 50, 50
VOICE36 = ["voice:sam", "voice:ecapa_btc"]
rng = np.random.default_rng(SEED + 36)


def find_media_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


TRAIN_BASE = find_media_base("train")
assert (TRAIN_BASE / AUX_FACE["relpath"].iloc[0]).exists(), "không thấy ảnh mặt người phụ trong traindev-p"
VOICE_OK36 = np.all([FEAT[k]["aux_ok"] for k in VOICE36], 0)


def pick(p):
    best = None
    for a, items in FPV.get(p, {}).items():
        others = [i for v, its in VPV.get(p, {}).items() if v != a for i in its if VOICE_OK36[i]]
        if others and (best is None or len(items) > len(best[1])):
            best = (a, items, others)
    return best


eligible = [p for p in FPV if AUX_HAS_GENDER[p] and p in VPV]
train_c = [p for p in eligible if not AUX_HELD[p]]
held_c = [p for p in eligible if AUX_HELD[p]]
SEL = {}
for group, cand, n in (("hoc", train_c, N_TRAIN36), ("do", held_c, N_HELD36)):
    out = []
    for p in rng.permutation(cand):
        b = pick(int(p))
        if b:
            out.append((int(p), b))
        if len(out) >= n:
            break
    SEL[group] = out
print("người chọn:", {g: len(v) for g, v in SEL.items()}, flush=True)

jobs = []                              # (nhóm, chỉ số người trong nhóm, đường dẫn ảnh)
for g, lst in SEL.items():
    for k, (p, (a, items, _)) in enumerate(lst):
        for i in rng.choice(items, min(N_IMG, len(items)), replace=False):
            jobs.append((g, k, str(TRAIN_BASE / AUX_FACE["relpath"].iloc[int(i)])))
_MESH = {}


def landmarks(path):
    if "m" not in _MESH:
        if LEGACY_MESH:
            _MESH["m"] = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                                                         min_detection_confidence=0.5)
        else:
            from mediapipe.tasks.python import BaseOptions, vision
            _MESH["m"] = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(FL_MODEL)), running_mode=vision.RunningMode.IMAGE,
                num_faces=1, min_face_detection_confidence=0.5))
    try:
        img = np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB")))
    except Exception:
        return None
    if LEGACY_MESH:
        res = _MESH["m"].process(img)
        pts = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
    else:
        res = _MESH["m"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        pts = res.face_landmarks[0] if res.face_landmarks else None
    if pts is None:
        return None
    h, w = img.shape[:2]
    return np.array([[q.x * w, q.y * h, q.z * w] for q in pts], np.float32)


t = time.time()
LM = []                       # tuần tự trong tiến trình chính: FaceLandmarker (API Tasks) có thể treo khi chạy trong tiến trình fork
for n_done, j in enumerate(jobs, 1):
    LM.append(landmarks(j[2]))
    if n_done % 2000 == 0:
        print(f"  landmark {n_done} / {len(jobs)}, trích được {np.mean([x is not None for x in LM]):.3f} [{time.time() - t:.0f} s]", flush=True)
DETECT = float(np.mean([x is not None for x in LM]))
print(f"landmark: {len(jobs)} ảnh, trích được {DETECT:.3f} [{time.time() - t:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 5. Chồng Procrustes, bỏ tăng trưởng không đều, giọng
#
# Chồng Procrustes tổng quát 3 chiều trên mọi ảnh trích được (đưa về tâm, chia kích thước tâm, xoay về hình trung bình, không cho phép phản xạ). Hình dạng của người là trung bình tọa độ Procrustes. Phần tăng trưởng không đều: hồi quy hình dạng trên log kích thước tâm trong từng giới (học trên phần học), giữ phần dư. PCA 40 thành phần cho hình dạng, PCA 64 cho giọng (`sam` ‖ `ecapa_btc`, trung bình đoạn giọng ở video khác), đều học trên phần học.

# %%
print("[cell] 5. chồng Procrustes, bỏ tăng trưởng không đều, giọng", flush=True)
ok_img = [i for i, x in enumerate(LM) if x is not None]
X = np.stack([LM[i] for i in ok_img]).astype(np.float64)
X -= X.mean(1, keepdims=True)
CS = np.sqrt((X ** 2).sum((1, 2)))
X /= CS[:, None, None]


def rotate_to(A, M):
    U, _, Vt = np.linalg.svd(A.T @ M)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    return A @ (U @ D @ Vt)


mean_shape = X[0]
for _ in range(6):
    X = np.stack([rotate_to(x, mean_shape) for x in X])
    new = X.mean(0)
    new /= np.sqrt((new ** 2).sum())
    shift = np.sqrt(((new - mean_shape) ** 2).sum())
    mean_shape = new
    if shift < 1e-7:
        break
IRIS = []                              # đường kính mống mắt / khoảng hai tâm mống mắt, chỉ để mô tả
for i in ok_img:
    L = LM[i]
    iod = np.linalg.norm(L[468, :2] - L[473, :2])
    IRIS.append((np.linalg.norm(L[469, :2] - L[471, :2]) + np.linalg.norm(L[474, :2] - L[476, :2])) / 2 / max(iod, 1e-6))

img_group = [(jobs[i][0], jobs[i][1]) for i in ok_img]
PERSON = {}
for g, lst in SEL.items():
    for k, (p, (a, items, others)) in enumerate(lst):
        PERSON[(g, k)] = {"p": p, "a": a, "items": items, "voice": others, "shapes": [], "lcs": [], "iris": []}
for j, key in enumerate(img_group):
    PERSON[key]["shapes"].append(X[j].ravel())
    PERSON[key]["lcs"].append(np.log(CS[j]))
    PERSON[key]["iris"].append(IRIS[j])


def table(g):
    keys = [k for k in PERSON if k[0] == g and PERSON[k]["shapes"]]
    P = np.array([PERSON[k]["p"] for k in keys])
    S = np.stack([np.mean(PERSON[k]["shapes"], 0) for k in keys])
    L = np.array([np.mean(PERSON[k]["lcs"]) for k in keys])
    IR = np.array([np.mean(PERSON[k]["iris"]) for k in keys])
    V = np.stack([np.concatenate([np.nanmean(FEAT[b]["aux"][PERSON[k]["voice"]], 0) for b in VOICE36]) for k in keys])
    C = np.stack([np.nanmean(FEAT["face:clip"]["aux"][[i for i in PERSON[k]["items"] if FEAT["face:clip"]["aux_ok"][i]] or PERSON[k]["items"]], 0)
                  for k in keys])
    ok = np.isfinite(V).all(1) & np.isfinite(C).all(1)
    return {"p": P[ok], "shape": S[ok], "lcs": L[ok], "iris": IR[ok], "voice": V[ok], "clip": C[ok], "male": AUX_MALE[P[ok]],
            "src": AUX_SRC[P[ok]]}


TR, HE = table("hoc"), table("do")
for g in (True, False):                 # bỏ tăng trưởng không đều trong từng giới, hệ số học trên phần học
    mt, mh = TR["male"] == g, HE["male"] == g
    A = np.c_[np.ones(mt.sum()), TR["lcs"][mt]]
    beta = np.linalg.lstsq(A, TR["shape"][mt], rcond=None)[0]
    TR["shape"][mt] -= A @ beta
    HE["shape"][mh] -= np.c_[np.ones(mh.sum()), HE["lcs"][mh]] @ beta
for name, k in (("shape", N_PC_SHAPE), ("voice", N_PC_VOICE), ("clip", N_PC_SHAPE)):
    pca = PCA(n_components=min(k, len(TR[name]) - 1), random_state=0).fit(TR[name])
    TR[name + "_z"], HE[name + "_z"] = pca.transform(TR[name]), pca.transform(HE[name])
    print(f"  PCA {name}: {pca.n_components_} thành phần, giữ {pca.explained_variance_ratio_.sum():.3f}", flush=True)
iris_desc = {("nam" if g else "nu"): {"tb": float(np.mean(np.r_[TR["iris"][TR["male"] == g], HE["iris"][HE["male"] == g]])),
                                       "dlc": float(np.std(np.r_[TR["iris"][TR["male"] == g], HE["iris"][HE["male"] == g]]))}
             for g in (True, False)}
print(f"người có landmark: học {len(TR['p'])}, đo {len(HE['p'])} | tỉ lệ mống mắt {iris_desc} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 6. Tương quan chính tắc giữ ra, 2B-PLS và hệ số RV
#
# Mọi phép làm trong từng giới. CCA có điều chuẩn (ridge 0.1) học trên phần học, đo r của trục 1 và trung bình 5 trục đầu trên phần đo, khoảng tin cậy bằng rút lại người. 2B-PLS và RV sửa đổi trên phần đo sau khi trừ trung bình trong từng tầng giới × nguồn, hoán vị người giọng trong tầng đó. Cùng quy trình với khối mặt CLIP làm đối chứng dương.

# %%
print("[cell] 6. tương quan chính tắc giữ ra, 2B-PLS và hệ số RV", flush=True)


def cca_held(xname):
    out, rs = {}, {}
    brng = np.random.default_rng(SEED + 361)
    for g in (True, False):
        mt, mh = TR["male"] == g, HE["male"] == g
        m = fit_rcca(TR[xname][mt], TR["voice_z"][mt], k=5)
        u, v = variates(m, HE[xname][mh], HE["voice_z"][mh])
        r = axis_r(u, v)
        boots = []
        for _ in range(N_BOOT36):
            ix = brng.integers(0, len(u), len(u))
            boots.append(axis_r(u[ix], v[ix]))
        boots = np.array(boots)
        rs[g] = (r, boots, int(mh.sum()))
        out["nam" if g else "nu"] = {"n_do": int(mh.sum()), "n_hoc": int(mt.sum()), "r_truc1": float(r[0]),
                                     "ci_truc1": np.percentile(boots[:, 0], [2.5, 97.5]).round(4).tolist(),
                                     "r_5truc": np.round(r, 4).tolist(), "rho_hoc": np.round(m["rho_train"], 4).tolist()}
    n = np.array([rs[g][2] for g in (True, False)], float)
    pooled = (rs[True][1][:, 0] * n[0] + rs[False][1][:, 0] * n[1]) / n.sum()
    out["gop"] = {"r_truc1": float((rs[True][0][0] * n[0] + rs[False][0][0] * n[1]) / n.sum()),
                  "ci_truc1": np.percentile(pooled, [2.5, 97.5]).round(4).tolist(),
                  "r_5truc_tb": float(np.mean([(rs[True][0][j] * n[0] + rs[False][0][j] * n[1]) / n.sum() for j in range(5)]))}
    return out


strata = np.array([f"{m}|{s}" for m, s in zip(HE["male"], HE["src"])])


def demean(Z):
    Z = Z.copy()
    for s in np.unique(strata):
        Z[strata == s] -= Z[strata == s].mean(0)
    return Z


def pls1(Xd, Yd):
    U, S, Vt = np.linalg.svd(Xd.T @ Yd / (len(Xd) - 1), full_matrices=False)
    return S[0], float(np.corrcoef(Xd @ U[:, 0], Yd @ Vt[0])[0, 1])


def rv_mod(Xd, Yd):
    # RV sửa đổi: tích vô hướng của XXᵀ và YYᵀ đã bỏ đường chéo, tính qua tích chéo để khỏi dựng ma trận n × n
    nx, ny = (Xd ** 2).sum(1), (Yd ** 2).sum(1)
    ab = (np.linalg.norm(Xd.T @ Yd) ** 2) - (nx * ny).sum()
    aa = (np.linalg.norm(Xd.T @ Xd) ** 2) - (nx ** 2).sum()
    bb = (np.linalg.norm(Yd.T @ Yd) ** 2) - (ny ** 2).sum()
    return float(ab / np.sqrt(aa * bb))


def perm_tests(xname):
    Xd, Yd = demean(HE[xname]), demean(HE["voice_z"])
    s1, rsc = pls1(Xd, Yd)
    rv = rv_mod(Xd, Yd)
    prng = np.random.default_rng(SEED + 362)
    idx_by = {s: np.flatnonzero(strata == s) for s in np.unique(strata)}
    ns, nr = [], []
    for _ in range(N_PERM36):
        perm = np.arange(len(Yd))
        for ix in idx_by.values():
            perm[ix] = prng.permutation(ix)
        a, _ = pls1(Xd, Yd[perm])
        ns.append(a)
        nr.append(rv_mod(Xd, Yd[perm]))
    ns, nr = np.array(ns), np.array(nr)
    return {"pls_sv1": float(s1), "pls_r_diem": rsc, "pls_p": float((1 + (ns >= s1).sum()) / (1 + len(ns))),
            "pls_sv1_null_tb": float(ns.mean()), "rv_mod": rv, "rv_p": float((1 + (nr >= rv).sum()) / (1 + len(nr))),
            "rv_null_tb": float(nr.mean())}


RES36 = {}
for xname, label in (("shape_z", "hinh_dang"), ("clip_z", "doi_chung_clip")):
    RES36[label] = {"cca": cca_held(xname), "hoan_vi": perm_tests(xname)}
    c, h = RES36[label]["cca"]["gop"], RES36[label]["hoan_vi"]
    print(f"  {label}: r trục 1 giữ ra {c['r_truc1']:.3f} {c['ci_truc1']}, 5 trục {c['r_5truc_tb']:.3f} | PLS sv1 {h['pls_sv1']:.4g} "
          f"p {h['pls_p']:.4f}, r điểm {h['pls_r_diem']:.3f} | RV sửa đổi {h['rv_mod']:.4f} p {h['rv_p']:.4f}", flush=True)

# %% [markdown]
# ## Cell 7. Ghi kết quả và đối chiếu dự đoán
#
# Output chỉ có số gộp (tỉ lệ trích landmark, r giữ ra kèm khoảng tin cậy, thống kê PLS / RV kèm p), không có landmark hay đặc trưng của từng người.

# %%
print("[cell] 7. ghi kết quả và đối chiếu dự đoán", flush=True)
sh, cl = RES36["hinh_dang"], RES36["doi_chung_clip"]
P_CHECK = {
    "P1": DETECT >= 0.90,
    "P2": sh["cca"]["gop"]["r_truc1"] <= 0.15 and sh["cca"]["gop"]["ci_truc1"][1] < 0.25,
    "P3": sh["hoan_vi"]["pls_p"] < 0.01,
    "P4": sh["hoan_vi"]["rv_mod"] <= 0.02,
    "P5": cl["cca"]["gop"]["r_truc1"] >= 0.3 and cl["hoan_vi"]["pls_p"] < 0.001,
}
RES = {"smoke": SMOKE, "ti_le_trich_landmark": DETECT, "n_anh": len(jobs), "n_nguoi": {"hoc": len(TR["p"]), "do": len(HE["p"])},
       "ti_le_mong_mat": iris_desc, **RES36, "du_doan": {k: bool(v) for k, v in P_CHECK.items()}, "thoi_gian_s": round(time.time() - T0)}
(OUT / "morph_results.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps(RES["du_doan"], ensure_ascii=False), flush=True)
print(f"ALL CELLS OK [{time.time() - T0:.0f} s]", flush=True)
