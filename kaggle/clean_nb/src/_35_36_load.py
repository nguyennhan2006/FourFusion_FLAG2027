# %% [markdown]
# ## Cell 3. Nạp khối đặc trưng của người phụ và tuổi ước
#
# Chín khối đầu vào của LPCA, mỗi khối chuẩn hoá độ dài rồi chiếu PCA 128 chiều học trên cùng mẫu người phụ như notebook 34. Tuổi người phụ ước từ CLIP mặt bằng hồi quy ridge học trên người có nhãn. Mọi mảng của người phụ chỉ nằm trong bộ nhớ.

# %%
print("[cell] 3. nạp khối đặc trưng người phụ và tuổi ước", flush=True)
rng = np.random.default_rng(SEED + 2)
for _n in (N_GEOM, N_CKA):          # rút như notebook 33 / 34 để mẫu giảm chiều trùng
    _ = [rng.choice(N_LAB[k], min(_n, N_LAB[k]), replace=False) for k in ("face", "voice")]
PCA_FIT_IDX = {k: np.sort(rng.choice(len(AUX_ITEMS[k]), min(N_PCA_FIT, len(AUX_ITEMS[k])), replace=False)) for k in ("face", "voice")}
LOAD_FACE, LOAD_VOICE = LPCA_FACE, LPCA_VOICE
BLOCKS = [("face", n) for n in LOAD_FACE] + [("voice", n) for n in LOAD_VOICE]
FEAT = {}
for kind, name in BLOCKS:
    key, t = f"{kind}:{name}", time.time()
    fit_rel = AUX_ITEMS[kind]["relpath"].iloc[PCA_FIT_IDX[kind]].tolist()
    raw = read_rows(file_map(kind, name, fit_rel), len(fit_rel))
    fit_rows = unit_rows(raw)[0][np.isfinite(raw).all(1)] if raw is not None else None
    if fit_rows is None or len(fit_rows) < 4 * PCA_DIM:        # như notebook 34: chỉ xảy ra ở chạy thử, thêm mục có nhãn
        nl = N_LAB[kind]
        Ul, okl = unit_rows(read_rows(file_map(kind, name, ITEMS[kind]["relpath"].tolist()[:nl]), nl))
        fit_rows = Ul[okl] if fit_rows is None else np.vstack([fit_rows, Ul[okl]])
    Ufit = fit_rows
    pca = fit_pca(fit_rows, k=min(PCA_DIM, len(fit_rows) - 1))
    za = read_rows(file_map(kind, name, AUX_ITEMS[kind]["relpath"].tolist()), len(AUX_ITEMS[kind]),
                   transform=lambda x: unit_project(x, pca), out_dim=pca["basis"].shape[1])
    if za is None:
        za = np.full((len(AUX_ITEMS[kind]), pca["basis"].shape[1]), np.nan, np.float32)
    if not np.isfinite(za).all(1).any():                       # chỉ ở chạy thử: mẫu người phụ không có khối này
        print("  bỏ", key, "(không có mục người phụ)", flush=True)
        LOAD_FACE, LOAD_VOICE = [n for n in LOAD_FACE if key != f"face:{n}"], [n for n in LOAD_VOICE if key != f"voice:{n}"]
        continue
    FEAT[key] = {"aux": za, "aux_ok": np.isfinite(za).all(1), "pca": pca}
    print(f"  {key}: hợp lệ người phụ {FEAT[key]['aux_ok'].mean():.3f}, PCA giữ {pca['kept']:.3f} [{time.time() - t:.0f} s]", flush=True)
    del Ufit

clip_lab = read_rows(file_map("face", "clip", FACE_ITEMS["relpath"].tolist()), len(FACE_ITEMS),
                     transform=lambda x: unit_project(x, FEAT["face:clip"]["pca"]), out_dim=FEAT["face:clip"]["pca"]["basis"].shape[1])
face_age = read_rows(file_map("face", "age", FACE_ITEMS["relpath"].tolist()), len(FACE_ITEMS))
oka = np.isfinite(clip_lab).all(1) & np.isfinite(face_age[:, 0])
sc_age = StandardScaler().fit(clip_lab[oka])
age_model = RidgeCV(alphas=np.logspace(-1, 4, 16)).fit(sc_age.transform(clip_lab[oka]), face_age[oka, 0])
clip_aux = FEAT["face:clip"]
aux_age_item = np.full(len(AUX_FACE), np.nan)
aux_age_item[clip_aux["aux_ok"]] = age_model.predict(sc_age.transform(clip_aux["aux"][clip_aux["aux_ok"]]))
AUX_AGE_P = group_mean(aux_age_item[:, None], np.isfinite(aux_age_item), AUX_PIDX["face"], len(aux_persons))[0][:, 0]
AUX_SRC = np.array([p.split("|", 1)[0] for p in aux_persons])

FACE_KEYS = [f"face:{n}" for n in LOAD_FACE]
VOICE_KEYS = [f"voice:{n}" for n in LOAD_VOICE]


def stack(keys, rows):
    return np.concatenate([FEAT[k]["aux"][rows] for k in keys], 1)


FACE_OK = np.all([FEAT[k]["aux_ok"] for k in FACE_KEYS], 0)
VOICE_OK = np.all([FEAT[k]["aux_ok"] for k in VOICE_KEYS], 0)
AF_P, AF_V = AUX_PIDX["face"], AUX_FACE["video"].astype(str).to_numpy()
AV_P, AV_V = AUX_PIDX["voice"], AUX_VOICE["video"].astype(str).to_numpy()
print(f"mặt người phụ đủ khối {FACE_OK.mean():.3f}, giọng đủ khối {VOICE_OK.mean():.3f} | tuổi ước có ở "
      f"{np.isfinite(AUX_AGE_P).mean():.3f} người [{time.time() - T0:.0f} s]", flush=True)


def by_person_video(pidx, vid, ok):
    """{người: {video: [mục]}} cho các mục hợp lệ."""
    out = {}
    for i in np.flatnonzero(ok):
        out.setdefault(int(pidx[i]), {}).setdefault(vid[i], []).append(int(i))
    return out


FPV = by_person_video(AF_P, AF_V, FACE_OK)
VPV = by_person_video(AV_P, AV_V, VOICE_OK)


def inv_sqrt_sym(M):
    w, V = np.linalg.eigh(M)
    return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T


def fit_rcca(F, V, k=CCA_K, ridge=RIDGE):
    mf, mv = F.mean(0), V.mean(0)
    F0, V0 = F - mf, V - mv
    n = len(F)
    Cff, Cvv, Cfv = F0.T @ F0 / n, V0.T @ V0 / n, F0.T @ V0 / n
    Cff = Cff + ridge * np.trace(Cff) / len(Cff) * np.eye(len(Cff))
    Cvv = Cvv + ridge * np.trace(Cvv) / len(Cvv) * np.eye(len(Cvv))
    Wf, Wv = inv_sqrt_sym(Cff), inv_sqrt_sym(Cvv)
    U, S, Vt = np.linalg.svd(Wf @ Cfv @ Wv)
    k = min(k, len(S))
    return {"mf": mf, "mv": mv, "A": Wf @ U[:, :k], "B": Wv @ Vt.T[:, :k], "rho_train": S[:k]}


def variates(m, F, V):
    return (F - m["mf"]) @ m["A"], (V - m["mv"]) @ m["B"]


def axis_r(u, v):
    u, v = u - u.mean(0), v - v.mean(0)
    return (u * v).sum(0) / np.sqrt((u ** 2).sum(0) * (v ** 2).sum(0))

