# %% [markdown]
# ## Cell 6d. MORPHGATE-01: biến chính tắc hình dạng / giọng cho ảnh và đoạn giọng có nhãn của cặp OOF
#
# Luật ghi trước ở `Experiment/MORPHGATE-01/README.md`. Mô hình hình dạng–giọng chỉ học trên người phụ (chuỗi R0 của cell 5–6:
# Procrustes, bỏ tăng trưởng không đều trong từng giới, PCA 40 / 64, CCA k = 5 trong từng giới). Mỗi ảnh mặt có nhãn của cặp OOF
# (ô v4_en, en_ext, hi_ext): landmark, chồng lên hình trung bình của người phụ, biến chính tắc dưới cả hai mô hình giới; mỗi đoạn
# giọng: biến chính tắc dưới cả hai mô hình. Giới dùng để chọn mô hình là giới dự đoán từ CLIP (học trên người phụ), không dùng nhãn
# giới của người có nhãn. Output theo mục (không nhãn, không mã người); điểm cặp và bộ trộn tính ở máy.

# %%
print("[cell] 6d. MORPHGATE-01: biến chính tắc cho mục có nhãn của cặp OOF", flush=True)
from sklearn.linear_model import LogisticRegression

t6d = time.time()
TRI46 = pd.concat([pd.read_csv(find_file("oof_trials.csv"))] + [pd.read_csv(p) for p in find_all("oof_trials_hi.csv")], ignore_index=True)
TRI46 = TRI46[TRI46["cell"].isin(["v4_en", "en_ext", "hi_ext"])]
FACES46, VOICES46 = sorted(set(TRI46["face"])), sorted(set(TRI46["voice"]))
print(f"  cặp OOF {len(TRI46)} ({TRI46['cell'].value_counts().to_dict()}); ảnh khác nhau {len(FACES46)}, đoạn giọng {len(VOICES46)}", flush=True)
if SMOKE:
    grng = np.random.default_rng(SEED + 461)
    FACES46 = sorted(grng.choice(FACES46, min(300, len(FACES46)), replace=False).tolist())
    VOICES46 = sorted(grng.choice(VOICES46, min(300, len(VOICES46)), replace=False).tolist())

# 1. mô hình của người phụ: tăng trưởng không đều, PCA, CCA R0 trong từng giới (dựng lại đúng cell 5–6, kiểm lệch)
KM46 = {PERSON[k]["p"]: k for k in PERSON if k[0] == "hoc" and PERSON[k]["shapes"]}
raw_T46 = np.stack([np.mean(PERSON[KM46[int(p)]]["shapes"], 0) for p in TR["p"]])
lcs_T46 = np.array([np.mean(PERSON[KM46[int(p)]]["lcs"]) for p in TR["p"]])
ALLO46, chk46 = {}, 0.0
for g in (True, False):
    mt = TR["male"] == g
    A_ = np.c_[np.ones(mt.sum()), lcs_T46[mt]]
    ALLO46[g] = np.linalg.lstsq(A_, raw_T46[mt], rcond=None)[0]
    chk46 = max(chk46, float(np.abs(raw_T46[mt] - A_ @ ALLO46[g] - TR["shape"][mt]).max()))
PCA_S46 = PCA(n_components=min(N_PC_SHAPE, len(TR["shape"]) - 1), random_state=0).fit(TR["shape"])
PCA_V46 = PCA(n_components=min(N_PC_VOICE, len(TR["voice"]) - 1), random_state=0).fit(TR["voice"])
dz46 = max(float(np.abs(PCA_S46.transform(TR["shape"]) - TR["shape_z"]).max()),
           float(np.abs(PCA_V46.transform(TR["voice"]) - TR["voice_z"]).max()))
print(f"  dựng lại chuỗi của người phụ: lệch tăng trưởng {chk46:.1e}, PCA {dz46:.1e}", flush=True)
assert chk46 < 1e-6 and dz46 < 1e-5, "không dựng lại được chuỗi xử lý của cell 5"
CCA46 = {g: fit_rcca(TR["shape_z"][TR["male"] == g], TR["voice_z"][TR["male"] == g], k=5) for g in (True, False)}
for g in (True, False):                         # kiểm: r trục 1 trên phần đo của người phụ phải bằng cell 6
    mh = HE["male"] == g
    u_, v_ = variates(CCA46[g], HE["shape_z"][mh], HE["voice_z"][mh])
    print(f"  CCA R0 {'nam' if g else 'nữ'}: r trục 1 phần đo {axis_r(u_, v_)[0]:.3f} "
          f"(cell 6: {RES36['hinh_dang']['cca']['nam' if g else 'nu']['r_truc1']:.3f})", flush=True)
GEN46 = LogisticRegression(max_iter=3000).fit(TR["clip"], TR["male"])     # giới từ CLIP (khối PCA của notebook), học trên người phụ

# 2. ảnh mặt có nhãn: landmark, Procrustes lên hình trung bình của người phụ, biến chính tắc dưới hai mô hình giới
clip46 = read_rows(file_map("face", "clip", FACES46), len(FACES46), transform=lambda x: unit_project(x, FEAT["face:clip"]["pca"]),
                   out_dim=FEAT["face:clip"]["pca"]["basis"].shape[1])
okc = np.isfinite(clip46).all(1)
p_male46 = np.full(len(FACES46), np.nan)
p_male46[okc] = GEN46.predict_proba(clip46[okc])[:, 1]
t = time.time()
rows46 = []
for n_done, rel in enumerate(FACES46, 1):
    L = landmarks(str(TRAIN_BASE / rel))
    r = {"relpath": rel, "lm_ok": int(L is not None), "p_male_clip": float(p_male46[n_done - 1])}
    if L is not None:
        dx = L[263, 0] - L[33, 0]
        r["yaw"] = float(abs(L[1, 0] - (L[33, 0] + L[263, 0]) / 2) / max(abs(dx), 1e-6))
        r["roll"] = float(abs(np.degrees(np.arctan2(L[263, 1] - L[33, 1], dx))))
        Xi = L.astype(np.float64) - L.mean(0, keepdims=True)
        cs = np.sqrt((Xi ** 2).sum())
        Xi = rotate_to(Xi / cs, mean_shape)
        r["log_cs"] = float(np.log(cs))
        for g in (True, False):
            z = PCA_S46.transform((Xi.ravel() - np.r_[1.0, np.log(cs)] @ ALLO46[g])[None])[0]
            u = (z - CCA46[g]["mf"]) @ CCA46[g]["A"]
            for j in range(5):
                r[f"u_{'nam' if g else 'nu'}{j}"] = float(u[j])
    rows46.append(r)
    if n_done % 2000 == 0:
        print(f"  landmark có nhãn {n_done} / {len(FACES46)}, trích được {np.mean([x['lm_ok'] for x in rows46]):.3f} [{time.time() - t:.0f} s]", flush=True)
FACE46 = pd.DataFrame(rows46)
print(f"  ảnh có nhãn: {len(FACE46)}, trích được {FACE46['lm_ok'].mean():.3f}, có CLIP {okc.mean():.3f} [{time.time() - t:.0f} s]", flush=True)

# 3. đoạn giọng có nhãn: sam ‖ ecapa_btc (khối PCA của notebook), PCA 64 của người phụ, biến chính tắc dưới hai mô hình giới
vparts = []
for b in VOICE36:
    nm = b.split(":", 1)[1]
    vparts.append(read_rows(file_map("voice", nm, VOICES46), len(VOICES46), transform=lambda x, b=b: unit_project(x, FEAT[b]["pca"]),
                            out_dim=FEAT[b]["pca"]["basis"].shape[1]))
Vraw = np.concatenate([p if p is not None else np.full((len(VOICES46), FEAT[b]["pca"]["basis"].shape[1]), np.nan, np.float32)
                       for p, b in zip(vparts, VOICE36)], 1)
okv = np.isfinite(Vraw).all(1)
VOICE46 = pd.DataFrame({"relpath": VOICES46, "ok": okv.astype(int)})
zv = np.full((len(VOICES46), PCA_V46.n_components_), np.nan)
zv[okv] = PCA_V46.transform(Vraw[okv])
for g in (True, False):
    v = (zv - CCA46[g]["mv"]) @ CCA46[g]["B"]
    for j in range(5):
        VOICE46[f"v_{'nam' if g else 'nu'}{j}"] = v[:, j]
print(f"  đoạn giọng có nhãn: {len(VOICE46)}, có đủ khối {okv.mean():.3f}", flush=True)
FACE46.to_parquet(OUT / "morphgate_faces.parquet", index=False)
VOICE46.to_parquet(OUT / "morphgate_voices.parquet", index=False)
RES46 = {"n_cap": int(len(TRI46)), "n_anh": int(len(FACE46)), "ti_le_landmark": float(FACE46["lm_ok"].mean()), "ti_le_clip": float(okc.mean()),
         "n_giong": int(len(VOICE46)), "ti_le_giong_du_khoi": float(okv.mean()), "lech_dung_lai": [chk46, dz46], "thoi_gian_s": round(time.time() - t6d)}
print("  MORPHGATE-01 bước 1:", RES46, flush=True)

