# %% [markdown]
# # 35. SESSION-01: khớp mặt–giọng là người hay là phiên ghi
#
# Notebook đo theo luật ghi trước ở `Experiment/SESSION-01/README.md` (28/11), chỉ trên người phụ VoxCeleb2 / VoxBlink (đã lọc giọng Bengali theo người), chia 90 % học / 10 % giữ ra như notebook 33 / 34:
#
# - bộ khớp tương quan chính tắc có điều chuẩn trên chín khối đầu vào của LPCA, học trên cặp cùng video (`M_cung`) hoặc cặp khác video (`M_khac`);
# - bảng 2 × 2: cặp dương cùng video / khác video, cặp sai không khớp / khớp giới, nguồn và tuổi ước;
# - eGeMAPS (openSMILE) trên đoạn giọng của người giữ ra: độ tin cậy giữa hai video và phần dự đoán được từ mặt.
#
# Không học gì cho hệ, không dùng dev hay dữ liệu Evaluation. Đặc trưng người phụ chỉ nằm trong bộ nhớ; output chỉ có thống kê gộp (VoxBlink cấm phân phối lại).
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`. CPU và Internet (cài openSMILE). Đặt `SMOKE=1` để chạy thử (3 000 người phụ).

# %% [markdown]
# ## Cell 4. Cặp học, cặp thử và bộ khớp
#
# Hai bộ khớp học trên cùng các mục mặt và cùng người của phần học; chỉ khác đoạn giọng ghép với ảnh: cùng video (`M_cung`) hoặc video khác của cùng người (`M_khac`). Ba cách chấm trên biến chính tắc đã chuẩn hoá theo phần học: cos, tích có trọng số ρ, và LLR Gauss theo từng trục.

# %%
print("[cell] 4. cặp học, cặp thử và bộ khớp", flush=True)
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
N_TRAIN, N_POS, N_NEG, MATCH_AGE, N_BOOT35, N_NULL = 150000, 4, 4, 5.0, 500, 200
if SMOKE:
    N_TRAIN, N_BOOT35, N_NULL = 20000, 50, 30
rng = np.random.default_rng(SEED + 35)


def other_video_voice(p, video):
    vids = [v for v in VPV.get(p, {}) if v != video]
    if not vids:
        return -1
    return int(rng.choice(VPV[p][vids[rng.integers(len(vids))]]))


ra = rows_aux[~rows_aux["held"].to_numpy()]
ra = ra[FACE_OK[ra["fi"].to_numpy()] & VOICE_OK[ra["vi"].to_numpy()]]
ra = ra.iloc[rng.permutation(len(ra))[: 3 * N_TRAIN]]
fi_tr, vi_same = ra["fi"].to_numpy(), ra["vi"].to_numpy()
vi_cross = np.array([other_video_voice(int(AF_P[f]), AF_V[f]) for f in fi_tr])
keep = np.flatnonzero(vi_cross >= 0)[:N_TRAIN]
fi_tr, vi_same, vi_cross = fi_tr[keep], vi_same[keep], vi_cross[keep]
F_tr = stack(FACE_KEYS, fi_tr)
print(f"cặp học: {len(fi_tr)} (cùng ảnh mặt cho hai bộ khớp), người {len(np.unique(AF_P[fi_tr]))}", flush=True)


def fit_matcher(V_tr):
    m = fit_rcca(F_tr, V_tr)
    u, v = variates(m, F_tr, V_tr)
    m["su"], m["sv"] = u.std(0), v.std(0)
    m["rho"] = np.clip(axis_r(u, v), -0.99, 0.99)
    return m


MATCHERS = {"M_cung": fit_matcher(stack(VOICE_KEYS, vi_same)), "M_khac": fit_matcher(stack(VOICE_KEYS, vi_cross))}
for k, m in MATCHERS.items():
    print(f"  {k}: ρ học trục 1–5 {np.round(m['rho'][:5], 3).tolist()}", flush=True)
del F_tr


def score_all(m, fi, vi):
    u, v = variates(m, stack(FACE_KEYS, fi), stack(VOICE_KEYS, vi))
    u, v, r = u / m["su"], v / m["sv"], m["rho"]
    cos = (u * v).sum(1) / np.sqrt((u ** 2).sum(1) * (v ** 2).sum(1))
    prod = (u * v * r).sum(1)
    llr = (-0.5 * np.log(1 - r ** 2) - (r ** 2 * (u ** 2 + v ** 2) - 2 * r * u * v) / (2 * (1 - r ** 2))).sum(1)
    return {"cos": cos, "tich": prod, "llr": llr}


# Cặp thử trên người giữ ra có ít nhất hai video
held_ok = [p for p in FPV if AUX_HELD[p] and p in VPV and len(set(FPV[p]) | set(VPV[p])) >= 2]
T = []                                # (mặt, giọng, người mặt, loại)
for p in held_ok:
    same_v = [v for v in FPV[p] if v in VPV[p]]
    for j in range(N_POS if same_v else 0):
        v = same_v[j % len(same_v)]
        T.append((int(rng.choice(FPV[p][v])), int(rng.choice(VPV[p][v])), p, "duong_cung"))
    pairs = [(a, b) for a in FPV[p] for b in VPV[p] if a != b]
    for j in range(N_POS if pairs else 0):
        a, b = pairs[rng.integers(len(pairs))]
        T.append((int(rng.choice(FPV[p][a])), int(rng.choice(VPV[p][b])), p, "duong_khac"))
held_arr = np.array(held_ok)
for p in held_ok:
    face_items = [i for v in FPV[p].values() for i in v]
    for q in rng.choice(held_arr[held_arr != p], N_NEG, replace=False):
        T.append((int(rng.choice(face_items)), int(rng.choice([i for v in VPV[q].values() for i in v])), p, "sai_khong_khop"))
    if AUX_HAS_GENDER[p] and np.isfinite(AUX_AGE_P[p]):
        cand = held_arr[(held_arr != p) & AUX_HAS_GENDER[held_arr] & (AUX_MALE[held_arr] == AUX_MALE[p]) &
                        (AUX_SRC[held_arr] == AUX_SRC[p]) & (np.abs(AUX_AGE_P[held_arr] - AUX_AGE_P[p]) <= MATCH_AGE)]
        for q in rng.choice(cand, min(N_NEG, len(cand)), replace=False):
            T.append((int(rng.choice(face_items)), int(rng.choice([i for v in VPV[q].values() for i in v])), p, "sai_khop"))
T = pd.DataFrame(T, columns=["fi", "vi", "p", "kind"])
KIND = T["kind"].to_numpy()
TP = T["p"].to_numpy()
SC = {m: score_all(MATCHERS[m], T["fi"].to_numpy(), T["vi"].to_numpy()) for m in MATCHERS}
print(f"người giữ ra dùng được {len(held_ok)} | cặp thử:", T["kind"].value_counts().to_dict(), f"[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 5. Bảng 2 × 2, khoảng tin cậy và phép hoán vị
#
# EER và AUC của từng ô {dương cùng / khác video} × {sai không khớp / khớp}. Hiệu giữa các ô tính khoảng tin cậy 95 % bằng rút lại người mặt (trọng số Poisson, 500 lần, cùng bộ mẫu cho mọi hiệu). Ô khó nhất (dương khác video, sai khớp) so với null: thay giọng của cặp dương bằng giọng của một người giữ ra khác cùng nguồn, giới, nhóm tuổi 10 năm.

# %%
print("[cell] 5. bảng 2 × 2, khoảng tin cậy và phép hoán vị", flush=True)


def sel(pos, neg):
    return np.flatnonzero((KIND == pos) | (KIND == neg))


def w_eer(s, y, w):
    o = np.argsort(-s)
    s, y, w = s[o], y[o], w[o]
    tp, fp = np.cumsum(w * y), np.cumsum(w * (1 - y))
    tpr, fpr = tp / tp[-1], fp / fp[-1]
    i = np.argmin(np.abs((1 - tpr) - fpr))
    return 100 * float(((1 - tpr[i]) + fpr[i]) / 2)


CELLS = [(a, b) for a in ("duong_cung", "duong_khac") for b in ("sai_khong_khop", "sai_khop")]
rows = []
for mname in MATCHERS:
    for sname in ("cos", "tich", "llr"):
        for pos, neg in CELLS:
            ix = sel(pos, neg)
            y = (KIND[ix] == pos).astype(int)
            rows.append({"bo_khop": mname, "cach_cham": sname, "duong": pos, "sai": neg, "n": len(ix),
                         "EER": eer(SC[mname][sname][ix], y), "AUC": float(roc_auc_score(y, SC[mname][sname][ix]))})
TABLE = pd.DataFrame(rows)
TABLE.to_csv(OUT / "session_2x2.csv", index=False)
print(TABLE.pivot_table(index=["bo_khop", "cach_cham"], columns=["duong", "sai"], values="EER").round(2).to_string(), flush=True)

CONTRASTS = {     # tên: (ô A, ô B), hiệu = EER(A) − EER(B); ô = (bộ khớp, cách chấm, dương, sai)
    "P1_khac_tru_cung_Mcung_llr": (("M_cung", "llr", "duong_khac", "sai_khong_khop"), ("M_cung", "llr", "duong_cung", "sai_khong_khop")),
    "P1_khac_tru_cung_Mkhac_llr": (("M_khac", "llr", "duong_khac", "sai_khong_khop"), ("M_khac", "llr", "duong_cung", "sai_khong_khop")),
    "P2_Mkhac_tru_Mcung_duongkhac": (("M_khac", "llr", "duong_khac", "sai_khong_khop"), ("M_cung", "llr", "duong_khac", "sai_khong_khop")),
    "P2_Mkhac_tru_Mcung_kho": (("M_khac", "llr", "duong_khac", "sai_khop"), ("M_cung", "llr", "duong_khac", "sai_khop")),
    "P3_khop_tru_khongkhop_Mcung": (("M_cung", "llr", "duong_khac", "sai_khop"), ("M_cung", "llr", "duong_khac", "sai_khong_khop")),
    "P3_khop_tru_khongkhop_Mkhac": (("M_khac", "llr", "duong_khac", "sai_khop"), ("M_khac", "llr", "duong_khac", "sai_khong_khop")),
    "P6_llr_tru_tich": (("M_cung", "llr", "duong_cung", "sai_khong_khop"), ("M_cung", "tich", "duong_cung", "sai_khong_khop")),
    "P6_tich_tru_cos": (("M_cung", "tich", "duong_cung", "sai_khong_khop"), ("M_cung", "cos", "duong_cung", "sai_khong_khop")),
    "P6_llr_tru_cos": (("M_cung", "llr", "duong_cung", "sai_khong_khop"), ("M_cung", "cos", "duong_cung", "sai_khong_khop")),
}


def cell_eer_w(c, w_person):
    m, s, pos, neg = c
    ix = sel(pos, neg)
    return w_eer(SC[m][s][ix], (KIND[ix] == pos).astype(float), w_person[TP[ix]])


ones = np.ones(len(aux_persons))
point = {k: cell_eer_w(a, ones) - cell_eer_w(b, ones) for k, (a, b) in CONTRASTS.items()}
boot = {k: [] for k in CONTRASTS}
brng = np.random.default_rng(SEED + 351)
for _ in range(N_BOOT35):
    w = brng.poisson(1.0, len(aux_persons)).astype(float)
    for k, (a, b) in CONTRASTS.items():
        boot[k].append(cell_eer_w(a, w) - cell_eer_w(b, w))
CI = {k: {"diem": point[k], "ci_duoi": float(np.percentile(boot[k], 2.5)), "ci_tren": float(np.percentile(boot[k], 97.5))}
      for k in CONTRASTS}
for k, v in CI.items():
    print(f"  {k}: {v['diem']:+.2f} [{v['ci_duoi']:+.2f}, {v['ci_tren']:+.2f}]", flush=True)

# Null cho ô dương khác video × sai khớp
pos_ix = np.flatnonzero(KIND == "duong_khac")
neg_ix = np.flatnonzero(KIND == "sai_khop")
age_bin = np.where(np.isfinite(AUX_AGE_P), np.floor(np.nan_to_num(AUX_AGE_P) / 10), -1)
stratum = {p: (AUX_SRC[p], bool(AUX_MALE[p]) if AUX_HAS_GENDER[p] else None, age_bin[p]) for p in held_ok}
by_stratum = {}
for p, st in stratum.items():
    by_stratum.setdefault(st, []).append(p)
voice_any = {p: [i for v in VPV[p].values() for i in v] for p in held_ok}
NULL = {}
for mname in MATCHERS:
    s_neg = SC[mname]["llr"][neg_ix]
    real = float(roc_auc_score(np.r_[np.ones(len(pos_ix)), np.zeros(len(neg_ix))], np.r_[SC[mname]["llr"][pos_ix], s_neg]))
    nrng = np.random.default_rng(SEED + 352)
    vals = []
    for _ in range(N_NULL):
        perm = {}
        for st, ps in by_stratum.items():
            for p, q in zip(ps, nrng.permutation(ps)):
                perm[p] = q
        vi_null = np.array([int(nrng.choice(voice_any[perm[p]])) for p in TP[pos_ix]])
        s_pos = score_all(MATCHERS[mname], T["fi"].to_numpy()[pos_ix], vi_null)["llr"]
        vals.append(roc_auc_score(np.r_[np.ones(len(pos_ix)), np.zeros(len(neg_ix))], np.r_[s_pos, s_neg]))
    vals = np.array(vals)
    NULL[mname] = {"auc_that": real, "auc_null_tb": float(vals.mean()), "auc_null_p95": float(np.percentile(vals, 95)),
                   "p": float((1 + (vals >= real).sum()) / (1 + len(vals)))}
    print(f"  null {mname}: AUC thật {real:.4f}, null trung bình {vals.mean():.4f}, p {NULL[mname]['p']:.4f}", flush=True)
print(f"[{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 6. eGeMAPS: độ tin cậy giữa hai video và phần dự đoán được từ mặt
#
# openSMILE eGeMAPSv02 (88 chiều mức câu nói) trên 2 video × 2 đoạn giọng của tối đa 2 000 người giữ ra. ICC(1) giữa trung bình của hai video, từng chiều. Mặt → eGeMAPS: ridge từ ba khối mặt (trung bình ảnh của video a) tới 10 thành phần chính của eGeMAPS, 5 phần theo người; đích là đoạn giọng cùng video a hoặc video b.

# %%
print("[cell] 6. eGeMAPS: độ tin cậy giữa hai video và phần dự đoán được từ mặt", flush=True)
import subprocess, sys
from concurrent.futures import ProcessPoolExecutor
try:
    import opensmile
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "opensmile"], check=True)
    import opensmile
import soundfile as sf
N_EG_PERSONS = 100 if SMOKE else 2000
F0_NAME = "F0semitoneFrom27.5Hz_sma3nz_amean"


def find_media_base(split):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, split, "split_tables"))
            if hits:
                return Path(hits[0]).parent.parent
    raise FileNotFoundError(f"không thấy {split}/split_tables: hãy gắn dataset flag2027-1354-traindev-p")


TRAIN_BASE = find_media_base("train")
_SMILE = {}


def egemaps(rel):
    if "s" not in _SMILE:
        _SMILE["s"] = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    try:
        wave, rate = sf.read(str(TRAIN_BASE / rel), dtype="float32", always_2d=True)
        wave = wave.mean(1)
        if len(wave) < rate // 2 or not np.isfinite(wave).all():
            return None
        return _SMILE["s"].process_signal(wave, rate).to_numpy()[0].astype(np.float32)
    except Exception:
        return None


erng = np.random.default_rng(SEED + 353)
eg_persons = [p for p in held_ok if len(VPV[p]) >= 2]
eg_persons = [eg_persons[i] for i in np.sort(erng.choice(len(eg_persons), min(N_EG_PERSONS, len(eg_persons)), replace=False))]
plan = []                              # (người, video a, video b, [đoạn a], [đoạn b])
for p in eg_persons:
    vids = sorted(VPV[p], key=lambda v: (-(v in FPV[p]), -len(VPV[p][v]), v))[:2]
    a, b = vids
    plan.append((p, a, b, list(erng.choice(VPV[p][a], min(2, len(VPV[p][a])), replace=False)),
                 list(erng.choice(VPV[p][b], min(2, len(VPV[p][b])), replace=False))))
clips = sorted({int(i) for row in plan for i in row[3] + row[4]})
rels = AUX_VOICE["relpath"].iloc[clips].tolist()
t = time.time()
with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
    feats = list(ex.map(egemaps, rels, chunksize=16))
EG_NAMES = list(opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                feature_level=opensmile.FeatureLevel.Functionals).feature_names)
EG = {c: f for c, f in zip(clips, feats) if f is not None}
print(f"eGeMAPS: {len(EG)}/{len(clips)} đoạn trích được, {len(EG_NAMES)} chiều [{time.time() - t:.0f} s]", flush=True)

allx = np.stack(list(EG.values()))
eg_mu, eg_sd = allx.mean(0), allx.std(0) + 1e-6


def vmean(items):
    x = [EG[int(i)] for i in items if int(i) in EG]
    return (np.mean(x, 0) - eg_mu) / eg_sd if x else None


pairs_ab = [(p, a, b, vmean(ia), vmean(ib)) for p, a, b, ia, ib in plan]
pairs_ab = [r for r in pairs_ab if r[3] is not None and r[4] is not None]
XA, XB = np.stack([r[3] for r in pairs_ab]), np.stack([r[4] for r in pairs_ab])
rowm = (XA + XB) / 2
msb = 2 * rowm.var(0, ddof=1)
msw = ((XA - rowm) ** 2 + (XB - rowm) ** 2).sum(0) / len(XA)
ICC = (msb - msw) / (msb + msw)
icc_df = pd.DataFrame({"chieu": EG_NAMES, "icc1": ICC}).sort_values("icc1", ascending=False)
icc_df.to_csv(OUT / "egemaps_icc.csv", index=False)
f0_icc = float(ICC[EG_NAMES.index(F0_NAME)])
print(f"ICC(1) giữa hai video trên {len(XA)} người: trung vị {np.median(ICC):.3f}, F0 trung bình {f0_icc:.3f}", flush=True)
print(icc_df.head(8).round(3).to_string(index=False), flush=True)

# Mặt → eGeMAPS
pca_eg = PCA(n_components=10, random_state=0).fit(allx / eg_sd - eg_mu / eg_sd)
rows_face = [(p, a, ya, yb) for p, a, b, ya, yb in pairs_ab if a in FPV[p]]
Xf = np.stack([stack(FACE_KEYS, np.array(FPV[p][a])).mean(0) for p, a, _, _ in rows_face])
Ya = pca_eg.transform(np.stack([r[2] for r in rows_face]))
Yb = pca_eg.transform(np.stack([r[3] for r in rows_face]))
kf = KFold(5, shuffle=True, random_state=0)
R2 = {}
for name, Y in (("cung_video", Ya), ("khac_video", Yb)):
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-1, 5, 13)), StandardScaler().fit_transform(Xf), Y, cv=kf)
    per = np.array([r2_score(Y[:, j], pred[:, j]) for j in range(Y.shape[1])])
    R2[name] = {"r2_tb": float(per.mean()), "r2_theo_phuong_sai": float(r2_score(Y, pred, multioutput="variance_weighted")),
                "r2_tung_thanh_phan": np.round(per, 4).tolist()}
    print(f"  mặt → eGeMAPS {name}: R² trung bình {per.mean():.4f}, theo phương sai {R2[name]['r2_theo_phuong_sai']:.4f}", flush=True)
print(f"người có ảnh ở video a: {len(rows_face)} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 7. Ghi kết quả và đối chiếu dự đoán
#
# Output chỉ có số gộp: bảng 2 × 2, các hiệu kèm khoảng tin cậy, null, ICC từng chiều eGeMAPS (không có giá trị của từng người), R² mặt → eGeMAPS.

# %%
print("[cell] 7. ghi kết quả và đối chiếu dự đoán", flush=True)
P_CHECK = {
    "P1": CI["P1_khac_tru_cung_Mcung_llr"]["diem"] >= 1.0 and CI["P1_khac_tru_cung_Mcung_llr"]["ci_duoi"] > 0,
    "P2": 0 < -CI["P2_Mkhac_tru_Mcung_duongkhac"]["diem"] < 1.0,
    "P3": CI["P3_khop_tru_khongkhop_Mcung"]["diem"] >= 8 and NULL["M_cung"]["auc_that"] > 0.5 and NULL["M_cung"]["p"] < 0.005,
    "P4": float(np.median(ICC)) < 0.5 and f0_icc > 0.6,
    "P5": R2["khac_video"]["r2_tb"] < R2["cung_video"]["r2_tb"] and R2["khac_video"]["r2_tb"] <= 0.08,
    "P6": abs(CI["P6_llr_tru_tich"]["diem"]) <= 0.3 and CI["P6_tich_tru_cos"]["diem"] < 0 and CI["P6_llr_tru_cos"]["diem"] < 0,
}
RES = {"smoke": SMOKE, "n_cap_hoc": int(len(fi_tr)), "n_nguoi_giu_ra": len(held_ok), "cap_thu": T["kind"].value_counts().to_dict(),
       "rho_hoc": {k: np.round(m["rho"][:10], 4).tolist() for k, m in MATCHERS.items()},
       "bang_2x2": TABLE.to_dict("records"), "hieu": CI, "null_o_kho": NULL,
       "egemaps": {"n_nguoi": int(len(XA)), "n_doan": len(EG), "icc_trung_vi": float(np.median(ICC)), "icc_f0_tb": f0_icc,
                   "icc_tu_phan_vi": np.percentile(ICC, [10, 25, 50, 75, 90]).round(4).tolist(),
                   "mat_sang_egemaps": R2, "n_nguoi_co_anh": len(rows_face)},
       "du_doan": {k: bool(v) for k, v in P_CHECK.items()}, "thoi_gian_s": round(time.time() - T0)}
(OUT / "session_results.json").write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps(RES["du_doan"], ensure_ascii=False), flush=True)
print(f"ALL CELLS OK [{time.time() - T0:.0f} s]", flush=True)
