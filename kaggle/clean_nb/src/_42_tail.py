# %% [markdown]
# # 42. ARCHDIV-01: hai đầu trên một thân chung có giữ được đa dạng không
#
# Notebook đo theo luật ghi trước ở `Experiment/ARCHDIV-01/README.md` (28/11). Hệ ghép 16.05 có lợi vì hai họ sai ở những cặp khác nhau: LPCA (tương phản, học trên người phụ) và ISPA (nguyên mẫu, học trên người có nhãn). Một kiến trúc đơn sẽ cho hai đầu kiểu đó dùng chung một thân. Câu hỏi: thân chung có làm hai đầu sai giống nhau không?
#
# Ba cấu hình: SEP (hai mô hình riêng, đối chứng), SH (một thân, hai đầu, loss = L_A + λ L_B, λ = 1 là nhánh quyết định) và hai nhánh λ = 0.3 / 3 để mô tả. Thước đo chính: tương quan hạng giữa hai đầu trên cặp đúng và cặp sai ở các ô cùng giới, và lợi khi cộng hai đầu.
#
# Phần đầu (cấu hình, bảng mục, cặp thử, công cụ, nạp đặc trưng) chép từ notebook 34. Chỉ dùng người train; không dùng dev hay dữ liệu Evaluation.
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`, `flag2027-r01-adapt-p`, `flag2027-r01-hindi-p`, `flag2027-r01-hindifeats-p`, `flag2027-r01-streams-p`. Một GPU T4. Đặt `SMOKE=1` để chạy thử trên CPU.

# %% [markdown]
# ## Cell 6. Dữ liệu cho hai đầu
#
# Đầu vào là chín khối của LPCA, mỗi khối trừ trung bình của người phụ rồi nhân căn số chiều (như notebook 37). Hàng học của đầu A là hàng mặt–giọng của người phụ phần học; hàng học của đầu B là hàng có nhãn (cùng người) của các fold học. Cặp thử của người phụ giữ ra (dương khác video, sai cùng giới) chỉ dùng để z-chuẩn hoá điểm mỗi đầu trước khi cộng, nên không có số nào lấy từ người có nhãn của fold thử.

# %%
print("[cell] 6. dữ liệu cho hai đầu", flush=True)
from scipy.stats import spearmanr as _spearman

KEYS_F, KEYS_V = list(F9), list(V9)
DROPOUT, WD, STEPS, BATCH_B = 0.5, 1e-4, 1000, 1024          # công thức đã chọn ở ATLAS-03
SEEDS, LAMS = [0, 1, 2], [1.0, 0.3, 3.0]
if SMOKE:
    STEPS, SEEDS, LAMS = 20, [0], [1.0]
AUX_MU = {k: np.nanmean(np.where(FEAT[k]["aux_ok"][:, None], FEAT[k]["aux"], np.nan), 0) for k in KEYS_F + KEYS_V}


def block_tensor(key, part):
    X = FEAT[key][part]
    ok = FEAT[key]["aux_ok"] if part == "aux" else FEAT[key]["ok"]
    T = np.where(ok[:, None], (np.nan_to_num(X) - AUX_MU[key]) * math.sqrt(X.shape[1]), 0).astype(np.float32)
    return torch.from_numpy(T).to(DEVICE)


def item_ok(keys, part):
    return np.all([FEAT[k]["aux_ok"] if part == "aux" else FEAT[k]["ok"] for k in keys], 0)


XF_AUX = torch.cat([block_tensor(k, "aux") for k in KEYS_F], 1)
XV_AUX = torch.cat([block_tensor(k, "aux") for k in KEYS_V], 1)
XF_LAB = torch.cat([block_tensor(k, "lab") for k in KEYS_F], 1)
XV_LAB = torch.cat([block_tensor(k, "lab") for k in KEYS_V], 1)
LAB_OK_F, LAB_OK_V = item_ok(KEYS_F, "lab"), item_ok(KEYS_V, "lab")
TRIAL_OK = LAB_OK_F[TF] & LAB_OK_V[TV]

keepA = KEEP_A["13"]
FI_A, VI_A, PID_A = (torch.as_tensor(np.asarray(a)[keepA], device=DEVICE) for a in (fiA, viA, pidA))

fiB, viB, foldB = rows_lab["fi"].to_numpy(), rows_lab["vi"].to_numpy(), rows_lab["fold"].to_numpy()
pB = PIDX["voice"][viB].astype(np.int64)
keepB = LAB_OK_F[fiB] & LAB_OK_V[viB] & (PIDX["face"][fiB] == pB)
FOLDS = sorted(np.unique(foldB))
print(f"hàng đầu A {int(keepA.sum())} | hàng đầu B {int(keepB.sum())}/{len(keepB)} | fold {FOLDS} | "
      f"cặp thử đủ khối {int(TRIAL_OK.sum())}/{len(TF)}", flush=True)

# cặp thử của người phụ giữ ra, như notebook 37
hrng = np.random.default_rng(SEED + 42)
okf_aux, okv_aux = item_ok(KEYS_F, "aux"), item_ok(KEYS_V, "aux")
fv, vv = AUX_FACE["video"].astype(str).to_numpy(), AUX_VOICE["video"].astype(str).to_numpy()
FPV, VPV = {}, {}
for i in np.flatnonzero(okf_aux & AUX_HELD[AUX_PIDX["face"]]):
    FPV.setdefault(int(AUX_PIDX["face"][i]), {}).setdefault(fv[i], []).append(int(i))
for i in np.flatnonzero(okv_aux & AUX_HELD[AUX_PIDX["voice"]]):
    VPV.setdefault(int(AUX_PIDX["voice"][i]), {}).setdefault(vv[i], []).append(int(i))
hp = np.array([p for p in FPV if p in VPV])
HF, HV, HY = [], [], []
for p in hp:
    cross = [(a, b) for a in FPV[p] for b in VPV[p] if a != b]
    if not cross:
        continue
    for _ in range(2):
        a, b = cross[hrng.integers(len(cross))]
        HF.append(int(hrng.choice(FPV[p][a])))
        HV.append(int(hrng.choice(VPV[p][b])))
        HY.append(1)
    cand = hp[(hp != p) & ((AUX_MALE[hp] == AUX_MALE[p]) | ~AUX_HAS_GENDER[p] | ~AUX_HAS_GENDER[hp])]
    for q in hrng.choice(cand, 2, replace=False):
        HF.append(int(hrng.choice([i for v in FPV[p].values() for i in v])))
        HV.append(int(hrng.choice([i for v in VPV[q].values() for i in v])))
        HY.append(0)
HF_t, HV_t, HY = torch.as_tensor(HF, device=DEVICE), torch.as_tensor(HV, device=DEVICE), np.array(HY)
print(f"cặp thử người phụ giữ ra: {len(HY)} ({HY.sum()} dương khác video)", flush=True)

# %% [markdown]
# ## Cell 7. Mô hình và vòng học
#
# Mỗi phía có một thân (tuyến tính 512, GELU, dropout) và một hoặc hai đầu (tuyến tính 128, chuẩn hoá độ dài). Đầu A học InfoNCE đối xứng trên lô người phụ, che ô cùng người. Đầu B học căn chỉnh nguyên mẫu: mỗi người có nhãn của các fold học có một nguyên mẫu, mặt và giọng của người đó cùng được kéo về nguyên mẫu bằng cross-entropy trên cos có hệ số tỉ lệ học được. SEP học riêng từng đầu (thân riêng); SH học cả hai đầu trên một thân, mỗi bước một lô cho mỗi loss.

# %%
print("[cell] 7. mô hình và vòng học", flush=True)


class Side(nn.Module):
    def __init__(self, d_in, heads):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d_in, MLP_HIDDEN), nn.GELU(), nn.Dropout(DROPOUT))
        self.heads = nn.ModuleDict({h: nn.Linear(MLP_HIDDEN, MLP_OUT) for h in heads})

    def forward(self, x, h):
        return Fnn.normalize(self.heads[h](self.trunk(x)), dim=1)


def train(heads, lam, seed, train_folds=None):
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE.type)
    gen.manual_seed(seed)
    mf, mv = Side(XF_AUX.shape[1], heads).to(DEVICE), Side(XV_AUX.shape[1], heads).to(DEVICE)
    params = [*mf.parameters(), *mv.parameters()]
    if "A" in heads:
        scale_a = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=DEVICE))
        params.append(scale_a)
        bs_a = min(MLP_BATCH, len(FI_A))
        eye = torch.eye(bs_a, dtype=torch.bool, device=DEVICE)
        tgt_a = torch.arange(bs_a, device=DEVICE)
    if "B" in heads:
        rows = np.flatnonzero(keepB & np.isin(foldB, train_folds))
        persons, y = np.unique(pB[rows], return_inverse=True)
        fi_b, vi_b = torch.as_tensor(fiB[rows], device=DEVICE), torch.as_tensor(viB[rows], device=DEVICE)
        y_b = torch.as_tensor(y, device=DEVICE)
        proto = nn.Parameter(0.01 * torch.randn(len(persons), MLP_OUT, device=DEVICE))
        scale_b = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=DEVICE))
        params += [proto, scale_b]
        bs_b = min(BATCH_B, len(rows))
    opt = torch.optim.AdamW(params, lr=MLP_LR, weight_decay=WD)
    mf.train()
    mv.train()
    for _ in range(STEPS):
        loss = 0.0
        if "A" in heads:
            b = torch.randint(0, len(FI_A), (bs_a,), generator=gen, device=DEVICE)
            zf, zv = mf(XF_AUX[FI_A[b]], "A"), mv(XV_AUX[VI_A[b]], "A")
            p = PID_A[b]
            logits = (scale_a.exp().clamp(max=100.0) * zf @ zv.T).masked_fill((p[:, None] == p[None, :]) & ~eye, float("-inf"))
            loss = loss + 0.5 * (Fnn.cross_entropy(logits, tgt_a) + Fnn.cross_entropy(logits.T, tgt_a))
        if "B" in heads:
            b = torch.randint(0, len(fi_b), (bs_b,), generator=gen, device=DEVICE)
            zf, zv = mf(XF_LAB[fi_b[b]], "B"), mv(XV_LAB[vi_b[b]], "B")
            pn = Fnn.normalize(proto, dim=1)
            s = scale_b.exp().clamp(max=100.0)
            lb = 0.5 * (Fnn.cross_entropy(s * zf @ pn.T, y_b[b]) + Fnn.cross_entropy(s * zv @ pn.T, y_b[b]))
            loss = loss + (lam if "A" in heads else 1.0) * lb
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    mf.eval()
    mv.eval()
    return mf, mv


@torch.no_grad()
def embed(side, X, h):
    return torch.cat([side(X[s:s + 16384], h) for s in range(0, len(X), 16384)])


@torch.no_grad()
def z_scores(mf, mv, h, rows):
    """cos của đầu h cho cặp thử `rows`, z-chuẩn hoá bằng điểm của chính đầu đó trên cặp thử người phụ giữ ra."""
    hs = (mf(XF_AUX[HF_t], h) * mv(XV_AUX[HV_t], h)).sum(1).double().cpu().numpy()
    ef, ev = embed(mf, XF_LAB, h), embed(mv, XV_LAB, h)
    tf_, tv_ = torch.as_tensor(TF[rows], device=DEVICE), torch.as_tensor(TV[rows], device=DEVICE)
    s = (ef[tf_] * ev[tv_]).sum(1).double().cpu().numpy()
    s = (s - hs.mean()) / hs.std()
    s[~TRIAL_OK[rows]] = np.nan
    return s, eer(hs, HY)

# %% [markdown]
# ## Cell 8. Học mọi cấu hình
#
# Mỗi seed: một mô hình A của SEP (không dùng người có nhãn, học một lần), năm mô hình B của SEP (mỗi fold một mô hình), và năm mô hình SH cho mỗi λ. Mỗi dòng in ra là một mô hình xong, kèm EER của nó trên cặp thử người phụ giữ ra để biết việc học không hỏng.

# %%
print("[cell] 8. học mọi cấu hình", flush=True)
t8 = time.time()
Z = {}                      # (cấu hình, đầu, seed) -> điểm z trên mọi cặp thử
ALL_ROWS = np.arange(len(TF))
for sd in SEEDS:
    mf, mv = train({"A"}, 0.0, sd)
    Z[("SEP", "A", sd)], h = z_scores(mf, mv, "A", ALL_ROWS)
    print(f"  seed {sd} SEP-A xong, EER người phụ giữ ra {h:.2f} [{time.time() - t8:.0f} s]", flush=True)
    configs = [("SEP", None)] + [(f"SH{lam:g}", lam) for lam in LAMS]
    for name, lam in configs:
        heads_here = ["B"] if name == "SEP" else ["A", "B"]
        for hh in heads_here:
            Z[(name, hh, sd)] = np.full(len(TF), np.nan)
        for g in FOLDS:
            te = np.flatnonzero(T_FOLD == g)
            mf, mv = train(set(heads_here), lam or 1.0, sd, train_folds=[f for f in FOLDS if f != g])
            msg = []
            for hh in heads_here:
                Z[(name, hh, sd)][te], h = z_scores(mf, mv, hh, te)
                msg.append(f"{hh} {h:.2f}")
        print(f"  seed {sd} {name} xong 5 fold (EER người phụ giữ ra fold cuối: {', '.join(msg)}) [{time.time() - t8:.0f} s]",
              flush=True)

# %% [markdown]
# ## Cell 9. Đa dạng, lợi V1 và phán quyết
#
# Với mỗi cấu hình và mỗi seed: ρ_g là trung bình tương quan hạng giữa hai đầu trên cặp đúng và cặp sai của bốn ô cùng giới; OOF4 của từng đầu và của tổng hai đầu; lợi V1 là OOF4 của đầu tốt hơn trừ OOF4 của tổng. Các số được lấy trung bình 3 seed. Phán quyết theo luật README §6 trên SH λ = 1.

# %%
print("[cell] 9. đa dạng, lợi V1, phán quyết", flush=True)
G4 = [("v4_en", "g"), ("en_ext", "g"), ("en_v2", "g"), ("hi_ext", "g")]
ALL8 = OOF4 + EXTRA_CELLS


def rho_cells(a, b, cells):
    vals = []
    for c in cells:
        ix = CELL_IDX.get(c)
        if ix is None:
            continue
        for y in (0, 1):
            m = ix[(LABEL[ix] == y) & np.isfinite(a[ix]) & np.isfinite(b[ix])]
            if len(m) > 10:
                vals.append(float(_spearman(a[m], b[m])[0]))
    return float(np.mean(vals)) if vals else float("nan")


CONFIGS = ["SEP"] + [f"SH{lam:g}" for lam in LAMS]
rows = []
for name in CONFIGS:
    for sd in SEEDS:
        a, b = Z[(name, "A", sd)], Z[(name, "B", sd)]          # SEP-A lưu dưới khoá ("SEP", "A", seed)
        s = a + b
        oa, ob, os_ = oof4(a), oof4(b), oof4(s)
        r = {"config": name, "seed": sd, "rho_g": rho_cells(a, b, G4), "rho_all8": rho_cells(a, b, ALL8),
             "OOF4_A": oa, "OOF4_B": ob, "OOF4_sum": os_, "V1_gain": min(oa, ob) - os_}
        r.update({f"sum {k}": v for k, v in cell_eers(s).items()})
        r.update({f"A {k}": v for k, v in cell_eers(a).items()})
        r.update({f"B {k}": v for k, v in cell_eers(b).items()})
        rows.append(r)
RUNS42 = pd.DataFrame(rows)
RUNS42.to_csv(OUT / "runs.csv", index=False)
MAIN = ["rho_g", "rho_all8", "OOF4_A", "OOF4_B", "OOF4_sum", "V1_gain"]
AGG = RUNS42.groupby("config")[MAIN].agg(["mean", "std"]).loc[CONFIGS]
print(AGG.round(3).to_string(), flush=True)
cellcols = [c for c in RUNS42.columns if c.startswith(("sum ", "A ", "B "))]
print(RUNS42.groupby("config")[cellcols].mean().loc[CONFIGS].T.round(2).to_string(), flush=True)

# điểm trung bình 3 seed của tổng: so SH λ = 1 với SEP, CI theo người
SUMAVG = {name: np.mean([Z[(name, "A", sd)] + Z[(name, "B", sd)] for sd in SEEDS], 0)
          for name in CONFIGS}
dec = "SH1"
lo, hi = delta_ci(SUMAVG[dec], SUMAVG["SEP"])
D_SH_SEP = {"OOF4_SH1_avgseed": oof4(SUMAVG[dec]), "OOF4_SEP_avgseed": oof4(SUMAVG["SEP"]),
            "delta": oof4(SUMAVG[dec]) - oof4(SUMAVG["SEP"]), "ci_lo": float(lo), "ci_hi": float(hi)}
print("tổng hai đầu (trung bình 3 seed), SH λ=1 − SEP:", {k: round(v, 3) for k, v in D_SH_SEP.items()}, flush=True)

m = AGG.xs("mean", axis=1, level=1)
rho_sh, v1_sh, v1_sep = float(m.loc[dec, "rho_g"]), float(m.loc[dec, "V1_gain"]), float(m.loc["SEP", "V1_gain"])
if rho_sh <= 0.87 and v1_sh >= max(0.3, 0.5 * v1_sep):
    VERDICT = "qua: cho làm bước 2"
elif rho_sh >= 0.95 or v1_sh < 0.1:
    VERDICT = "dừng hướng thân chung"
else:
    VERDICT = "chưa kết luận"
P_CHECK = {
    "P1": 0.55 <= float(m.loc["SEP", "rho_g"]) <= 0.85,
    "P2": rho_sh - float(m.loc["SEP", "rho_g"]) >= 0.05 and rho_sh <= 0.87,
    "P3": v1_sep >= 0.8,
    "P4": VERDICT.startswith("qua"),
    "P5": abs(float(m.loc[dec, "OOF4_sum"]) - float(m.loc["SEP", "OOF4_sum"])) <= 0.5,
    "P6": float(m.loc[dec, "OOF4_sum"]) > H7_OOF4 and float(m.loc["SEP", "OOF4_sum"]) > H7_OOF4,
}
print(f"SH λ=1: ρ_g {rho_sh:.3f}, lợi V1 {v1_sh:+.2f} (SEP {v1_sep:+.2f}) -> {VERDICT}", flush=True)
print("dự đoán:", P_CHECK, flush=True)

# %% [markdown]
# ## Cell 10. Lưu
#
# `archdiv_out/` giữ: bảng theo cấu hình và seed (`runs.csv`), điểm z của mọi đầu, cấu hình, seed trên mọi cặp thử có nhãn (`scores.npz`, kèm khoá cặp thử), và `summary.json` (bảng trung bình, phép so SH − SEP, phán quyết, dự đoán). Không có đặc trưng người phụ.

# %%
print("[cell] 10. lưu", flush=True)
np.savez_compressed(OUT / "scores.npz", key=trials["key"].astype(str).to_numpy(), cell=trials["cell"].astype(str).to_numpy(),
                    protocol=trials["protocol"].astype(str).to_numpy(), label=LABEL, fold=T_FOLD,
                    **{f"{c}|{h}|{sd}": v for (c, h, sd), v in Z.items()})
SUMMARY42 = {"smoke": SMOKE, "steps": STEPS, "seeds": SEEDS, "lams": LAMS, "dropout": DROPOUT, "wd": WD,
             "mean": {c: {k: float(m.loc[c, k]) for k in MAIN} for c in CONFIGS},
             "sd": {c: {k: float(AGG.xs("std", axis=1, level=1).loc[c, k]) for k in MAIN} for c in CONFIGS},
             "sum_SH1_minus_SEP": D_SH_SEP, "verdict": VERDICT, "du_doan": {k: bool(v) for k, v in P_CHECK.items()},
             "H7_OOF4": H7_OOF4, "thoi_gian_s": round(time.time() - T0)}
(OUT / "summary.json").write_text(json.dumps(SUMMARY42, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("đã lưu:", sorted(p.name for p in OUT.iterdir()), flush=True)
print(f"ALL CELLS OK [{time.time() - T0:.0f} s]", flush=True)
