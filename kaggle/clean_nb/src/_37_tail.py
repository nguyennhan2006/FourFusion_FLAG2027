# %% [markdown]
# # 37. ATLAS-03: thứ tự bỏ khối với bộ khớp phi tuyến đã chỉnh
#
# Notebook đo theo luật ghi trước ở `Experiment/ATLAS-03/README.md` (28/11). Notebook 34 (FEATATLAS-02) cho thấy thứ tự bỏ khối của mạng hai tháp không khớp thứ tự tuyến tính; tháp chạy công thức cố định, ít seed. Ở đây:
#
# - bước 1: chọn dropout, weight decay và số bước của tháp trên cặp thử của người phụ giữ ra (không nhìn người có nhãn);
# - bước 2: bỏ từng khối của J10 (chín khối LPCA cộng `sam100p`), mỗi lượt 5 seed, so với bộ khớp tuyến tính và bảng bỏ khối của hệ (ABL-01).
#
# Phần đầu (cấu hình, bảng mục, cặp thử, công cụ, nạp đặc trưng, bộ khớp tuyến tính) chép từ notebook 34, bỏ phần trích SpeechBrain. Không học gì cho hệ; chỉ dùng người train, không dùng dev hay dữ liệu Evaluation.
#
# Cần gắn: `flag2027-1354-traindev-p`, `flag2027-r01-feats-p`, `flag2027-r01-recog-p`, `flag2027-r01-adapt-p`, `flag2027-r01-hindi-p`, `flag2027-r01-hindifeats-p`, `flag2027-r01-streams-p`. Một GPU T4. Đặt `SMOKE=1` để chạy thử trên CPU.

# %% [markdown]
# ## Cell 6. Bước 1: chọn điều chuẩn của tháp trên người phụ giữ ra
#
# Lưới dropout {0.1, 0.3, 0.5} × weight decay {1e-4, 5e-2} × số bước {1 000, 3 000}, 2 seed mỗi điểm, trên J10. Thước đo: EER trên cặp thử của người phụ giữ ra (dương: mặt và giọng của cùng người ở hai video khác nhau; sai: người giữ ra khác cùng giới khi có nhãn giới).

# %%
print("[cell] 6. bước 1: chọn điều chuẩn của tháp trên người phụ giữ ra", flush=True)
J10F, J10V = list(F9), list(V9) + ["voice:sam100p"]
J10 = J10F + J10V
assert all(k in FEAT and "aux" in FEAT[k] for k in J10), [k for k in J10 if k not in FEAT]
GRID = [(d, w, s) for d in (0.1, 0.3, 0.5) for w in (1e-4, 5e-2) for s in (1000, 3000)]
GRID_SEEDS, LOBO5 = [0, 1], [0, 1, 2, 3, 4]
if SMOKE:
    GRID = [(d, w, s // 50) for d, w, s in GRID]
    GRID_SEEDS, LOBO5 = [0], [0, 1]
AUX_MU = {k: np.nanmean(np.where(FEAT[k]["aux_ok"][:, None], FEAT[k]["aux"], np.nan), 0) for k in J10}


def block_tensor(key, part):
    X = FEAT[key][part]
    ok = FEAT[key]["aux_ok"] if part == "aux" else FEAT[key]["ok"]
    T = np.where(ok[:, None], (np.nan_to_num(X) - AUX_MU[key]) * math.sqrt(X.shape[1]), 0).astype(np.float32)
    return torch.from_numpy(T).to(DEVICE)


GPU_AUX = {k: block_tensor(k, "aux") for k in J10}
GPU_LAB = {k: block_tensor(k, "lab") for k in J10}


def cat(keys, store, rows=None):
    return torch.cat([store[k] if rows is None else store[k][rows] for k in keys], 1)


def item_ok(keys, part):
    return np.all([FEAT[k]["aux_ok"] if part == "aux" else FEAT[k]["ok"] for k in keys], 0)


class Tower(nn.Module):
    def __init__(self, d_in, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, MLP_HIDDEN), nn.GELU(), nn.Dropout(dropout), nn.Linear(MLP_HIDDEN, MLP_OUT))

    def forward(self, x):
        return Fnn.normalize(self.net(x), dim=1)


def fit_towers(fsel, vsel, seed, dropout, wd, steps):
    Xf, Xv = cat(fsel, GPU_AUX), cat(vsel, GPU_AUX)
    keep = KEEP_A["13"]
    fi, vi, pid = fiA[keep], viA[keep], pidA[keep]
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE.type)
    gen.manual_seed(seed)
    tf, tv = Tower(Xf.shape[1], dropout).to(DEVICE), Tower(Xv.shape[1], dropout).to(DEVICE)
    scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=DEVICE))
    opt = torch.optim.AdamW([*tf.parameters(), *tv.parameters(), scale], lr=MLP_LR, weight_decay=wd)
    fi_t, vi_t, pid_t = (torch.as_tensor(np.asarray(a), device=DEVICE) for a in (fi, vi, pid))
    n = len(fi)
    bs = min(MLP_BATCH, n)
    eye = torch.eye(bs, dtype=torch.bool, device=DEVICE)
    target = torch.arange(bs, device=DEVICE)
    tf.train()
    tv.train()
    for _ in range(steps):
        b = torch.randint(0, n, (bs,), generator=gen, device=DEVICE)
        zf, zv = tf(Xf[fi_t[b]]), tv(Xv[vi_t[b]])
        p = pid_t[b]
        logits = (scale.exp().clamp(max=100.0) * zf @ zv.T).masked_fill((p[:, None] == p[None, :]) & ~eye, float("-inf"))
        loss = 0.5 * (Fnn.cross_entropy(logits, target) + Fnn.cross_entropy(logits.T, target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    tf.eval()
    tv.eval()
    return tf, tv


@torch.no_grad()
def embed(tower, X):
    return torch.cat([tower(X[s:s + 16384]) for s in range(0, len(X), 16384)])


def lab_scores(tf, tv, fsel, vsel):
    ef, ev = embed(tf, cat(fsel, GPU_LAB)), embed(tv, cat(vsel, GPU_LAB))
    s = (ef[torch.as_tensor(TF, device=DEVICE)] * ev[torch.as_tensor(TV, device=DEVICE)]).sum(1).double().cpu().numpy()
    s[~(item_ok(fsel, "lab")[TF] & item_ok(vsel, "lab")[TV])] = np.nan
    return s


# Cặp thử của người phụ giữ ra
hrng = np.random.default_rng(SEED + 37)
okf_aux, okv_aux = item_ok(J10F, "aux"), item_ok(J10V, "aux")
fv, vv = AUX_FACE["video"].astype(str).to_numpy(), AUX_VOICE["video"].astype(str).to_numpy()
FPV37, VPV37 = {}, {}
for i in np.flatnonzero(okf_aux & AUX_HELD[AUX_PIDX["face"]]):
    FPV37.setdefault(int(AUX_PIDX["face"][i]), {}).setdefault(fv[i], []).append(int(i))
for i in np.flatnonzero(okv_aux & AUX_HELD[AUX_PIDX["voice"]]):
    VPV37.setdefault(int(AUX_PIDX["voice"][i]), {}).setdefault(vv[i], []).append(int(i))
hp = np.array([p for p in FPV37 if p in VPV37])
HF, HV, HY = [], [], []
for p in hp:
    cross = [(a, b) for a in FPV37[p] for b in VPV37[p] if a != b]
    for _ in range(2 if cross else 0):
        a, b = cross[hrng.integers(len(cross))]
        HF.append(int(hrng.choice(FPV37[p][a])))
        HV.append(int(hrng.choice(VPV37[p][b])))
        HY.append(1)
    if cross:
        cand = hp[(hp != p) & ((AUX_MALE[hp] == AUX_MALE[p]) | ~AUX_HAS_GENDER[p] | ~AUX_HAS_GENDER[hp])]
        for q in hrng.choice(cand, 2, replace=False):
            HF.append(int(hrng.choice([i for v in FPV37[p].values() for i in v])))
            HV.append(int(hrng.choice([i for v in VPV37[q].values() for i in v])))
            HY.append(0)
HF, HV, HY = np.array(HF), np.array(HV), np.array(HY)
HF_t, HV_t = torch.as_tensor(HF, device=DEVICE), torch.as_tensor(HV, device=DEVICE)
print(f"cặp thử người phụ giữ ra: {len(HY)} ({HY.sum()} dương khác video, {len(hp)} người)", flush=True)


def held_eer(tf, tv, fsel, vsel):
    with torch.no_grad():
        ef = tf(cat(fsel, GPU_AUX, HF_t))
        ev = tv(cat(vsel, GPU_AUX, HV_t))
    return eer((ef * ev).sum(1).double().cpu().numpy(), HY)


t6 = time.time()
grid_rows = []
for d, w, st in GRID:
    for sd in GRID_SEEDS:
        tf, tv = fit_towers(J10F, J10V, sd, d, w, st)
        grid_rows.append({"dropout": d, "wd": w, "steps": st, "seed": sd, "held_EER": held_eer(tf, tv, J10F, J10V),
                          "OOF4_chi_mo_ta": oof4(lab_scores(tf, tv, J10F, J10V))})
    print(f"  dropout {d}, wd {w}, {st} bước: EER giữ ra {np.mean([r['held_EER'] for r in grid_rows[-len(GRID_SEEDS):]]):.2f} "
          f"[{time.time() - t6:.0f} s]", flush=True)
grid = pd.DataFrame(grid_rows)
grid.to_csv(OUT / "grid.csv", index=False)
g = grid.groupby(["dropout", "wd", "steps"], as_index=False)[["held_EER", "OOF4_chi_mo_ta"]].mean()
g = g.sort_values(["held_EER", "dropout", "wd", "steps"], ascending=[True, False, False, True]).reset_index(drop=True)
CHOSEN = dict(dropout=float(g.loc[0, "dropout"]), wd=float(g.loc[0, "wd"]), steps=int(g.loc[0, "steps"]))
print(g.round(3).to_string(index=False), "\nđiểm chọn:", CHOSEN, flush=True)

# %% [markdown]
# ## Cell 7. Bước 2: bỏ từng khối, 5 seed, so với bộ khớp tuyến tính
#
# J10 đầy đủ và mười lượt bỏ một khối với công thức đã chọn, mỗi lượt 5 seed; điểm của lượt là trung bình điểm 5 seed. Δ = OOF4(bỏ k) − OOF4(J10), dương nghĩa là khối có ích; khoảng tin cậy ghép cặp theo người mặt. Bộ khớp tuyến tính (tương quan chính tắc, chế độ A) làm cùng phép trên J10.

# %%
print("[cell] 7. bước 2: bỏ từng khối, 5 seed, so với bộ khớp tuyến tính", flush=True)
t7 = time.time()
PER_SEED = {}


def nl_lobo(name, fsel, vsel):
    PER_SEED[name] = {sd: lab_scores(*fit_towers(fsel, vsel, sd, **CHOSEN), fsel, vsel) for sd in LOBO5}
    return np.mean(list(PER_SEED[name].values()), 0)


sFull = nl_lobo("J10", J10F, J10V)
record("phi tuyến đã chỉnh", "A", "J10", sFull, extra={"kind": "J10"})
for k in J10:
    s = nl_lobo(f"bỏ {k}", [x for x in J10F if x != k], [x for x in J10V if x != k])
    r = record("phi tuyến đã chỉnh", "A", f"bỏ {k}", s, base=sFull, extra={"kind": "lobo", "block": k})
    dseed = [oof4(PER_SEED[f"bỏ {k}"][sd]) - oof4(PER_SEED["J10"][sd]) for sd in LOBO5]
    r["sd_delta_seed"] = float(np.std(dseed, ddof=1)) if len(dseed) > 1 else float("nan")
    print(f"  bỏ {k}: Δ {r['delta']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}], SD theo seed {r['sd_delta_seed']:.2f} "
          f"[{time.time() - t7:.0f} s]", flush=True)
_, sLin = lin_A(J10F, J10V)
record("tuyến tính", "A", "J10", sLin, extra={"kind": "J10"})
for k in J10:
    _, s = lin_A([x for x in J10F if x != k], [x for x in J10V if x != k])
    record("tuyến tính", "A", f"bỏ {k}", s, base=sLin, extra={"kind": "lobo", "block": k})
print(f"  J10 phi tuyến (trung bình {len(LOBO5)} seed) OOF4 {oof4(sFull):.2f}, theo seed "
      f"{[round(oof4(PER_SEED['J10'][sd]), 2) for sd in LOBO5]}; tuyến tính {oof4(sLin):.2f} [{time.time() - T0:.0f} s]", flush=True)

# %% [markdown]
# ## Cell 8. So thứ tự, đối chiếu dự đoán và lưu
#
# Spearman trên chín khối LPCA: Δ phi tuyến với Δ tuyến tính (ρ_lin), với bảng ABL-01 mức đầu H6 (ρ_abl); kèm tuyến tính với ABL-01 và bản trên tập khó HARDSRC. Output chỉ có số gộp: `grid.csv`, `runs.csv`, `summary.json`.

# %%
print("[cell] 8. so thứ tự, đối chiếu dự đoán và lưu", flush=True)
runs = pd.DataFrame(RUNS)
runs.to_csv(OUT / "runs.csv", index=False)
lobo = runs[runs["kind"] == "lobo"]
nl = lobo[lobo["matcher"] == "phi tuyến đã chỉnh"].set_index("block")
li = lobo[lobo["matcher"] == "tuyến tính"].set_index("block")
B9 = list(ABL_H6)
full_nl = runs[(runs["matcher"] == "phi tuyến đã chỉnh") & (runs["kind"] == "J10")].iloc[0]
full_li = runs[(runs["matcher"] == "tuyến tính") & (runs["kind"] == "J10")].iloc[0]
hard_nl = nl.loc[B9, "HARDSRC"] - full_nl["HARDSRC"]
hard_li = li.loc[B9, "HARDSRC"] - full_li["HARDSRC"]
abl = pd.Series(ABL_H6)[B9]
RHO = {"rho_lin": float(spearmanr(nl.loc[B9, "delta"], li.loc[B9, "delta"])[0]),
       "rho_abl": float(spearmanr(nl.loc[B9, "delta"], abl)[0]),
       "rho_lin_voi_abl": float(spearmanr(li.loc[B9, "delta"], abl)[0]),
       "rho_hardsrc_lin": float(spearmanr(hard_nl, hard_li)[0])}
print({k: round(v, 3) for k, v in RHO.items()}, flush=True)
print(pd.DataFrame({"phi_tuyen": nl["delta"], "ci_lo": nl["ci_lo"], "ci_hi": nl["ci_hi"], "sd_seed": nl["sd_delta_seed"],
                    "tuyen_tinh": li["delta"], "ABL_H6": pd.Series(ABL_H6)}).round(2).to_string(), flush=True)
sp = "voice:sam100p"
P_CHECK = {
    "P1": CHOSEN["dropout"] >= 0.3 or CHOSEN["wd"] >= 5e-2,
    "P2": float(full_nl["OOF4"]) <= 25.72,
    "P3": RHO["rho_lin"] >= 0.6,
    "P4": RHO["rho_abl"] >= 0.5,
    "P5": int((nl["delta"] >= 0).sum()) >= 6,
    "P6": abs(float(nl.loc[sp, "delta"])) <= 0.3,
}
RULE = {"bang_thay_theo_phi_tuyen": RHO["rho_lin"] >= 0.6 and RHO["rho_abl"] >= 0.5,
        "sam100p_vao_ung_vien": bool(nl.loc[sp, "delta"] > 0.3 and nl.loc[sp, "ci_lo"] > 0 and li.loc[sp, "delta"] > 0.3 and li.loc[sp, "ci_lo"] > 0)}
SUMMARY = {"smoke": SMOKE, "chosen": CHOSEN, "grid": g.to_dict("records"), "J10_phi_tuyen_OOF4": float(full_nl["OOF4"]),
           "J10_phi_tuyen_OOF4_theo_seed": [oof4(PER_SEED["J10"][sd]) for sd in LOBO5], "J10_tuyen_tinh_OOF4": float(full_li["OOF4"]),
           "n_khoi_delta_khong_am": int((nl["delta"] >= 0).sum()), **RHO, "du_doan": {k: bool(v) for k, v in P_CHECK.items()},
           "luat": RULE, "thoi_gian_s": round(time.time() - T0)}
(OUT / "summary.json").write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({"du_doan": SUMMARY["du_doan"], "luat": RULE}, ensure_ascii=False), flush=True)
print(f"ALL CELLS OK [{time.time() - T0:.0f} s]", flush=True)
