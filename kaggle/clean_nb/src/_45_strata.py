# %% [markdown]
# ## Cell 6c. MORPHSTRATA-01: vì sao tầng nữ VoxCeleb2 có liên hệ hình dạng–giọng thấp
#
# Luật ghi trước ở `Experiment/MORPHSTRATA-01/README.md`. Cùng mô hình R3 của cell 6b (bỏ tuổi ước, CCA k = 5 học và đo trong
# từng tầng giới × nguồn). D1: rút các tầng khác xuống đúng cỡ của tầng nữ VoxCeleb2 rồi học lại. D2: rút lại có hoàn lại và học
# lại cả bốn tầng. D3: độ tin cậy chia đôi ảnh / đoạn giọng của biến chính tắc trục 1, r đã chỉnh suy giảm. D4: cùng phép với CLIP.
# D5: nghi sai nhãn giới (bộ dự đoán giới từ giọng và từ CLIP). D6: hiệp biến theo tầng. Output chỉ có số gộp.

# %%
print("[cell] 6c. MORPHSTRATA-01: vì sao tầng nữ VoxCeleb2 thấp", flush=True)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

t6c = time.time()
B45 = 40 if SMOKE else 500
srng = np.random.default_rng(SEED + 451)
VC2 = [s for s in SRCS if any(t in s.lower() for t in ("vox2", "vc2", "celeb"))]
assert len(VC2) == 1, f"không nhận ra nguồn VoxCeleb2 trong {SRCS}"
VC2 = VC2[0]
KEYS = [(g, s) for g in (True, False) for s in SRCS]
VF = (False, VC2)
NAME = {k: ("nam" if k[0] else "nu") + "|" + k[1] for k in KEYS}
print(f"  nguồn {SRCS}; tầng đích {NAME[VF]}; B = {B45}", flush=True)


def blocks(xname):
    """{tầng: khối học / đo sau khi bỏ tuổi (đúng residual(xname, False, True) của R3), kèm chỉ số người trong TR / HE}."""
    Xa, Va = residual(xname, False, True), residual("voice_z", False, True)
    out = {}
    for g in (True, False):
        it_all, ih_all = np.flatnonzero(TR["male"] == g), np.flatnonzero(HE["male"] == g)
        st, sh = TR["src"][it_all], HE["src"][ih_all]
        for s in SRCS:
            it, ih = st == s, sh == s
            out[(g, s)] = dict(xt=Xa[g][0][it], vt=Va[g][0][it], xh=Xa[g][1][ih], vh=Va[g][1][ih], it=it_all[it], ih=ih_all[ih])
    return out


def r1(b, it=None, ih=None):
    xt, vt, xh, vh = b["xt"], b["vt"], b["xh"], b["vh"]
    if it is not None:
        xt, vt = xt[it], vt[it]
    if ih is not None:
        xh, vh = xh[ih], vh[ih]
    m = fit_rcca(xt, vt, k=5)
    u, v = variates(m, xh, vh)
    return float(axis_r(u, v)[0]), m


BL = {"hinh_dang": blocks("shape_z"), "clip": blocks("clip_z")}
MIN45 = (10, 5) if SMOKE else (MIN_TR3, MIN_HE3)       # lượt thật: đúng ngưỡng 200 / 50 của R3
ok_keys = [k for k in KEYS if len(BL["hinh_dang"][k]["it"]) >= MIN45[0] and len(BL["hinh_dang"][k]["ih"]) >= MIN45[1]]
assert VF in ok_keys and len(ok_keys) >= 3, [NAME[k] for k in ok_keys]
others = [k for k in ok_keys if k != VF]
R45 = {"nguon_vc2": VC2, "B": B45, "tang": {}}
MOD45 = {}
for lab in BL:
    for k in ok_keys:
        r, m = r1(BL[lab][k])
        MOD45[(lab, k)] = m
        R45["tang"].setdefault(NAME[k], {"n_hoc": int(len(BL[lab][k]["it"])), "n_do": int(len(BL[lab][k]["ih"]))})[lab] = r
for k in ok_keys:
    t_ = R45["tang"][NAME[k]]
    print(f"  {NAME[k]}: học {t_['n_hoc']}, đo {t_['n_do']}, r trục 1 hình dạng {t_['hinh_dang']:.3f}, CLIP {t_['clip']:.3f}", flush=True)
rVF = R45["tang"][NAME[VF]]["hinh_dang"]

# D1: cỡ mẫu
lab = "hinh_dang"
n_t, n_h = len(BL[lab][VF]["it"]), len(BL[lab][VF]["ih"])
D1 = {}
for k in others:
    b = BL[lab][k]
    nt, nh = len(b["it"]), len(b["ih"])
    rs = np.array([r1(b, srng.choice(nt, min(n_t, nt), replace=False), srng.choice(nh, min(n_h, nh), replace=False))[0]
                   for _ in range(B45)])
    q = np.percentile(rs, [2.5, 50, 97.5])
    D1[NAME[k]] = {"n_hoc_rut": int(min(n_t, nt)), "n_do_rut": int(min(n_h, nh)), "p2_5": float(q[0]), "trung_vi": float(q[1]),
                   "p97_5": float(q[2]), "ti_le_lan_rut_le_rVF": float((rs <= rVF).mean())}
    print(f"  D1 {NAME[k]} rút xuống {min(n_t, nt)} / {min(n_h, nh)}: r trục 1 trung vị {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}], "
          f"tỉ lệ ≤ r(VF) {D1[NAME[k]]['ti_le_lan_rut_le_rVF']:.3f}", flush=True)
n_expl = sum(rVF >= D1[NAME[k]]["p2_5"] for k in others)
R45["D1"] = {"r_VF": rVF, "tang": D1, "so_tang_giai_thich": int(n_expl),
             "luat": "cỡ mẫu giải thích được mức thấp" if n_expl >= 2 else "cỡ mẫu không giải thích được"}

# D2: rút lại có hoàn lại, học lại cả bốn tầng
BOOT45 = {k: [] for k in ok_keys}
for _ in range(B45):
    for k in ok_keys:
        b = BL[lab][k]
        nt, nh = len(b["it"]), len(b["ih"])
        BOOT45[k].append(r1(b, srng.integers(0, nt, nt), srng.integers(0, nh, nh))[0])
BOOT45 = {k: np.array(v) for k, v in BOOT45.items()}
d_b = BOOT45[VF] - np.mean([BOOT45[k] for k in others], 0)
d_pt = rVF - float(np.mean([R45["tang"][NAME[k]][lab] for k in others]))
ci_d = np.percentile(d_b, [2.5, 97.5])
R45["D2"] = {"d": d_pt, "ci95": ci_d.round(4).tolist(),
             "cap": {NAME[k]: {"d": rVF - R45["tang"][NAME[k]][lab], "ci95": np.percentile(BOOT45[VF] - BOOT45[k], [2.5, 97.5]).round(4).tolist()}
                     for k in others},
             "ci95_r_tang": {NAME[k]: np.percentile(BOOT45[k], [2.5, 97.5]).round(4).tolist() for k in ok_keys},
             "luat": "VF thấp thật" if ci_d[1] < 0 else "không phân biệt được VF với ba tầng còn lại"}
print(f"  D2 d = r(VF) − TB ba tầng = {d_pt:+.3f} {R45['D2']['ci95']} → {R45['D2']['luat']}", flush=True)

# D3: độ tin cậy chia đôi của biến chính tắc trục 1
try:
    KM_T = {PERSON[k]["p"]: k for k in PERSON if k[0] == "hoc" and PERSON[k]["shapes"]}
    KM_H = {PERSON[k]["p"]: k for k in PERSON if k[0] == "do" and PERSON[k]["shapes"]}
    raw_T = np.stack([np.mean(PERSON[KM_T[int(p)]]["shapes"], 0) for p in TR["p"]])
    lcs_T = np.array([np.mean(PERSON[KM_T[int(p)]]["lcs"]) for p in TR["p"]])
    ALLO, chk = {}, 0.0
    for g in (True, False):
        mt = TR["male"] == g
        A_ = np.c_[np.ones(mt.sum()), lcs_T[mt]]
        ALLO[g] = np.linalg.lstsq(A_, raw_T[mt], rcond=None)[0]
        chk = max(chk, float(np.abs(raw_T[mt] - A_ @ ALLO[g] - TR["shape"][mt]).max()))
    PCA_S = PCA(n_components=min(N_PC_SHAPE, len(TR["shape"]) - 1), random_state=0).fit(TR["shape"])
    PCA_V = PCA(n_components=min(N_PC_VOICE, len(TR["voice"]) - 1), random_state=0).fit(TR["voice"])
    dz_s = float(np.abs(PCA_S.transform(TR["shape"]) - TR["shape_z"]).max())
    dz_v = float(np.abs(PCA_V.transform(TR["voice"]) - TR["voice_z"]).max())
    print(f"  D3 dựng lại chuỗi xử lý: lệch tăng trưởng {chk:.1e}, PCA hình dạng {dz_s:.1e}, PCA giọng {dz_v:.1e}", flush=True)
    assert chk < 1e-6 and dz_s < 1e-5 and dz_v < 1e-5, "không dựng lại được chuỗi xử lý của cell 5"
    AB = {}
    for name in ("shape_z", "voice_z"):
        AB[name] = {}
        for g in (True, False):
            mt = TR["male"] == g
            AB[name][g] = np.linalg.lstsq(covars(TR, AGE_T, False, True)[mt], TR[name][mt], rcond=None)[0]
    COV_H = covars(HE, AGE_H, False, True)
    D3 = {}
    for k in ok_keys:
        g = k[0]
        m = MOD45[(lab, k)]
        ih = [i for i in BL[lab][k]["ih"] if len(PERSON[KM_H[int(HE["p"][i])]]["shapes"]) >= 2
              and len(PERSON[KM_H[int(HE["p"][i])]]["voice"]) >= 2]
        ih = np.array(ih, int)
        UV = {}
        for half in (0, 1):
            S_, V_ = [], []
            for i in ih:
                P_ = PERSON[KM_H[int(HE["p"][i])]]
                raw = np.mean(P_["shapes"][half::2], 0)
                S_.append(raw - np.r_[1.0, np.mean(P_["lcs"][half::2])] @ ALLO[g])
                V_.append(np.concatenate([np.nanmean(FEAT[b]["aux"][P_["voice"][half::2]], 0) for b in VOICE36]))
            S_ = PCA_S.transform(np.stack(S_)) - COV_H[ih] @ AB["shape_z"][g]
            V_ = PCA_V.transform(np.stack(V_)) - COV_H[ih] @ AB["voice_z"][g]
            u_, v_ = variates(m, S_, V_)
            UV[half] = (u_[:, 0], v_[:, 0])
        full_u, full_v = variates(m, BL[lab][k]["xh"], BL[lab][k]["vh"])
        pos = {int(i): j for j, i in enumerate(BL[lab][k]["ih"])}
        sel = np.array([pos[int(i)] for i in ih])
        fu, fv = full_u[sel, 0], full_v[sel, 0]

        def stats(ix):
            ru = np.corrcoef(UV[0][0][ix], UV[1][0][ix])[0, 1]
            rv = np.corrcoef(UV[0][1][ix], UV[1][1][ix])[0, 1]
            su, sv = 2 * ru / (1 + ru), 2 * rv / (1 + rv)
            rs_ = np.corrcoef(fu[ix], fv[ix])[0, 1]
            return su, sv, rs_, rs_ / np.sqrt(su * sv) if su > 0 and sv > 0 else np.nan

        base = stats(np.arange(len(ih)))
        bs = np.array([stats(srng.integers(0, len(ih), len(ih))) for _ in range(1000 if not SMOKE else 50)])
        ci = lambda c: np.nanpercentile(bs[:, c], [2.5, 97.5]).round(4).tolist()
        D3[NAME[k]] = {"n": int(len(ih)), "rel_mat": float(base[0]), "ci_rel_mat": ci(0), "rel_giong": float(base[1]), "ci_rel_giong": ci(1),
                       "r_tap_con": float(base[2]), "r_chinh_suy_giam": float(base[3]), "ci_r_chinh": ci(3)}
        print(f"  D3 {NAME[k]} (n {len(ih)}): độ tin cậy mặt {base[0]:.3f} {ci(0)}, giọng {base[1]:.3f} {ci(1)}, "
              f"r tập con {base[2]:.3f}, r đã chỉnh {base[3]:.3f} {ci(3)}", flush=True)
    rs_star = [D3[NAME[k]]["r_chinh_suy_giam"] for k in others]
    if D3[NAME[VF]]["n"] < 30 or not np.isfinite(D3[NAME[VF]]["r_chinh_suy_giam"]):
        R45["D3"] = {"tang": D3, "luat": "không đo được (VF có dưới 30 người đo có ≥ 2 ảnh và ≥ 2 đoạn giọng)"}
    else:
        R45["D3"] = {"tang": D3, "luat": ("phần lớn do đo kém tin cậy" if D3[NAME[VF]]["r_chinh_suy_giam"] >= np.nanmin(rs_star)
                                       else "không do độ tin cậy đo") + ("" if R45["D2"]["luat"] == "VF thấp thật" else " (chỉ mô tả: D2 không thấp thật)")}
except Exception as e:                          # D3 hỏng không được làm mất các phần khác
    R45["D3"] = {"loi": repr(e)}
    print("  D3 lỗi:", repr(e), flush=True)

# D4: đối chứng CLIP
clip_vf = R45["tang"][NAME[VF]]["clip"]
clip_min = min(R45["tang"][NAME[k]]["clip"] for k in others)
R45["D4"] = {"clip_VF": clip_vf, "clip_min_tang_khac": clip_min,
             "luat": "vấn đề ở mức tầng, không riêng landmark" if clip_vf < clip_min - 0.10 else "riêng landmark / hình dạng"}
print(f"  D4 CLIP: VF {clip_vf:.3f}, tầng khác thấp nhất {clip_min:.3f} → {R45['D4']['luat']}", flush=True)

# D5: nghi sai nhãn giới (mô tả + độ nhạy)
flagT, flagH = {}, {}
for name in ("voice_z", "clip_z"):
    lr = LogisticRegression(max_iter=3000)
    pT = cross_val_predict(lr, TR[name], TR["male"], cv=5, method="predict_proba")[:, 1]
    pH = lr.fit(TR[name], TR["male"]).predict_proba(HE[name])[:, 1]
    flagT[name] = np.where(TR["male"], pT, 1 - pT) < 0.5
    flagH[name] = np.where(HE["male"], pH, 1 - pH) < 0.5
bothT, bothH = flagT["voice_z"] & flagT["clip_z"], flagH["voice_z"] & flagH["clip_z"]
D5 = {}
for k in ok_keys:
    ih = BL[lab][k]["ih"]
    D5[NAME[k]] = {"giong": float(flagH["voice_z"][ih].mean()), "clip": float(flagH["clip_z"][ih].mean()), "ca_hai": float(bothH[ih].mean())}
b = BL[lab][VF]
def r1_keep(b, kt, kh):                             # học lại khi bỏ người bị cờ; quá ít người còn lại thì không tính
    kt, kh = np.flatnonzero(kt), np.flatnonzero(kh)
    return r1(b, kt, kh)[0] if len(kt) >= 50 and len(kh) >= 30 else None


r_ex = r1_keep(b, ~bothT[b["it"]], ~bothH[b["ih"]])
r_exv = r1_keep(b, ~flagT["voice_z"][b["it"]], ~flagH["voice_z"][b["ih"]])
r_onlyv = {}
for k in ok_keys:                                   # r (mô hình tầng, không học lại) trên người đo có giọng khớp / lệch giới của nhãn
    bk, mk = BL[lab][k], MOD45[(lab, k)]
    uk, vk = variates(mk, bk["xh"], bk["vh"])
    fl = flagH["voice_z"][bk["ih"]]
    r_onlyv[NAME[k]] = {"n_lech": int(fl.sum()), "r_giong_khop": float(axis_r(uk[~fl], vk[~fl])[0]) if (~fl).sum() >= 5 else None,
                        "r_giong_lech": float(axis_r(uk[fl], vk[fl])[0]) if fl.sum() >= 5 else None}
R45["D5"] = {"ti_le_nghi_sai_nhan_do": D5, "r_VF_bo_nghi_sai": r_ex, "n_bo": {"hoc": int(bothT[b["it"]].sum()), "do": int(bothH[b["ih"]].sum())},
             "r_VF_bo_giong_lech_gioi": r_exv, "n_bo_giong_lech": {"hoc": int(flagT["voice_z"][b["it"]].sum()), "do": int(flagH["voice_z"][b["ih"]].sum())},
             "r_theo_giong_khop_lech": r_onlyv}
print(f"  D5 bỏ người có giọng lệch giới của nhãn (học lại): r(VF) {r_exv}; theo tầng {r_onlyv}", flush=True)
print(f"  D5 nghi sai nhãn (cả hai bộ) theo tầng: {{{', '.join(f'{n}: {v['ca_hai']:.3f}' for n, v in D5.items())}}}; "
      f"r(VF) khi bỏ: {r_ex}", flush=True)

# D6: hiệp biến theo tầng (người học + người đo)
from PIL import Image as _Img
LMP = {}
for j, (g_, k_, path) in enumerate(jobs):
    LMP.setdefault((g_, k_), []).append((path, LM[j]))


def person_cov(key, p):
    P_ = PERSON[key]
    yaw, roll, wid = [], [], []
    for path, L in LMP.get(key, []):
        try:
            wid.append(_Img.open(path).size[0])
        except Exception:
            pass
        if L is None:
            continue
        dx = L[263, 0] - L[33, 0]
        yaw.append(abs(L[1, 0] - (L[33, 0] + L[263, 0]) / 2) / max(abs(dx), 1e-6))
        roll.append(abs(np.degrees(np.arctan2(L[263, 1] - L[33, 1], dx))))
    n_try = len(LMP.get(key, []))
    return {"tuoi": float(AUX_AGE_P[p]), "log_kich_thuoc": float(np.mean(P_["lcs"])), "rong_anh": float(np.mean(wid)) if wid else np.nan,
            "yaw": float(np.mean(yaw)) if yaw else np.nan, "roll": float(np.mean(roll)) if roll else np.nan,
            "ti_le_trich": len(P_["shapes"]) / max(n_try, 1), "so_anh_trich": len(P_["shapes"]), "so_anh_video_A": len(P_["items"]), "so_doan_giong": len(P_["voice"]),
            "so_video_mat": len(FPV.get(p, {})), "so_video_giong": len(VPV.get(p, {}))}


COVS = {}
for grp, T_, KM in (("hoc", TR, KM_T if "KM_T" in dir() else None), ("do", HE, KM_H if "KM_H" in dir() else None)):
    if KM is None:
        KM = {PERSON[k]["p"]: k for k in PERSON if k[0] == grp and PERSON[k]["shapes"]}
    for i, p in enumerate(T_["p"]):
        COVS[(grp, i)] = person_cov(KM[int(p)], int(p))
D6 = {}
cov_names = list(next(iter(COVS.values())).keys())
for k in ok_keys:
    rows = [COVS[("hoc", int(i))] for i in BL[lab][k]["it"]] + [COVS[("do", int(i))] for i in BL[lab][k]["ih"]]
    D6[NAME[k]] = {c: {"tb": float(np.nanmean([r[c] for r in rows])), "dlc": float(np.nanstd([r[c] for r in rows])),
                       "thieu": float(np.mean([not np.isfinite(r[c]) for r in rows]))} for c in cov_names}
rows_vf = [COVS[("hoc", int(i))] for i in BL[lab][VF]["it"]] + [COVS[("do", int(i))] for i in BL[lab][VF]["ih"]]
rows_ot = [COVS[("hoc", int(i))] for k in others for i in BL[lab][k]["it"]] + [COVS[("do", int(i))] for k in others for i in BL[lab][k]["ih"]]
SMD = {}
for c in cov_names:
    a, o = np.array([r[c] for r in rows_vf], float), np.array([r[c] for r in rows_ot], float)
    sd = np.sqrt((np.nanvar(a) + np.nanvar(o)) / 2)
    SMD[c] = float((np.nanmean(a) - np.nanmean(o)) / sd) if sd > 0 else 0.0
R45["D6"] = {"tang": D6, "smd_VF_so_voi_ba_tang": SMD, "danh_dau": [c for c, v in SMD.items() if abs(v) >= 0.5]}
print("  D6 SMD của VF so với ba tầng:", {c: round(v, 2) for c, v in SMD.items()}, flush=True)

# D7: r theo số ảnh trích được của người đo (mô hình tầng, không học lại), CI rút lại người; hiệu nhóm ≥ 2 ảnh − nhóm 1 ảnh
D7 = {}
for k in ok_keys:
    bk, mk = BL[lab][k], MOD45[(lab, k)]
    uk, vk = variates(mk, bk["xh"], bk["vh"])
    nimg = np.array([COVS[("do", int(i))]["so_anh_trich"] for i in bk["ih"]])
    one, many = np.flatnonzero(nimg == 1), np.flatnonzero(nimg >= 2)
    row = {"n_1_anh": int(len(one)), "n_tu_2_anh": int(len(many))}
    if len(one) >= 10 and len(many) >= 10:
        r_a = lambda ix: axis_r(uk[ix], vk[ix])[0]
        bd = np.array([r_a(srng.choice(many, len(many))) - r_a(srng.choice(one, len(one))) for _ in range(1000 if not SMOKE else 50)])
        row.update({"r_1_anh": float(r_a(one)), "r_tu_2_anh": float(r_a(many)), "hieu": float(r_a(many) - r_a(one)),
                    "ci95_hieu": np.percentile(bd, [2.5, 97.5]).round(4).tolist()})
    D7[NAME[k]] = row
R45["D7"] = D7
print("  D7 r theo số ảnh:", D7, flush=True)

d3_ok = "tang" in R45["D3"]
P45 = {
    "P1": R45["D1"]["luat"] == "cỡ mẫu không giải thích được",
    "P2": R45["D2"]["ci95"][1] < 0,
    "P3": clip_vf >= clip_min - 0.10,
    "P4": bool(d3_ok and R45["D3"]["tang"][NAME[VF]]["rel_mat"] < min(R45["D3"]["tang"][NAME[k]]["rel_mat"] for k in others)),
    "P5": D5[NAME[VF]]["ca_hai"] <= 0.05,
}
R45["du_doan"] = {k: bool(v) for k, v in P45.items()}
R45["thoi_gian_s"] = round(time.time() - t6c)
(OUT / "morphstrata_results.json").write_text(json.dumps(R45, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(f"  luật: D1 {R45['D1']['luat']} | D2 {R45['D2']['luat']} | D3 {R45['D3'].get('luat', 'lỗi')} | D4 {R45['D4']['luat']}", flush=True)
print("  dự đoán:", R45["du_doan"], f"[{time.time() - t6c:.0f} s]", flush=True)

