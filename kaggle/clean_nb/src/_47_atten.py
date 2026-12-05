# %% [markdown]
# ## Cell 6c. ATTEN-01: độ tin cậy của một lần quan sát và chuỗi dự đoán EER
#
# Luật ghi trước ở `Experiment/ATTEN-01/README.md`. Trên người phần đo, mỗi ảnh (video A của cell 4, thêm tối đa 4 ảnh của một
# video B khác) và mỗi đoạn giọng (các video khác A) được chiếu lên 5 trục chính tắc đã học ở cell 6 (học trên trung bình người
# của phần học, trong từng giới). Phân rã phương sai lồng người > video > lần quan sát cho từng trục, rồi so ba mức: tương quan
# của người thật (bỏ hết sai số quan sát), của trung bình người như MORPHCTL-01 đo, và của một ảnh với một đoạn giọng.
# EER dự đoán bằng mô hình Gauss (cùng phép chấm cos 5 trục, 10 người sai cùng giới) và EER đo trực tiếp ở mức một lần quan sát.

# %%
print("[cell] 6c. ATTEN-01: độ tin cậy một lần quan sát", flush=True)
N_BOOT47, N_DRAW47, N_SIM47, N_NEG47 = (20, 2, 3, 10) if SMOKE else (300, 5, 20, 10)
arng = np.random.default_rng(SEED + 47)
VOICE_FEAT47 = lambda items: np.concatenate([FEAT[b]["aux"][items] for b in VOICE36], 1)

# 1. Ảnh video B của người phần đo (video có nhiều ảnh nhất trong các video khác A).
key_of = {g: {PERSON[k]["p"]: k for k in PERSON if k[0] == g} for g in ("hoc", "do")}
jobs_b = []
for k in [k for k in PERSON if k[0] == "do"]:
    P = PERSON[k]
    vids = {v: its for v, its in FPV.get(P["p"], {}).items() if v != P["a"]}
    if vids:
        b = max(vids, key=lambda v: len(vids[v]))
        P["b"], P["items_b"] = b, vids[b]
        for i in arng.choice(vids[b], min(N_IMG, len(vids[b])), replace=False):
            jobs_b.append((k, str(TRAIN_BASE / AUX_FACE["relpath"].iloc[int(i)])))
t = time.time()
for n_done, (k, path) in enumerate(jobs_b, 1):
    L = landmarks(path)
    if L is not None:
        x = L.astype(np.float64) - L.mean(0)
        cs = np.sqrt((x ** 2).sum())
        PERSON[k].setdefault("shapes_b", []).append(rotate_to(x / cs, mean_shape).ravel())
        PERSON[k].setdefault("lcs_b", []).append(np.log(cs))
    if n_done % 2000 == 0:
        print(f"  landmark video B {n_done} / {len(jobs_b)} [{time.time() - t:.0f} s]", flush=True)
print(f"video B: {len(jobs_b)} ảnh, người có ảnh B {sum(bool(PERSON[k].get('shapes_b')) for k in PERSON if k[0] == 'do')} "
      f"[{time.time() - t:.0f} s]", flush=True)


def shape_z(shapes, lcs, male):
    S = np.asarray(shapes) - np.c_[np.ones(len(lcs)), lcs] @ BETA47[male]
    return PCA47["shape"].transform(S)


def observations(T, group, block):
    """Quan sát đơn của từng người trong bảng T: mặt (khối `block`) và giọng, kèm chỉ số người và mã video."""
    face, voice = [], []
    for row, p in enumerate(T["p"]):
        P = PERSON[key_of[group][p]]
        male = bool(T["male"][row])
        if block == "shape":
            for vid, sh, lc in ((P["a"], P["shapes"], P["lcs"]), (P.get("b"), P.get("shapes_b", []), P.get("lcs_b", []))):
                if len(sh):
                    for z in shape_z(sh, lc, male):
                        face.append((row, vid, z))
        else:
            for vid, its in ((P["a"], P["items"]), (P.get("b"), P.get("items_b", []))):
                its = [i for i in its if FEAT["face:clip"]["aux_ok"][i]]
                if its:
                    its = list(arng.choice(its, min(8, len(its)), replace=False))
                    for z in PCA47["clip"].transform(FEAT["face:clip"]["aux"][its]):
                        face.append((row, vid, z))
        its = P["voice"]
        for i, z in zip(its, PCA47["voice"].transform(VOICE_FEAT47(its))):
            voice.append((row, AV_V[i], z))
    pack = lambda obs: (np.array([o[0] for o in obs]), np.array([str(o[1]) for o in obs]), np.stack([o[2] for o in obs]))
    return pack(face), pack(voice)


def nested(x, person, video, n_persons):
    """Ước lượng moment không cân bằng cho người > video > quan sát, mỗi cột của x. Trả về σ²P, σ²V, σ²E và bảng nhóm."""
    pv = pd.Series(person).astype(str) + "|" + pd.Series(video)
    codes, uniq = pd.factorize(pv)
    n_v = np.bincount(codes).astype(float)
    p_of_v = pd.Series(person).groupby(codes).first().to_numpy()
    mean_v = np.stack([np.bincount(codes, weights=x[:, j]) / n_v for j in range(x.shape[1])], 1)
    sE = ((x - mean_v[codes]) ** 2).sum(0) / max((n_v - 1).sum(), 1)
    m_p = np.bincount(p_of_v, minlength=n_persons).astype(float)
    inv_n_p = np.bincount(p_of_v, weights=1 / n_v, minlength=n_persons)
    mean_p = np.stack([np.bincount(p_of_v, weights=mean_v[:, j], minlength=n_persons) for j in range(x.shape[1])], 1) / np.maximum(m_p, 1)[:, None]
    multi = m_p[p_of_v] >= 2
    ss_v = ((mean_v - mean_p[p_of_v]) ** 2)[multi].sum(0)
    has = m_p >= 2
    sV = (ss_v - sE * ((1 - 1 / m_p[has]) * inv_n_p[has]).sum()) / max((m_p[has] - 1).sum(), 1)
    ok = m_p >= 1
    err_p = sV[None, :] / m_p[ok][:, None] + sE[None, :] * (inv_n_p[ok] / m_p[ok] ** 2)[:, None]
    sP = mean_p[ok].var(0, ddof=1) - err_p.mean(0)
    return {"sP": sP, "sV": sV, "sE": sE, "codes": codes, "n_v": n_v, "p_of_v": p_of_v, "m_p": m_p}


def mean_error(sV, sE, groups):
    """Sai số trung bình (theo người) của trung bình mà MORPHCTL-01 dùng: groups = danh sách số quan sát theo từng video."""
    return np.mean([sV * np.sum((np.array(n) / np.sum(n)) ** 2) + sE / np.sum(n) for n in groups], 0)


def weighted_r(fu, vu, f_person, v_person, n_persons):
    """Tương quan Pearson trên mọi cặp (ảnh, giọng) cùng người, mỗi người nặng như nhau."""
    nf, nv = np.bincount(f_person, minlength=n_persons), np.bincount(v_person, minlength=n_persons)
    ok = (nf > 0) & (nv > 0)
    sf = np.stack([np.bincount(f_person, weights=fu[:, j], minlength=n_persons) for j in range(fu.shape[1])], 1)
    sv = np.stack([np.bincount(v_person, weights=vu[:, j], minlength=n_persons) for j in range(vu.shape[1])], 1)
    w_f, w_v = 1 / np.maximum(nf, 1), 1 / np.maximum(nv, 1)
    mf = (sf[ok] * w_f[ok, None]).mean(0)            # trung bình có trọng số (mỗi người một phiếu)
    mv = (sv[ok] * w_v[ok, None]).mean(0)
    qf = np.stack([np.bincount(f_person, weights=(fu[:, j] - mf[j]) ** 2, minlength=n_persons) for j in range(fu.shape[1])], 1)
    qv = np.stack([np.bincount(v_person, weights=(vu[:, j] - mv[j]) ** 2, minlength=n_persons) for j in range(vu.shape[1])], 1)
    cov = ((sf[ok] * w_f[ok, None] - mf) * (sv[ok] * w_v[ok, None] - mv)).mean(0)
    return cov / np.sqrt((qf[ok] * w_f[ok, None]).mean(0) * (qv[ok] * w_v[ok, None]).mean(0))


def others(rng, n, i):
    """N_NEG47 chỉ số khác i trong range(n), không lặp."""
    j = rng.choice(n - 1, N_NEG47, replace=False)
    return j + (j >= i)


def sim_eer(r_by_gender, rng):
    """Mô hình Gauss: 5 trục độc lập, tương quan r, chấm cos, 10 người sai cùng giới; EER gộp hai giới."""
    out = []
    for rep in range(N_SIM47):
        ys, sc = [], []
        for r, n in r_by_gender:
            r = np.clip(np.asarray(r, float), -0.999, 0.999)
            u = rng.standard_normal((n, len(r)))
            v = r * u + np.sqrt(1 - r ** 2) * rng.standard_normal((n, len(r)))
            un, vn = unit_rows(u)[0], unit_rows(v)[0]
            for i in range(n):
                js = np.r_[i, others(rng, n, i)]
                ys += [1] + [0] * N_NEG47
                sc += list(vn[js] @ un[i])
        out.append(eer(np.array(sc), np.array(ys)))
    return float(np.mean(out)), float(np.std(out))


def pair_eer_mean(fz, vz, male, rng):
    ys, sc = [], []
    for g in (True, False):
        idx = np.flatnonzero(male == g)
        fu, vu = unit_rows(fz[idx])[0], unit_rows(vz[idx])[0]
        for a in range(len(idx)):
            js = np.r_[a, others(rng, len(idx), a)]
            ys += [1] + [0] * N_NEG47
            sc += list(vu[js] @ fu[a])
    return eer(np.array(sc), np.array(ys))


def pair_eer_single(F, V, male, rng):
    """Mỗi người N_DRAW47 lần: một quan sát mặt, một đoạn giọng của chính người đó ở video khác, mỗi người sai một đoạn ngẫu nhiên."""
    (fp, fv, fz), (vp, vv, vz) = F, V
    f_by = pd.Series(np.arange(len(fp))).groupby(fp).apply(np.asarray).to_dict()
    v_by = pd.Series(np.arange(len(vp))).groupby(vp).apply(np.asarray).to_dict()
    fu, vu = unit_rows(fz)[0], unit_rows(vz)[0]
    ys, sc = [], []
    for g in (True, False):
        people = np.array([p for p in np.flatnonzero(male == g) if p in f_by and p in v_by])
        for pos, p in enumerate(people):
            for _ in range(N_DRAW47):
                i = rng.choice(f_by[p])
                own = [j for j in v_by[p] if vv[j] != fv[i]]
                if not own:
                    continue
                negs = people[others(rng, len(people), pos)]
                js = [rng.choice(own)] + [rng.choice(v_by[q]) for q in negs]
                ys += [1] + [0] * N_NEG47
                sc += list(vu[js] @ fu[i])
    return eer(np.array(sc), np.array(ys))


RES47 = {"video_b": {"anh": len(jobs_b)}, "khoi": {}}
for xname, block in (("shape_z", "shape"), ("clip_z", "clip")):
    (fp, fv, fz), (vp, vv, vz) = observations(HE, "do", block)
    (tfp, _, tfz), (tvp, _, tvz) = observations(TR, "hoc", block)
    per_g, Fstd, Vstd = {}, [], []
    r_lists = {k: [] for k in ("mean", "true", "single_pred", "single_obs", "face_perfect", "voice_perfect")}
    um, vm = np.zeros((len(HE["p"]), 5)), np.zeros((len(HE["p"]), 5))
    for g in (True, False):
        mt, mh = TR["male"] == g, HE["male"] == g
        m = fit_rcca(TR[xname][mt], TR["voice_z"][mt], k=5)
        rows = np.flatnonzero(mh)
        n = len(rows)
        u_mean, v_mean = variates(m, HE[xname][mh], HE["voice_z"][mh])
        um[mh], vm[mh] = u_mean, v_mean
        remap = -np.ones(len(HE["p"]), int)
        remap[rows] = np.arange(n)
        kf, kv = remap[fp] >= 0, remap[vp] >= 0
        fpg, fvg, fu = remap[fp[kf]], fv[kf], (fz[kf] - m["mf"]) @ m["A"]
        vpg, vvg, vu = remap[vp[kv]], vv[kv], (vz[kv] - m["mv"]) @ m["B"]
        # độ lệch chuẩn của biến chính tắc ở mức một quan sát, đo trên người phần học (chuẩn hoá điểm cos mức đơn)
        tg_f, tg_v = TR["male"][tfp] == g, TR["male"][tvp] == g
        sd_f, sd_v = ((tfz[tg_f] - m["mf"]) @ m["A"]).std(0), ((tvz[tg_v] - m["mv"]) @ m["B"]).std(0)
        Fstd.append((fp[kf], fv[kf], fu / sd_f))
        Vstd.append((vp[kv], vv[kv], vu / sd_v))
        # theo từng người: chỉ số quan sát, số quan sát của video A trong trung bình người (cell 5), số đoạn giọng theo video
        f_by = pd.Series(np.arange(len(fpg))).groupby(fpg).apply(np.asarray).to_dict()
        v_by = pd.Series(np.arange(len(vpg))).groupby(vpg).apply(np.asarray).to_dict()
        Ps = [PERSON[key_of["do"][HE["p"][r]]] for r in rows]
        if block == "shape":
            nA = np.array([len(P["shapes"]) for P in Ps])
        else:
            nA = np.array([max(1, int(FEAT["face:clip"]["aux_ok"][P["items"]].sum())) for P in Ps])
        gv_p = [list(pd.Series(AV_V[P["voice"]]).value_counts().to_numpy()) for P in Ps]
        a_of = np.array([str(P["a"]) for P in Ps])
        empty = np.array([], int)

        def chain(sel):
            """Mọi đại lượng của chuỗi trên danh sách người `sel` (có thể lặp khi rút lại; mỗi bản sao là một người mới)."""
            fi = [f_by.get(p, empty) for p in sel]
            vi = [v_by.get(p, empty) for p in sel]
            fsel, vsel = np.concatenate(fi), np.concatenate(vi)
            fpn = np.repeat(np.arange(len(sel)), [len(x) for x in fi])
            vpn = np.repeat(np.arange(len(sel)), [len(x) for x in vi])
            Af = nested(fu[fsel], fpn, fvg[fsel], len(sel))
            Av = nested(vu[vsel], vpn, vvg[vsel], len(sel))
            rho1_f = Af["sP"] / (Af["sP"] + Af["sV"] + Af["sE"])
            rho1_v = Av["sP"] / (Av["sP"] + Av["sV"] + Av["sE"])
            rho_mf = Af["sP"] / (Af["sP"] + mean_error(Af["sV"], Af["sE"], [[nA[p]] for p in sel]))
            rho_mv = Av["sP"] / (Av["sP"] + mean_error(Av["sV"], Av["sE"], [gv_p[p] for p in sel]))
            r_m = axis_r(u_mean[sel], v_mean[sel])
            r_true = r_m / np.sqrt(np.clip(rho_mf * rho_mv, 1e-6, None))
            return dict(rho1_f=rho1_f, rho1_v=rho1_v, rho_mean_f=rho_mf, rho_mean_v=rho_mv, r_mean=r_m, r_true=r_true,
                        r_single_pred=r_true * np.sqrt(np.clip(rho1_f * rho1_v, 0, None)),
                        r_single_obs=weighted_r(fu[fsel], vu[vsel], fpn, vpn, len(sel)),
                        face_perfect=r_true * np.sqrt(np.clip(rho1_v, 0, None)), voice_perfect=r_true * np.sqrt(np.clip(rho1_f, 0, None)),
                        sP_f=Af["sP"], sV_f=Af["sV"], sE_f=Af["sE"], sP_v=Av["sP"], sV_v=Av["sV"], sE_v=Av["sE"])

        point = chain(np.arange(n))
        boots = [chain(arng.integers(0, n, n)) for _ in range(N_BOOT47)]
        diff = np.array([b["r_single_obs"].mean() - b["r_single_pred"].mean() for b in boots])
        has_b = np.zeros(n, bool)
        has_b[np.unique(fpg[fvg != a_of[fpg]])] = True
        per_g["nam" if g else "nu"] = {
            "n_do": int(n), "n_anh_mat": int(len(fpg)), "n_doan_giong": int(len(vpg)), "nguoi_co_video_B": int(has_b.sum()),
            **{k: np.round(v, 4).tolist() for k, v in point.items()},
            "ci95": {k: np.percentile([b[k] for b in boots], [2.5, 97.5], axis=0).round(4).tolist()
                     for k in ("rho1_f", "rho1_v", "r_true", "r_single_obs", "r_single_pred")},
            "diff_obs_pred_5truc": float(point["r_single_obs"].mean() - point["r_single_pred"].mean()),
            "diff_ci95": np.percentile(diff, [2.5, 97.5]).round(4).tolist()}
        for k in r_lists:
            r_lists[k].append((point[{"mean": "r_mean", "true": "r_true", "single_pred": "r_single_pred", "single_obs": "r_single_obs"}.get(k, k)], n))
    srng, prng = np.random.default_rng(SEED + 471), np.random.default_rng(SEED + 472)
    eers = {"sim_" + k: sim_eer(v, srng) for k, v in r_lists.items()}
    eers["obs_mean"] = pair_eer_mean(um, vm, HE["male"], prng)          # như MORPHCTL-01 (cos 5 biến của trung bình người)
    F_all = tuple(np.concatenate([f[i] for f in Fstd]) for i in range(3))
    V_all = tuple(np.concatenate([v[i] for v in Vstd]) for i in range(3))
    eers["obs_single"] = float(np.mean([pair_eer_single(F_all, V_all, HE["male"], prng) for _ in range(1 if SMOKE else 3)]))
    gap_true, gap_single = 50 - eers["sim_true"][0], 50 - eers["obs_single"]
    RES47["khoi"][block] = {"gioi": per_g, "eer": eers, "giu_lai": float(gap_single / gap_true) if gap_true > 0 else None}
    print(f"  {block}: EER trung bình người đo {eers['obs_mean']:.2f} / dự đoán {eers['sim_mean'][0]:.2f}; một lần quan sát đo "
          f"{eers['obs_single']:.2f} / dự đoán từ r đo {eers['sim_single_obs'][0]:.2f}, từ suy giảm {eers['sim_single_pred'][0]:.2f}; "
          f"người thật {eers['sim_true'][0]:.2f}; mặt hoàn hảo {eers['sim_face_perfect'][0]:.2f}, giọng hoàn hảo "
          f"{eers['sim_voice_perfect'][0]:.2f}; giữ lại {RES47['khoi'][block]['giu_lai']}", flush=True)
    for gname, d in per_g.items():
        print(f"    {gname}: ρ1 mặt {d['rho1_f']}, ρ1 giọng {d['rho1_v']}, r trung bình {d['r_mean']}, r thật {d['r_true']}, "
              f"r đơn đo {d['r_single_obs']} / dự đoán {d['r_single_pred']}; chênh {d['diff_obs_pred_5truc']:+.4f} {d['diff_ci95']}", flush=True)

A47 = RES47["khoi"]
RES47["luat"] = {
    "A1_chuoi_gauss_muc_don": {b: abs(A47[b]["eer"]["obs_single"] - A47[b]["eer"]["sim_single_obs"][0]) <= 2.0 for b in A47},
    "A2_cong_thuc_suy_giam": {b: all(abs(d["diff_obs_pred_5truc"]) <= 0.03 or d["diff_ci95"][0] <= 0 <= d["diff_ci95"][1]
                                     for d in A47[b]["gioi"].values()) for b in A47},
    "A3_giu_lai": {b: A47[b]["giu_lai"] for b in A47}}
print("luật:", RES47["luat"], flush=True)
json.dump(RES47, open(OUT / "atten_results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print(f"[done] ATTEN-01 [{time.time() - T0:.0f} s]", flush=True)
