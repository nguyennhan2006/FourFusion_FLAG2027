# %% [markdown]
# ## Cell 6b. MORPHCTL-01: bỏ nguồn và tuổi, CCA trong từng tầng, phép thử theo cặp
#
# Luật ghi trước ở `Experiment/MORPHCTL-01/README.md`. Mọi hiệu chỉnh học trên phần học (trong từng giới) rồi áp cho phần đo:
# R0 như cell 6; R1 bỏ nguồn (biến giả VoxCeleb2 / VoxBlink); R2 bỏ nguồn + tuổi ước (tuổi, tuổi²) ở cả hai phía; R3 bỏ tuổi rồi
# học và đo CCA trong từng tầng giới × nguồn. Phép thử theo cặp: trên phần đo,
# cặp đúng = hình dạng / CLIP của người với giọng của chính người đó (video khác), cặp sai = giọng của 10 người khác cùng giới; điểm = cos
# giữa 5 biến chính tắc; EER của hình dạng, CLIP và tổng hai cos, CI theo người.

# %%
print("[cell] 6b. MORPHCTL-01: bỏ nguồn và tuổi", flush=True)
SRCS = sorted(set(TR["src"]))


def fill_age(T):
    a = AUX_AGE_P[T["p"]].astype(np.float64)
    for g in (True, False):
        m = T["male"] == g
        ref = np.nanmean(AUX_AGE_P[TR["p"][TR["male"] == g]])
        a[m & ~np.isfinite(a)] = ref
    return a


AGE_T, AGE_H = fill_age(TR), fill_age(HE)
print(f"  tuổi ước: phần học thiếu {np.mean(~np.isfinite(AUX_AGE_P[TR['p']])):.3f}, phần đo thiếu "
      f"{np.mean(~np.isfinite(AUX_AGE_P[HE['p']])):.3f}; nguồn {SRCS}", flush=True)


def covars(T, age, use_src, use_age):
    cols = [np.ones(len(T["p"]))]
    if use_src:
        cols += [(T["src"] == s).astype(float) for s in SRCS[1:]]
    if use_age:
        a = (age - 45.0) / 15.0
        cols += [a, a ** 2]
    return np.stack(cols, 1)


def residual(name, use_src, use_age):
    """{giới: (học, đo)} phần dư của khối `name` sau khi hồi quy trên biến hiệu chỉnh (hệ số học trên phần học)."""
    out = {}
    for g in (True, False):
        mt, mh = TR["male"] == g, HE["male"] == g
        At, Ah = covars(TR, AGE_T, use_src, use_age)[mt], covars(HE, AGE_H, use_src, use_age)[mh]
        beta = np.linalg.lstsq(At, TR[name][mt], rcond=None)[0]
        out[g] = (TR[name][mt] - At @ beta, HE[name][mh] - Ah @ beta)
    return out


def pooled_cca(X, V, seed):
    """X, V: {khoá tầng: (học, đo)}; CCA k = 5 học và đo trong từng tầng; r gộp theo cỡ phần đo, CI rút lại người trong tầng."""
    brng = np.random.default_rng(seed)
    rs, boots, ns, models = [], [], [], {}
    for key in X:
        (xt, xh), (vt, vh) = X[key], V[key]
        m = fit_rcca(xt, vt, k=5)
        u, v = variates(m, xh, vh)
        rs.append(axis_r(u, v))
        boots.append(np.array([axis_r(u[ix], v[ix]) for ix in (brng.integers(0, len(u), len(u)) for _ in range(N_BOOT36))]))
        ns.append(len(u))
        models[key] = (m, u, v)
    n = np.array(ns, float)
    r = np.sum([r_ * w for r_, w in zip(rs, n)], 0) / n.sum()
    b = np.sum([b_[:, 0] * w for b_, w in zip(boots, n)], 0) / n.sum()
    return {"r_truc1": float(r[0]), "ci_truc1": np.percentile(b, [2.5, 97.5]).round(4).tolist(), "r_5truc_tb": float(r.mean()),
            "n_do": int(n.sum()), "tang": {str(k): {"n_do": int(w), "r_truc1": float(r_[0])} for k, r_, w in zip(X, rs, n)}}, models


RES43 = {"arms": {}}
MIN_TR3, MIN_HE3 = (20, 10) if SMOKE else (200, 50)     # cỡ tối thiểu của một tầng giới × nguồn (luật: 200 / 50)
VAR = {"R0": (False, False), "R1": (True, False), "R2": (True, True)}
MODELS = {}
for xname, label in (("shape_z", "hinh_dang"), ("clip_z", "doi_chung_clip")):
    for arm, (us, ua) in VAR.items():
        X, V = residual(xname, us, ua), residual("voice_z", us, ua)
        res, models = pooled_cca(X, V, SEED + 431)
        RES43["arms"][f"{label}|{arm}"] = res
        MODELS[(label, arm)] = models
        print(f"  {label} {arm}: r trục 1 {res['r_truc1']:.3f} {res['ci_truc1']}, 5 trục {res['r_5truc_tb']:.3f}", flush=True)
    # R3: bỏ tuổi rồi CCA trong từng tầng giới × nguồn (tầng có ít nhất 200 người học và 50 người đo)
    Xa, Va = residual(xname, False, True), residual("voice_z", False, True)
    X3, V3 = {}, {}
    for g in (True, False):
        st, sh = TR["src"][TR["male"] == g], HE["src"][HE["male"] == g]
        for s in SRCS:
            it, ih = st == s, sh == s
            if it.sum() >= MIN_TR3 and ih.sum() >= MIN_HE3:
                X3[(g, s)] = (Xa[g][0][it], Xa[g][1][ih])
                V3[(g, s)] = (Va[g][0][it], Va[g][1][ih])
    if not X3:
        RES43["arms"][f"{label}|R3"] = {"r_truc1": float("nan"), "ci_truc1": [float("nan")] * 2, "r_5truc_tb": float("nan"), "tang": {}}
        print(f"  {label} R3: không tầng nào đủ người", flush=True)
        continue
    res, _ = pooled_cca(X3, V3, SEED + 432)
    RES43["arms"][f"{label}|R3"] = res
    print(f"  {label} R3 (trong tầng giới × nguồn, đã bỏ tuổi): r trục 1 {res['r_truc1']:.3f} {res['ci_truc1']}, "
          f"tầng {list(res['tang'])}", flush=True)


def pair_eer(arm):
    """EER theo cặp trên phần đo cho hình dạng, CLIP, tổng; CI 95 % rút lại người."""
    prng = np.random.default_rng(SEED + 433)
    rows = []
    for g in (True, False):
        ms, _, _ = MODELS[("hinh_dang", arm)][g]
        mc, _, _ = MODELS[("doi_chung_clip", arm)][g]
        Xs, Vs = residual("shape_z", *VAR[arm]), residual("voice_z", *VAR[arm])
        Xc = residual("clip_z", *VAR[arm])
        us, vs = variates(ms, Xs[g][1], Vs[g][1])
        uc, vc = variates(mc, Xc[g][1], Vs[g][1])
        nrm = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
        us, vs, uc, vc = nrm(us), nrm(vs), nrm(uc), nrm(vc)
        n = len(us)
        base = int(g) * 100000
        for i in range(n):
            js = [i] + list(prng.choice(np.delete(np.arange(n), i), size=min(10, n - 1), replace=False))
            for j in js:
                rows.append((base + i, int(i == j), float(us[i] @ vs[j]), float(uc[i] @ vc[j])))
    T = np.array(rows)
    pid, y, ss, sc = T[:, 0].astype(int), T[:, 1], T[:, 2], T[:, 3]
    scores = {"hinh_dang": ss, "clip": sc, "tong": ss + sc}
    up, inv = np.unique(pid, return_inverse=True)
    brng = np.random.default_rng(SEED + 434)
    W = brng.multinomial(len(up), np.full(len(up), 1 / len(up)), size=N_BOOT36)

    def eer_w(s, w):
        o = np.argsort(-s, kind="stable")
        yy, ww = y[o], w[o]
        tp = np.cumsum(ww * yy) / (ww * yy).sum()
        fp = np.cumsum(ww * (1 - yy)) / (ww * (1 - yy)).sum()
        k = np.argmin(np.abs((1 - tp) - fp))
        return 100 * ((1 - tp[k]) + fp[k]) / 2

    out = {k: float(eer_w(s, np.ones_like(y))) for k, s in scores.items()}
    d = np.array([eer_w(scores["clip"], W[b, inv]) - eer_w(scores["tong"], W[b, inv]) for b in range(N_BOOT36)])
    out["loi_tong_so_clip"] = out["clip"] - out["tong"]
    out["ci_loi"] = np.percentile(d, [2.5, 97.5]).round(3).tolist()
    out["n_cap"] = int(len(y))
    return out


RES43["cap"] = {arm: pair_eer(arm) for arm in ("R0", "R2")}
for arm, c in RES43["cap"].items():
    print(f"  theo cặp {arm}: EER hình dạng {c['hinh_dang']:.2f}, CLIP {c['clip']:.2f}, tổng {c['tong']:.2f}, "
          f"lợi tổng so với CLIP {c['loi_tong_so_clip']:+.2f} {c['ci_loi']}", flush=True)

A = RES43["arms"]
R2s = A["hinh_dang|R2"]
if R2s["r_truc1"] >= 0.25 and R2s["ci_truc1"][0] > 0.20:
    RULE43 = "liên hệ hình dạng–giọng còn sau khi bỏ nguồn và tuổi → được ghi luật cổng 2 cho đặc trưng hình dạng"
elif R2s["r_truc1"] < 0.15:
    RULE43 = "liên hệ chủ yếu qua nguồn / tuổi → đóng hướng đặc trưng hình dạng"
else:
    RULE43 = "chưa kết luận"
cap0 = RES43["cap"]["R0"]
P43 = {
    "P1": abs(A["hinh_dang|R0"]["r_truc1"] - 0.533) <= 0.01,
    "P2": A["hinh_dang|R0"]["r_truc1"] - A["hinh_dang|R1"]["r_truc1"] <= 0.10,
    "P3": 0.30 <= R2s["r_truc1"] <= 0.45,
    "P4": A["hinh_dang|R3"]["r_truc1"] >= 0.30,
    "P5": A["doi_chung_clip|R2"]["r_truc1"] >= 0.60,
    "P6": cap0["loi_tong_so_clip"] >= 0.5,
}
RES43["luat"] = RULE43
RES43["du_doan"] = {k: bool(v) for k, v in P43.items()}
print("  luật:", RULE43, "| dự đoán:", RES43["du_doan"], flush=True)

