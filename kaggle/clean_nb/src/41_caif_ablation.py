# %% [markdown]
# # 41. CAIFABL-01: ablation ISPA / LPCA / CAIF trên bảng validation của hệ 16.05
#
# Notebook này trả lời hai câu cho bài, luật ghi trước ở `Experiment/CAIFABL-01/README.md`. (1) Hai nhánh ISPA (đầu nguyên mẫu, luồng `trCA`) và LPCA (bộ chiếu tương phản, luồng `t3` cùng `nf` / `nv`) có bổ trợ nhau không, mỗi nhánh gánh ô nào? (2) Bộ trộn CAIF, tức hồi quy logistic trên [điểm | điều kiện | điểm × điều kiện], có hơn bản chỉ thêm điều kiện thành cột riêng hay bản không điều kiện không, và phần nào của điều kiện (giới, ngôn ngữ, tuổi) làm việc?
#
# Mọi nhánh dùng đúng bảng học và đúng cách học chéo của JOINTLR-01 (hệ 16.05): 5 fold có purge, ba chế độ oof / giữ Urdu ra / giữ Hindi ra. Chỉ đổi bộ luồng và chế độ điều kiện. Notebook không đổi hệ nộp.

# %% [markdown]
# ## Cell 1. Chuẩn bị và đọc bảng
#
# Bảng học có 36 801 cặp SAFE-04, mỗi cặp có 12 luồng điểm, 7 điều kiện, fold, ô và mã người mặt / giọng. Danh sách người theo fold dùng để purge. Điểm OOF của JOINTLR-01 dùng để kiểm nối dây: nhánh đầy đủ ở đây phải trùng nó. Khi `SMOKE=1` notebook chỉ lấy một phần tư số cặp và 50 mẫu bootstrap để chạy nhanh.

# %%
print("[cell] 1. chuẩn bị, đọc bảng", flush=True)
print("[boot] 41: CAIFABL-01", flush=True)
# JOINTLR-01 học bằng scikit-learn 1.7.2; bài toán logistic 64 cột điều kiện kém nên bản khác cho điểm lệch tới 1 logit
!pip install -q scikit-learn==1.7.2

import os, glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import sklearn
print("scikit-learn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__, flush=True)
SMOKE = os.environ.get("SMOKE", "0") == "1"
N_BOOT = 50 if SMOKE else 1000
OUT = Path("/kaggle/working/caifabl_out") if Path("/kaggle/working").exists() else Path("out_41")
OUT.mkdir(parents=True, exist_ok=True)


def find_file(name):
    roots = [r for r in (os.environ.get("FEATURE_ROOT", ""), "/kaggle/input", "Experiment/JOINTLR-01/out") if r]
    for root in roots:
        for depth in range(6):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"không thấy {name}: hãy gắn dataset flag2027-caifabl-p")


D = pd.read_parquet(find_file("jointlr_train_table.parquet"))
PERSONS = {int(k): set(v) for k, v in json.loads(find_file("jointlr_fold_persons.json").read_text()).items()}
REF = pd.read_parquet(find_file("oof_scores.parquet"))
KEY = ["fold", "data", "protocol", "y", "fi", "vi"]
if SMOKE:
    D = D.sample(frac=0.25, random_state=0).sort_index().reset_index(drop=True)   # ngẫu nhiên: bảng xếp xen kẽ cặp đúng / sai
D["fp"] = D["fp"].astype(str)
D["vp"] = D["vp"].astype(str)
print("cặp thử:", len(D), D.protocol.value_counts().to_dict(), "| ô:", sorted(D.cell.unique()), flush=True)

# %% [markdown]
# ## Cell 2. Luồng, điều kiện và các nhánh
#
# Phần A giữ bộ trộn CAIF với bốn điều kiện của 16.05 và đổi bộ luồng: đủ 12 luồng, chỉ họ F1s′, chỉ họ RFX, bỏ ISPA, bỏ LPCA, lõi ISPA + LPCA, và từng nhánh một mình. Phần B giữ 12 luồng và đổi điều kiện: không điều kiện, điều kiện thành cột riêng, CAIF chỉ giới, CAIF giới + ngôn ngữ (= 16.05), thêm tuổi, chỉ ngôn ngữ, và giới + tuổi không ngôn ngữ (như notebook 30). A0 và B4 là cùng một nhánh nên chỉ học một lần.

# %%
print("[cell] 2. luồng, điều kiện, các nhánh", flush=True)
F1S = ["XALL_deep0", "XALL_cca", "XALL_ib", "XALL_age", "anP512_deep", "anP512_cca", "trCA"]
RFX = ["t3", "nf", "nv", "ib", "age"]
Z = F1S + RFX
ISPA = ["trCA"]
LPCA = ["t3", "nf", "nv"]
FILLED = ["ib", "age"]                     # chỉ có ở v4; nơi khác điền trung bình của phần học (như JOINTLR-01)
CG = ["pf_m", "pv_m", "gdiff"]
C4 = ["is_en"] + CG
AGE = ["agef", "agev", "agegap"]
C7 = C4 + AGE
PROTOS = ["g", "ng"]

# tên nhánh -> (luồng, điều kiện, chế độ); chế độ "none" = [z], "main" = [z; c], "caif" = [z; c; z x c]
ARMS = {
    "A0=B4 J":          (Z, C4, "caif"),
    "A1 F1s'":          (F1S, C4, "caif"),
    "A2 RFX":           (RFX, C4, "caif"),
    "A3 bỏ ISPA":       ([s for s in Z if s not in ISPA], C4, "caif"),
    "A4 bỏ LPCA":       ([s for s in Z if s not in LPCA], C4, "caif"),
    "A5 lõi":           (ISPA + LPCA, C4, "caif"),
    "A6 ISPA":          (ISPA, C4, "caif"),
    "A7 LPCA":          (LPCA, C4, "caif"),
    "B0 không đk":      (Z, [], "none"),
    "B1 cột giới":      (Z, CG, "main"),
    "B2 CAIF giới":     (Z, CG, "caif"),
    "B3 cột c4":        (Z, C4, "main"),
    "B5 CAIF c7":       (Z, C7, "caif"),
    "B6 CAIF is_en":    (Z, ["is_en"], "caif"),
    "B7 CAIF giới+tuổi": (Z, CG + AGE, "caif"),
}
for name, (streams, conds, mode) in ARMS.items():
    ncol = len(streams) + (len(conds) if mode != "none" else 0) + (len(streams) * len(conds) if mode == "caif" else 0)
    print(f"  {name:<18} {len(streams):2d} luồng, điều kiện {conds or '-'}, {mode}, {ncol} cột", flush=True)

# %% [markdown]
# ## Cell 3. Công cụ: bộ trộn, học chéo có purge và EER
#
# `fit` và `score` chép đúng JOINTLR-01: điền trung bình cho `ib` / `age`, chuẩn hoá cột, hồi quy logistic C = 1, một bộ trộn cho mỗi giao thức. Ở fold k, phần học bỏ mọi cặp có người mặt hoặc giọng thuộc fold k (purge); ở chế độ giữ ngôn ngữ ra, phần học còn bỏ hết ngôn ngữ đó và chỉ chấm cặp của ngôn ngữ đó. EER của một ô là trung bình EER của 5 fold, như JOINTLR-01.

# %%
print("[cell] 3. công cụ: bộ trộn, học chéo, EER", flush=True)


def design(T, streams, conds, mode, fill):
    z = T[streams].fillna(fill).to_numpy(np.float64)
    if mode == "none":
        return z
    c = T[conds].to_numpy(np.float64)
    if mode == "main":
        return np.concatenate([z, c], 1)
    return np.concatenate([z, c, (z[:, :, None] * c[:, None, :]).reshape(len(z), -1)], 1)


def fit(T, streams, conds, mode):
    fill = {s: float(np.nanmean(T[s].to_numpy())) for s in streams if s in FILLED}
    X = design(T, streams, conds, mode, fill)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=10000).fit(sc.transform(X), T.y.to_numpy())
    return lambda U: lr.decision_function(sc.transform(design(U, streams, conds, mode, fill)))


def eer(s, y, w=None):
    o = np.argsort(-s, kind="stable")
    y = np.asarray(y, np.float64)[o]
    w = np.ones_like(y) if w is None else np.asarray(w, np.float64)[o]
    tp = np.cumsum(w * y) / (w * y).sum()
    fp = np.cumsum(w * (1 - y)) / (w * (1 - y)).sum()
    i = np.argmin(np.abs((1 - tp) - fp))
    return 100 * ((1 - tp[i]) + fp[i]) / 2


HELD = {"oof": None, "hold_urdu": ["urdu"], "hold_hindi": ["hindi"]}


def cross_score(streams, conds, mode, held):
    out = np.full(len(D), np.nan)
    for k in range(1, 6):
        for p in PROTOS:
            te = (D.fold == k) & (D.protocol == p) & (D.data.isin(held) if held else True)
            if not te.any():
                continue
            tr = ((D.fold != k) & (D.protocol == p) & ~D.data.isin(held or [])
                  & ~D.fp.isin(PERSONS[k]) & ~D.vp.isin(PERSONS[k]))
            out[te.to_numpy()] = fit(D[tr], streams, conds, mode)(D[te])
    return out

# %% [markdown]
# ## Cell 4. Học chéo mọi nhánh
#
# 15 nhánh × 3 chế độ × 5 fold × 2 giao thức. Mỗi dòng in ra là một nhánh xong một chế độ, kèm thời gian, để biết notebook đang chạy tới đâu.

# %%
print("[cell] 4. học chéo mọi nhánh", flush=True)
t0 = time.time()
for name, (streams, conds, mode) in ARMS.items():
    for reg, held in HELD.items():
        D[f"{name}|{reg}"] = cross_score(streams, conds, mode, held)
        print(f"  {name:<18} {reg:<10} xong ({time.time() - t0:.0f} s)", flush=True)

# %% [markdown]
# ## Cell 5. Kiểm nối dây với JOINTLR-01
#
# Nhánh đầy đủ (A0 = B4) phải cho lại điểm OOF đã lưu của JOINTLR-01 ở cả ba chế độ. Ở máy (scikit-learn 1.7.2, scipy 1.16.3, numpy 2.3.5) hai bên trùng tuyệt đối. Trên Kaggle bộ giải lbfgs chạy trên thư viện số khác và dừng ở điểm hơi khác (bài toán 64 cột điều kiện kém), nên phép kiểm ở đây đặt ở mức có nghĩa cho các phép so: tập cặp được chấm trùng nhau, Spearman ≥ 0.999 và EER từng ô (trung bình 5 fold) lệch ≤ 0.10 điểm so với điểm JOINTLR-01, nhỏ hơn nhiều mức 0.3 của luật đọc. Không đạt thì notebook dừng. Bản smoke chỉ có một phần tư số cặp nên bỏ qua phép kiểm này.

# %%
print("[cell] 5. kiểm nối dây với JOINTLR-01", flush=True)
WIRING = {}
if SMOKE:
    print("  smoke: bỏ qua", flush=True)
else:
    assert len(REF) == len(D) and all((REF[k].astype(str).values == D[k].astype(str).values).all() for k in KEY), "khoá lệch"
    for reg, held in HELD.items():
        a, b = D[f"A0=B4 J|{reg}"].to_numpy(), REF[f"JOINTLR|{reg}"].to_numpy()
        assert (np.isnan(a) == np.isnan(b)).all(), f"{reg}: tập cặp được chấm khác nhau"
        m = ~np.isnan(a)
        sub = D[m].assign(_a=a[m], _b=b[m])
        dcell = {}
        for cell, g in sub.groupby("cell"):
            ea = np.mean([eer(h._a.to_numpy(), h.y.to_numpy()) for _, h in g.groupby("fold")])
            eb = np.mean([eer(h._b.to_numpy(), h.y.to_numpy()) for _, h in g.groupby("fold")])
            dcell[cell] = round(float(ea - eb), 3)
        rho = float(spearmanr(a[m], b[m]).statistic)
        WIRING[reg] = dict(max_abs=float(np.abs(a[m] - b[m]).max()), p99_abs=float(np.percentile(np.abs(a[m] - b[m]), 99)),
                           spearman=rho, eer_diff_by_cell=dcell)
        print(f"  {reg}: {int(m.sum())} cặp, lệch tối đa {WIRING[reg]['max_abs']:.2e}, p99 {WIRING[reg]['p99_abs']:.2e}, "
              f"Spearman {rho:.6f}, lệch EER theo ô {dcell}", flush=True)
        assert rho >= 0.999 and max(abs(v) for v in dcell.values()) <= 0.10, f"{reg}: nối dây không đạt, dừng"
    print("  nối dây OK", flush=True)

# %% [markdown]
# ## Cell 6. EER theo ô và theo fold
#
# Bảng dưới là EER (%) của mọi nhánh ở từng ô, trung bình 5 fold, cho từng chế độ. Thấp hơn là tốt hơn. Bảng đầy đủ theo fold được lưu ở `cells.csv`.

# %%
print("[cell] 6. EER theo ô và theo fold", flush=True)
rows = []
for reg, held in HELD.items():
    sub = D[D.data.isin(held)] if held else D
    for (cell, k), g in sub.groupby(["cell", "fold"]):
        for name in ARMS:
            rows.append(dict(regime=reg, cell=cell, fold=int(k), arm=name, eer=eer(g[f"{name}|{reg}"].to_numpy(), g.y.to_numpy())))
CELLS = pd.DataFrame(rows)
CELLS.to_csv(OUT / "cells.csv", index=False)
for reg in HELD:
    M = CELLS[CELLS.regime == reg].pivot_table(index="arm", columns="cell", values="eer", aggfunc="mean").loc[list(ARMS)]
    print(f"\n== {reg}\n" + M.round(2).to_string(), flush=True)

# %% [markdown]
# ## Cell 7. Các phép so, CI bootstrap theo người và phán quyết
#
# Lợi của "X so với Y" bằng EER(Y) − EER(X), dương là X tốt hơn. Với mỗi nhóm ô đích notebook báo lợi trung bình (EER ô trung bình 5 fold), lợi theo fold và số fold thắng, và CI 95 % bootstrap theo người mặt (EER ô tính trên điểm OOF gộp, cùng mẫu người cho mọi ô và mọi nhánh). Phán quyết theo luật README §6: có bằng chứng / gợi ý / không có bằng chứng / có hại.

# %%
print("[cell] 7. phép so, bootstrap, phán quyết", flush=True)
GROUPS = {
    "g": ("oof", ["v4 g", "en_ext g", "urdu g"]),
    "ng": ("oof", ["v4 ng", "en_ext ng", "urdu ng", "hindi ng"]),
    "En": ("oof", ["v4 g", "v4 ng", "en_ext g", "en_ext ng"]),
    "nonEn": ("oof", ["urdu g", "urdu ng", "hindi ng"]),
    "hold_urdu": ("hold_urdu", ["urdu g", "urdu ng"]),
    "hold_hindi": ("hold_hindi", ["hindi ng"]),
}
FM = CELLS.groupby(["regime", "arm", "cell"]).eer.mean()
FK = CELLS.set_index(["regime", "arm", "cell", "fold"]).eer

oof_g = {a: float(np.mean([FM[("oof", a, c)] for c in GROUPS["g"][1]])) for a in ("A6 ISPA", "A7 LPCA")}
BEST_SINGLE = min(oof_g, key=oof_g.get)
print(f"  nhánh đơn tốt hơn theo oof g: {BEST_SINGLE} ({oof_g})", flush=True)

CONTRASTS = [
    ("C1a", "A0=B4 J", "A1 F1s'", ["g", "nonEn", "hold_hindi"]),
    ("C1b", "A0=B4 J", "A2 RFX", ["g", "ng"]),
    ("C1c", "A5 lõi", BEST_SINGLE, ["g"]),
    ("C2", "A0=B4 J", "A3 bỏ ISPA", ["En", "nonEn"]),
    ("C3", "A0=B4 J", "A4 bỏ LPCA", ["En", "nonEn"]),
    ("C4", "A0=B4 J", "B3 cột c4", ["g", "ng", "nonEn", "hold_hindi"]),
    ("C5", "B3 cột c4", "B0 không đk", ["g", "ng"]),
    ("C6", "A0=B4 J", "B2 CAIF giới", ["nonEn", "hold_urdu", "hold_hindi"]),
    ("C7", "B5 CAIF c7", "A0=B4 J", ["g", "ng"]),
    ("C8", "A0=B4 J", "B7 CAIF giới+tuổi", ["nonEn", "hold_hindi"]),
]

# bootstrap theo người mặt: mỗi mẫu là số lần mỗi người được rút; trọng số cặp = số lần của người mặt của cặp
persons = np.array(sorted(D.fp.unique()))
pidx = pd.Series(np.arange(len(persons)), index=persons)[D.fp].to_numpy()
rng = np.random.default_rng(0)
COUNTS = rng.multinomial(len(persons), np.full(len(persons), 1 / len(persons)), size=N_BOOT)
need = {(GROUPS[gr][0], c) for _, _, _, grs in CONTRASTS for gr in grs for c in GROUPS[gr][1]}
need_arms = sorted({a for _, x, y, _ in CONTRASTS for a in (x, y)})
BOOT = {}                                      # (regime, cell, arm) -> EER theo mẫu
for reg, cell in sorted(need):
    held = HELD[reg]
    m = ((D.cell == cell) & (D.data.isin(held) if held else True)).to_numpy()
    y, pi = D.y.to_numpy()[m], pidx[m]
    for a in need_arms:
        s = D[f"{a}|{reg}"].to_numpy()[m]
        BOOT[(reg, cell, a)] = np.array([eer(s, y, COUNTS[b, pi]) for b in range(N_BOOT)])
print(f"  bootstrap xong: {len(BOOT)} chuỗi × {N_BOOT} mẫu", flush=True)


def verdict(gain, wins, nf, lo, hi):
    ci0 = lo <= 0 <= hi
    if gain >= 0.3 and wins >= 4 and not ci0:
        return "có bằng chứng"
    if gain >= 0.3 and (wins >= 4 or not ci0):
        return "gợi ý"
    if gain <= -0.3 and not ci0:
        return "có hại"
    return "không có bằng chứng"


res = []
for code, x, yarm, grs in CONTRASTS:
    for gr in grs:
        reg, cells = GROUPS[gr]
        gain = float(np.mean([FM[(reg, yarm, c)] - FM[(reg, x, c)] for c in cells]))
        per_fold = [float(np.mean([FK[(reg, yarm, c, k)] - FK[(reg, x, c, k)] for c in cells])) for k in range(1, 6)]
        bs = np.mean([BOOT[(reg, c, yarm)] - BOOT[(reg, c, x)] for c in cells], axis=0)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        wins = int(sum(d > 0 for d in per_fold))
        v = verdict(gain, wins, 5, lo, hi)
        res.append(dict(code=code, x=x, y=yarm, group=gr, gain=round(gain, 3), folds=[round(d, 2) for d in per_fold], wins=wins,
                        ci_lo=round(float(lo), 2), ci_hi=round(float(hi), 2), verdict=v))
        print(f"  {code:<4} {x} so với {yarm} | {gr:<10} lợi {gain:+.2f}  fold {np.round(per_fold, 2).tolist()} thắng {wins}/5"
              f"  CI [{lo:+.2f}, {hi:+.2f}]  -> {v}", flush=True)
RES = pd.DataFrame(res)
RES.to_csv(OUT / "contrasts.csv", index=False)

# %% [markdown]
# ## Cell 8. Mô tả bổ trợ giữa ISPA và LPCA
#
# Phần này không có luật, chỉ để mô tả. Với mỗi ô: tương quan hạng (Spearman) giữa luồng thô `trCA` và `t3`, tách cặp đúng và cặp sai; rồi đặt hai nhánh A6 (chỉ ISPA) và A7 (chỉ LPCA) ở ngưỡng EER của chính chúng trên điểm OOF gộp và đếm tỉ lệ cặp cả hai cùng sai, chỉ ISPA sai, chỉ LPCA sai. "Cùng sai" nhỏ so với từng nhánh thì phép trộn có chỗ để lợi.

# %%
print("[cell] 8. mô tả bổ trợ ISPA / LPCA", flush=True)


def eer_threshold(s, y):
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    tp = np.cumsum(ys) / ys.sum()
    fp = np.cumsum(1 - ys) / (1 - ys).sum()
    i = np.argmin(np.abs((1 - tp) - fp))
    return s[o][i]


comp = []
for cell, g in D.groupby("cell"):
    y = g.y.to_numpy()
    r = {"cell": cell, "n": len(g)}
    for lab, yy in (("đúng", 1), ("sai", 0)):
        h = g[g.y == yy]
        r[f"spearman_{lab}"] = round(float(spearmanr(h.trCA, h.t3).statistic), 3)
    wrong = {}
    for a in ("A6 ISPA", "A7 LPCA"):
        s = g[f"{a}|oof"].to_numpy()
        th = eer_threshold(s, y)
        wrong[a] = np.where(y == 1, s < th, s >= th)
    r["cùng_sai_%"] = round(100 * float((wrong["A6 ISPA"] & wrong["A7 LPCA"]).mean()), 2)
    r["chỉ_ISPA_sai_%"] = round(100 * float((wrong["A6 ISPA"] & ~wrong["A7 LPCA"]).mean()), 2)
    r["chỉ_LPCA_sai_%"] = round(100 * float((~wrong["A6 ISPA"] & wrong["A7 LPCA"]).mean()), 2)
    comp.append(r)
COMP = pd.DataFrame(comp)
COMP.to_csv(OUT / "complementarity.csv", index=False)
print(COMP.to_string(index=False), flush=True)

# %% [markdown]
# ## Cell 9. Hình và lưu kết quả
#
# Hình vẽ lợi của từng phép so trên từng nhóm đích, kèm CI 95 %. Thư mục `caifabl_out/` giữ mọi thứ cần để đọc lại ở máy: điểm OOF của mọi nhánh, EER theo ô và fold, bảng phép so, bảng bổ trợ, kết quả kiểm nối dây và cấu hình.

# %%
print("[cell] 9. hình và lưu kết quả", flush=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lab = [f"{r.code} {r.group}" for r in RES.itertuples()]
fig, ax = plt.subplots(figsize=(7, 0.32 * len(RES) + 1))
yy = np.arange(len(RES))[::-1]
col = {"có bằng chứng": "#2a9d8f", "gợi ý": "#e9c46a", "không có bằng chứng": "#9aa0a6", "có hại": "#e76f51"}
ax.hlines(yy, RES.ci_lo, RES.ci_hi, color="#555", lw=1)    # CI tính trên điểm gộp nên có thể không chứa lợi trung bình theo fold
ax.scatter(RES.gain, yy, c=[col[v] for v in RES.verdict], zorder=3)
ax.axvline(0, color="k", lw=0.8)
for t in (-0.3, 0.3):
    ax.axvline(t, color="k", lw=0.5, ls=":")
ax.set_yticks(yy)
ax.set_yticklabels(lab, fontsize=8)
ax.set_xlabel("lợi EER (điểm %), dương = nhánh X tốt hơn")
ax.set_title("CAIFABL-01: các phép so (CI 95 % theo người)")
fig.tight_layout()
fig.savefig(OUT / "contrasts.png", dpi=150)

keep = KEY + ["cell", "fp", "vp"] + [c for c in D.columns if "|" in c]
D[keep].to_parquet(OUT / "arm_scores.parquet")
(OUT / "summary.json").write_text(json.dumps(dict(
    smoke=SMOKE, n_pairs=int(len(D)), n_boot=N_BOOT, wiring_max_abs_diff=WIRING, best_single=BEST_SINGLE, oof_g_single=oof_g,
    arms={k: dict(streams=v[0], conditions=v[1], mode=v[2]) for k, v in ARMS.items()},
    contrasts=res), ensure_ascii=False, indent=1), encoding="utf-8")
print("đã lưu:", sorted(p.name for p in OUT.iterdir()), flush=True)
print("ALL CELLS OK", flush=True)
