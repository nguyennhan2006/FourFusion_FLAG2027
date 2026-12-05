# %% [markdown]
# # 32. ANINFO-01: InfoNCE dị hướng trong LPCA, chấm ở mức hệ
#
# Notebook này chấm các nhánh của thí nghiệm ANINFO-01 (`Experiment/ANINFO-01/README.md`, luật ghi trước 28/11). Mỗi nhánh là một lượt chạy lại notebook 20 với hàm mất mát AnInfoNCE (Rusak và cộng sự, AISTATS 2025): logit = −Σ λ_d (f_d − v_d)² / (2τ), trọng số λ học được cho từng chiều. Notebook không học lại gì: nó thay bảng luồng RFX của hệ gốc ABL-01 bằng bảng của nhánh, rồi dựng lại H6 (RFX đứng riêng), H7 (F1s′ + RFX, 1 : 1) và H8 (H7 có chỉnh C và tỉ lệ RFX trên OOF) bằng đúng công cụ của notebook 31.
#
# Cell 1 và 2 chép nguyên từ notebook 31 (chuẩn bị, bộ trộn, học chéo theo fold, EER, bootstrap ghép cặp theo người mặt). Cell 3 chấm các nhánh theo luật đọc đã ghi. Cell 4 lưu kết quả.
#
# Cần gắn: `flag2027-1354-traindev-p`, relay `feats`, dataset `flag2027-r01-hindi-p`, relay `streams` (bảng luồng đợt 3), relay `abl` (đối chứng L00, L01, I00, X00 của ABL-01) và output của các lượt `flag-2027-aninfo01-a*`. CPU, khoảng 15–30 phút.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình ghi tên luồng, nhóm luồng của phép Shapley, lưới tinh chỉnh của H8 (như notebook 30) và số lần bootstrap. Bootstrap rút lại người mặt có hoàn lại, và cùng một bộ mẫu được dùng cho mọi hệ và mọi nhánh, nên hiệu giữa hai hệ là hiệu ghép cặp.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng luồng", flush=True)
print("[boot] 32: ANINFO-01 ở mức hệ", flush=True)

import os, glob, json, itertools, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

# ---------------- Cấu hình ----------------
Z_F1 = ["xall_deep", "xall_cca", "xall_ib", "xall_age", "t3_deep", "t3_cca", "ca"]
RFX_G = ["lpca", "rfx_ib", "rfx_nf", "rfx_nv"]
RFX_NG = ["lpca", "rfx_ib", "rfx_nf", "rfx_nv", "rfx_age"]
RFX_CONDITIONS = ["p_face_male", "p_voice_male", "gender_agree", "protocol_gender"]
F1_CONDITIONS = ["pf", "pv", "|pf-pv|", "agef", "agev", "|agef-agev|"]
GROUPS = {"ISPA": ["ca"], "LPCA": ["lpca"], "LPCA-độ dài": ["rfx_nf", "rfx_nv"], "XALL sâu": ["xall_deep"],
          "T3 sâu": ["t3_deep"], "CCA": ["xall_cca", "t3_cca"], "ImageBind": ["xall_ib", "rfx_ib"], "Tuổi": ["xall_age", "rfx_age"]}
ALL_STREAMS = Z_F1 + [s for s in RFX_NG if s not in Z_F1]
GRID_C = [0.01, 0.1, 1.0, 10.0]
GRID_RFX_WEIGHT = [0.3, 0.4, 0.5, 0.6, 0.7]
EN_CELLS = ["v4_en", "en_ext"]
OOF_CELLS = [("v4_en", "ng"), ("v4_en", "g"), ("en_ext", "ng"), ("en_ext", "g"), ("en_v2", "ng"), ("en_v2", "g"),
             ("hi_ext", "ng"), ("hi_ext", "g")]
DEV_COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
               "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"]),
               "ng/En-MAV": ("ng", ["en_ext"]), "g/En-MAV": ("g", ["en_ext"])}
N_BOOT, N_BOOT_SHAPLEY, BOOT_SEED = 1000, 200, 0
SEED_FLOOR_DEFAULT = 0.142          # sàn seed của đầu CA đo ở dự án gốc (EDA-F1RISK), dùng khi chưa có đối chứng hai bộ seed
EQUIV_MARGIN = 0.3                  # "không đóng góp" khi CI 95 % nằm trọn trong ±0,3 EER (README ABL-01 §2)
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    N_BOOT, N_BOOT_SHAPLEY, GRID_C, GRID_RFX_WEIGHT = 30, 20, [1.0], [0.5]
    GROUPS = dict(list(GROUPS.items())[:4])      # smoke: 16 tập con thay vì 256

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_32")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]


def find_all(name):
    # Mọi file khớp `name` (được dùng ký tự đại diện) ở độ sâu nhỏ nhất có file đó.
    for depth in range(7):
        hits = sorted({os.path.realpath(h) for root in search_roots() for h in glob.glob(os.path.join(root, *["*"] * depth, name))})
        if hits:
            return [Path(h) for h in hits]
    return []


def find_file(name):
    hits = find_all(name)
    if not hits:
        raise FileNotFoundError(f"không thấy {name}: hãy gắn các dataset ghi ở đầu notebook")
    return hits[0]


def find_any(name):
    # Mọi file khớp `name` ở mọi độ sâu (dùng cho các thư mục abl_<tag>, mỗi nhánh một thư mục).
    out = set()
    for root in search_roots():
        for depth in range(8):
            out |= {os.path.realpath(h) for h in glob.glob(os.path.join(root, *["*"] * depth, name))}
    return sorted(Path(h) for h in out)


oof_trials = pd.read_csv(find_file("oof_trials.csv"))
for extra in find_all("oof_trials_hi.csv"):
    oof_trials = pd.concat([oof_trials, pd.read_csv(extra)], ignore_index=True)
dev_trials = pd.read_csv(find_file("dev_trials.csv"))
if SMOKE:
    oof_trials = oof_trials.groupby(["cell", "protocol", "fold"], group_keys=False).sample(frac=0.25, random_state=0)
folds = pd.read_csv(find_file("folds.csv"))
gender_of = dict(zip(folds["person"], folds["gender"]))
dev_persons = find_all("persons.csv")
for p in dev_persons:
    t = pd.read_csv(p)
    if {"person", "gender"} <= set(t.columns):
        gender_of.update(dict(zip(t["person"], t["gender"])))
print("cặp thử OOF:", oof_trials.groupby(["cell", "protocol"]).size().to_dict())
print("cặp thử dev:", dev_trials.groupby(["cell", "protocol"]).size().to_dict())


def merged(folder_of, part):
    # Ghép ba bảng luồng (F1 của 22, CA của 21, RFX của 20) theo khoá cặp thử; luồng của RFX được đổi tên như notebook 30.
    f1 = pd.read_csv(folder_of["f1"] / f"streams_f1_{part}.csv")
    ca = pd.read_csv(folder_of["ca"] / f"streams_ca_{part}.csv")
    ca = ca[["key", "ca"] + [c for c in ca.columns if c.startswith("ca_s")]]
    rfx = pd.read_csv(folder_of["rfx"] / f"streams_rfx_{part}.csv")
    keep = ["key", "t3", "ib", "nf", "nv", "age", "logit"] + RFX_CONDITIONS + [c for c in rfx.columns if c.startswith("t3_s")]
    rfx = rfx[keep].rename(columns={"t3": "lpca", "ib": "rfx_ib", "nf": "rfx_nf", "nv": "rfx_nv", "age": "rfx_age",
                                    "logit": "rfx_logit_official"})
    table = f1.merge(ca, on="key").merge(rfx, on="key")
    trials = oof_trials if part == "oof" else dev_trials
    table = table.drop(columns=[c for c in ("cell", "protocol", "label", "fold", "face_person") if c in table.columns])
    cols = ["key", "cell", "protocol", "label", "face_person", "voice_person", "same_gender"] + (["fold"] if part == "oof" else [])
    table = trials[cols].merge(table, on="key")
    if part == "oof":
        v2 = (table["cell"] == "en_ext") & table["voice_person"].str.startswith("mav_v2|")
        table = pd.concat([table, table[v2].assign(cell="en_v2", key=table.loc[v2, "key"] + "_v2")], ignore_index=True)
    return table.reset_index(drop=True)


# Bảng luồng đối chứng: mặc định là output của đợt 3 (relay streams). Nếu relay abl có các nhánh đối chứng L00 / I00 / X00
# (học lại, có ô Hindi), bảng đối chứng chuyển sang các nhánh đó để mọi nhánh mức B so với cùng một gốc.
def head_folder(prefix, tag=None):
    hits = [p.parent for p in find_any(f"streams_{prefix}_dev.csv")]
    if tag is None:
        hits = [h for h in hits if not h.name.startswith("abl_")]
    else:
        hits = [h for h in hits if h.name == f"abl_{tag}"]
    return hits[0] if hits else None


wave3 = {"f1": head_folder("f1"), "ca": head_folder("ca"), "rfx": head_folder("rfx")}
assert all(wave3.values()), f"thiếu bảng luồng của đợt 3: {wave3}"
arm_controls = {"f1": head_folder("f1", "X00"), "ca": head_folder("ca", "I00"), "rfx": head_folder("rfx", "L00")}
use_arm_controls = all(arm_controls.values())
base_folders = arm_controls if use_arm_controls else wave3
print("bảng luồng gốc:", {k: str(v) for k, v in base_folders.items()}, "| gốc là nhánh đối chứng mức B:", use_arm_controls)
oof, dev = merged(base_folders, "oof"), merged(base_folders, "dev")
HAS_HINDI = bool((oof["cell"] == "hi_ext").any())
print(f"OOF {len(oof)} dòng (có ô Hindi: {HAS_HINDI}), dev {len(dev)} dòng", flush=True)

# %% [markdown]
# ## Cell 2. Công cụ: bộ trộn, học chéo theo fold, EER và bootstrap ghép cặp
#
# `rfx_fit` là bộ trộn của notebook 20 (một hồi quy logistic cho mỗi giao thức; file "ng" có thêm điều kiện giới và tích luồng × điều kiện). `f1_fit` là bộ trộn CAIF của notebook 23 / 30 trên luồng Z, điều kiện C và tích Z × C. `system` dựng H6, F1s′ và H7 cho một bộ luồng bất kỳ: trên OOF, bộ trộn của fold k học trên các ô tiếng Anh của bốn fold còn lại rồi chấm mọi dòng của fold k (kể cả ô Hindi); trên dev, bộ trộn học trên toàn bộ OOF tiếng Anh.
#
# Bootstrap: mỗi lần rút lại người mặt (có hoàn lại), mỗi người mang theo mọi cặp thử của mình. Thay vì ghép lại bảng, ta giữ thứ tự điểm cố định và chỉ đổi trọng số của từng dòng theo số lần người đó được rút, nên một nghìn lần rút trên mười nghìn cặp chỉ tốn vài phép cộng dồn.

# %%
print("[cell] 2. công cụ: bộ trộn, học chéo, EER, bootstrap", flush=True)


def compute_eer(scores, labels):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


def condition_matrix(s, drop=(), oracle=False):
    pf, pv = (s["true_pf"], s["true_pv"]) if oracle else (s["pf"], s["pv"])
    cols = {"pf": pf, "pv": pv, "|pf-pv|": np.abs(pf - pv), "agef": s["agef"], "agev": s["agev"], "|agef-agev|": np.abs(s["agef"] - s["agev"])}
    return np.column_stack([np.asarray(cols[c], float) for c in F1_CONDITIONS if c not in drop])


def f1_design(s, streams, mode, drop=(), oracle=False):
    z = s[streams].to_numpy(float)
    if mode == "none":
        return z
    c = condition_matrix(s, drop, oracle)
    if mode == "main":
        return np.hstack([z, c])
    return np.hstack([z, c, (z[:, :, None] * c[:, None, :]).reshape(len(z), -1)])


def rfx_conditions(s, oracle=False):
    if not oracle:
        return s[RFX_CONDITIONS].to_numpy(float)
    pf, pv = s["true_pf"].to_numpy(float), s["true_pv"].to_numpy(float)
    return np.column_stack([pf, pv, pf * pv + (1 - pf) * (1 - pv), s["protocol_gender"].to_numpy(float)])


def rfx_design(s, streams, with_products, oracle=False):
    st = s[streams].to_numpy(float)
    if not with_products:
        return st
    cond = rfx_conditions(s, oracle)
    return np.hstack([st, cond, (st[:, :, None] * cond[:, None, :]).reshape(len(st), -1)])


def logistic(X, y, C=1.0):
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(X), y)
    return lambda Z: model.decision_function(scaler.transform(Z))


def rfx_fit(train, streams, products=True, pooled=False, oracle=False):
    g_streams = [s for s in RFX_G if s in streams]
    ng_streams = [s for s in RFX_NG if s in streams]
    if pooled:
        if not ng_streams:
            return None
        f = logistic(rfx_design(train, ng_streams, products, oracle), train["label"])
        return lambda s: f(rfx_design(s, ng_streams, products, oracle))
    parts = {}
    for p, cols, prod in (("g", g_streams, False), ("ng", ng_streams, products)):
        d = train[train["protocol"] == p]
        if cols:
            parts[p] = (cols, prod, logistic(rfx_design(d, cols, prod, oracle), d["label"]))
    if not parts:
        return None

    def predict(s):
        out = np.zeros(len(s))
        for p, (cols, prod, f) in parts.items():
            m = (s["protocol"] == p).to_numpy()
            if m.any():
                out[m] = f(rfx_design(s[m], cols, prod, oracle))
        return out
    return predict


def f1_fit(train, streams, mode="caif", C=1.0, drop=(), oracle=False):
    cols = [s for s in Z_F1 if s in streams]
    if not cols:
        return None
    f = logistic(f1_design(train, cols, mode, drop, oracle), train["label"], C)
    return lambda s: f(f1_design(s, cols, mode, drop, oracle))


def cross_fit(table, make):
    # OOF: bộ trộn của fold k học trên ô tiếng Anh của các fold khác, chấm mọi dòng của fold k.
    out = np.zeros(len(table))
    english = table["cell"].isin(EN_CELLS).to_numpy()
    for fold in sorted(table["fold"].unique()):
        held = (table["fold"] == fold).to_numpy()
        f = make(table[~held & english])
        if f is not None:
            out[held] = f(table[held])
    return out


def full_fit(train, test, make):
    f = make(train[train["cell"].isin(EN_CELLS)])
    return np.zeros(len(test)) if f is None else f(test)


def system(o, d, streams, f1_mode="caif", C=1.0, w=0.5, products=True, pooled=False, drop=(), oracle=False):
    # Trả về điểm OOF và dev của H6 (RFX), F1s′ và H7 (tổng hai logit) cho bộ luồng `streams`.
    make_rfx = lambda t: rfx_fit(t, streams, products, pooled, oracle)
    make_f1 = lambda t: f1_fit(t, streams, f1_mode, C, drop, oracle)
    r = {"H6": (cross_fit(o, make_rfx), full_fit(o, d, make_rfx)), "F1": (cross_fit(o, make_f1), full_fit(o, d, make_f1))}
    has_rfx = any(s in streams for s in RFX_NG)
    has_f1 = any(s in streams for s in Z_F1)
    wr, wf = (w if has_f1 else 1.0) if has_rfx else 0.0, (1 - w if has_rfx else 1.0) if has_f1 else 0.0
    r["H7"] = tuple(2 * (wf * r["F1"][i] + wr * r["H6"][i]) for i in range(2))
    return r


def tuned(o, d, streams):
    # H8: chọn C của bộ trộn F1s′ và tỉ lệ RFX trên OOF4 (OOF chéo), rồi chấm dev một lần, như notebook 30.
    rfx_o = cross_fit(o, lambda t: rfx_fit(t, streams))
    rfx_d = full_fit(o, d, lambda t: rfx_fit(t, streams))
    best = None
    for C in GRID_C:
        f1_o = cross_fit(o, lambda t: f1_fit(t, streams, "caif", C))
        for w in GRID_RFX_WEIGHT:
            score = oof4(o, 2 * ((1 - w) * f1_o + w * rfx_o))
            if best is None or score < best[0]:
                best = (score, C, w, f1_o)
    _, C, w, f1_o = best
    f1_d = full_fit(o, d, lambda t: f1_fit(t, streams, "caif", C))
    return (2 * ((1 - w) * f1_o + w * rfx_o), 2 * ((1 - w) * f1_d + w * rfx_d)), {"C": C, "rfx_weight": w}


def cell_mask(table, cell, protocol):
    return ((table["cell"] == cell) & (table["protocol"] == protocol)).to_numpy()


def oof4(table, score):
    return float(np.mean([compute_eer(score[cell_mask(table, c, p)], table.loc[cell_mask(table, c, p), "label"])
                          for c in EN_CELLS for p in ("ng", "g")]))


def oof_table(table, score):
    row = {}
    for c, p in OOF_CELLS:
        m = cell_mask(table, c, p)
        if m.any():
            row[f"{p}/{c}"] = compute_eer(score[m], table.loc[m, "label"])
    row["OOF4"] = np.mean([row[f"{p}/{c}"] for c in EN_CELLS for p in ("ng", "g")])
    if "ng/hi_ext" in row:
        row["OOF-Hi"] = np.mean([row["ng/hi_ext"], row["g/hi_ext"]])
        row["Hi−En(v2)"] = row["OOF-Hi"] - np.mean([row["ng/en_v2"], row["g/en_v2"]])
    return row


def dev_table(table, score):
    row = {}
    for name, (p, cells) in DEV_COLUMNS.items():
        m = ((table["protocol"] == p) & table["cell"].isin(cells)).to_numpy()
        row[name] = compute_eer(score[m], table.loc[m, "label"])
    row["VAL4"] = np.mean([row[c] for c in ("ng/En", "g/En", "ng/Ur", "g/Ur")])
    row["Ur−En-MAV"] = np.mean([row["ng/Ur"], row["g/Ur"]]) - np.mean([row["ng/En-MAV"], row["g/En-MAV"]])
    return row


class Boot:
    """Bootstrap theo người mặt với trọng số: mỗi lần rút là một vectơ đếm số lần mỗi người được chọn."""

    def __init__(self, table, kind, n, seed):
        people = sorted(table["face_person"].unique())
        index = {p: i for i, p in enumerate(people)}
        self.pidx = table["face_person"].map(index).to_numpy()
        rng = np.random.default_rng(seed)
        self.counts = np.stack([np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
                                for _ in range(n)]).astype(np.float32)
        self.table, self.kind = table, kind
        self.groups = ([(f"{p}/{c}", cell_mask(table, c, p)) for c, p in OOF_CELLS if cell_mask(table, c, p).any()]
                       if kind == "oof" else
                       [(name, ((table["protocol"] == p) & table["cell"].isin(cells)).to_numpy())
                        for name, (p, cells) in DEV_COLUMNS.items()])

    def eers(self, score):
        # Ma trận (số lần rút × số ô) EER cho một cột điểm.
        out = {}
        labels = self.table["label"].to_numpy()
        for name, m in self.groups:
            idx = np.flatnonzero(m)
            order = idx[np.argsort(-score[idx], kind="mergesort")]
            l = labels[order].astype(np.float32)
            w = self.counts[:, self.pidx[order]]
            tp, fp = np.cumsum(w * l, axis=1), np.cumsum(w * (1 - l), axis=1)
            P, N = tp[:, -1:], fp[:, -1:]
            fnr, fpr = 1 - tp / np.maximum(P, 1e-9), fp / np.maximum(N, 1e-9)
            k = np.argmin(np.abs(fnr - fpr), axis=1)
            r = np.arange(len(k))
            out[name] = 100 * (fnr[r, k] + fpr[r, k]) / 2
        df = pd.DataFrame(out)
        if self.kind == "oof":
            df["OOF4"] = df[[f"{p}/{c}" for c in EN_CELLS for p in ("ng", "g")]].mean(axis=1)
            if "ng/hi_ext" in df:
                df["OOF-Hi"] = df[["ng/hi_ext", "g/hi_ext"]].mean(axis=1)
        else:
            df["VAL4"] = df[["ng/En", "g/En", "ng/Ur", "g/Ur"]].mean(axis=1)
        return df


boot_oof, boot_dev = Boot(oof, "oof", N_BOOT, BOOT_SEED), Boot(dev, "dev", N_BOOT, BOOT_SEED)


def paired(a_oof, b_oof, a_dev, b_dev):
    # Hiệu EER(a) − EER(b) (âm: a tốt hơn) trên cùng bộ mẫu bootstrap, cho mọi ô OOF và dev.
    res = {}
    for boot, a, b, table_fn, table in ((boot_oof, a_oof, b_oof, oof_table, oof), (boot_dev, a_dev, b_dev, dev_table, dev)):
        da, db = boot.eers(a), boot.eers(b)
        pa, pb = table_fn(table, a), table_fn(table, b)
        for c in da.columns:
            delta = da[c] - db[c]
            res[c] = {"delta": float(pa[c] - pb[c]), "ci95": [float(delta.quantile(0.025)), float(delta.quantile(0.975))],
                      "p_better": float((delta < 0).mean())}
    return res


def verdict(r, floor):
    # Luật đọc ghi trước (README ABL-01 §2), áp cho hiệu "bỏ thành phần − giữ thành phần" (dương: thành phần có ích).
    lo, hi = r["ci95"]
    if (lo > 0 or hi < 0) and abs(r["delta"]) > 2 * floor:
        return "có ích" if r["delta"] > 0 else "có hại"
    if -EQUIV_MARGIN <= lo and hi <= EQUIV_MARGIN:
        return "không đóng góp"
    return "chưa kết luận"


# Giới thật (chỉ cho phép chẩn đoán "trần của cổng giới", không dùng được khi thi)
for t in (oof, dev):
    t["true_pf"] = (t["face_person"].map(gender_of) == "M").astype(float)
    t["true_pv"] = (t["voice_person"].map(gender_of) == "M").astype(float)
print("người thiếu giới:", int(oof["face_person"].map(gender_of).isna().sum() + dev["face_person"].map(gender_of).isna().sum()))

# %% [markdown]
# ## Cell 3. Các nhánh ANINFO-01 ở mức hệ
#
# Nhánh A10 và A11 so với đối chứng L00 (cùng seed 1, 2, 3); bản lặp A12 so với L01 (cùng seed 4, 5, 6). Hiệu Δ = EER(nhánh) − EER(đối chứng): âm nghĩa là AnInfoNCE tốt hơn. Sàn seed s = |OOF4 H7(L01) − OOF4 H7(L00)|.
#
# Nhãn (luật ghi trước): "có lợi" khi CI 95 % nằm trọn dưới 0 và |Δ| > 2s; "có hại" khi CI nằm trọn trên 0 và |Δ| > 2s; "không khác" khi CI nằm trong ±0.3; còn lại "chưa kết luận". ĐẠT khi A10 "có lợi" và A12 − L01 ≤ −s.
#
# Hai chẩn đoán: D1 là số chiều hiệu dụng của λ (512 = đẳng hướng), đọc từ file kết quả của nhánh; D2 thay luồng `lpca` (tương đồng đã học) bằng `t3cos` (cos thường của cùng lớp chiếu) trong H7 của nhánh.

# %%
print("[cell] 3. các nhánh ANINFO-01 ở mức hệ", flush=True)
assert use_arm_controls, "cần relay abl của ABL-01 (đối chứng L00, I00, X00)"
CONTROL_OF = {"A10": "L00", "A11": "L00", "A12": "L01"}


def label(r, floor):
    lo, hi = r["ci95"]
    if hi < 0 and abs(r["delta"]) > 2 * floor:
        return "có lợi"
    if lo > 0 and abs(r["delta"]) > 2 * floor:
        return "có hại"
    if -EQUIV_MARGIN <= lo and hi <= EQUIV_MARGIN:
        return "không khác"
    return "chưa kết luận"


def tables_for(tag, swap_cos=False):
    folders = dict(base_folders)
    folders["rfx"] = head_folder("rfx", tag)
    assert folders["rfx"] is not None, f"không thấy output của nhánh {tag}"
    o2, d2 = merged(folders, "oof"), merged(folders, "dev")
    assert (o2["key"].to_numpy() == oof["key"].to_numpy()).all() and (d2["key"].to_numpy() == dev["key"].to_numpy()).all()
    if swap_cos:
        for t, part in ((o2, "oof"), (d2, "dev")):
            raw = pd.read_csv(folders["rfx"] / f"streams_rfx_{part}.csv").set_index("key")["t3cos"]
            base_key = np.where(t["cell"] == "en_v2", t["key"].str.replace("_v2$", "", regex=True), t["key"])
            t["lpca"] = raw.loc[base_key].to_numpy()
    for t in (o2, d2):
        t["true_pf"], t["true_pv"] = 0.0, 0.0
    return o2, d2


def build(o2, d2):
    r7 = system(o2, d2, ALL_STREAMS)
    r8, choice = tuned(o2, d2, ALL_STREAMS)
    return {"H6": r7["H6"], "H7": r7["H7"], "H8": r8, "lpca": (o2["lpca"].to_numpy(), d2["lpca"].to_numpy())}, choice


present = [t for t in ("A10", "A11", "A12") if head_folder("rfx", t) is not None]
print("nhánh có output:", present, flush=True)
built, choices = {}, {}
for tag in sorted({CONTROL_OF[t] for t in present} | {"L00", "L01"}) + present:
    t0 = time.time()
    built[tag], choices[tag] = build(*tables_for(tag))
    print(f"  dựng {tag}: OOF4 H7 {oof4(oof, built[tag]['H7'][0]):.3f} [{time.time() - t0:.0f} s]", flush=True)

floor_r = paired(built["L01"]["H7"][0], built["L00"]["H7"][0], built["L01"]["H7"][1], built["L00"]["H7"][1])
floor = abs(floor_r["OOF4"]["delta"])
print(f"sàn seed (L01 − L00, OOF4 H7): {floor:.3f}", flush=True)

results = {"seed_floor": floor, "control_of": CONTROL_OF, "arms": {}}
for tag in present:
    c = CONTROL_OF[tag]
    r = {"control": c, "chosen_H8": choices[tag]}
    for h in ("H6", "H7", "H8", "lpca"):
        r[h] = paired(built[tag][h][0], built[c][h][0], built[tag][h][1], built[c][h][1])
    r["label_H7_OOF4"] = label(r["H7"]["OOF4"], floor)
    res_json = list(head_folder("rfx", tag).glob("results_*.json"))
    lam = json.load(open(res_json[0], encoding="utf-8")).get("lam_final") if res_json else None
    r["D1_lambda"] = [{k: v for k, v in x.items() if k != "lam"} for x in lam if x] if lam else None
    o3, d3 = tables_for(tag, swap_cos=True)
    cos7 = system(o3, d3, ALL_STREAMS)["H7"]
    r["D2_cos_minus_learned"] = paired(cos7[0], built[tag]["H7"][0], cos7[1], built[tag]["H7"][1])
    results["arms"][tag] = r
    print(f"  {tag} − {c}: ΔOOF4 H7 {r['H7']['OOF4']['delta']:+.3f} {np.round(r['H7']['OOF4']['ci95'], 3).tolist()} → {r['label_H7_OOF4']}"
          f" | ΔOOF4 H6 {r['H6']['OOF4']['delta']:+.3f} | Δ lpca {r['lpca']['OOF4']['delta']:+.3f}"
          f" | ΔVAL4 H7 {r['H7']['VAL4']['delta']:+.3f} | D2 {r['D2_cos_minus_learned']['OOF4']['delta']:+.3f}"
          f" | λ số chiều hiệu dụng {[round(x['eff_dim'], 1) for x in (r['D1_lambda'] or [])]}", flush=True)

a10, a12 = results["arms"].get("A10"), results["arms"].get("A12")
if a10 and a12:
    passed = a10["label_H7_OOF4"] == "có lợi" and a12["H7"]["OOF4"]["delta"] <= -floor
    results["verdict"] = "ĐẠT" if passed else "KHÔNG ĐẠT"
elif a10:
    results["verdict"] = "thiếu bản lặp A12"
else:
    results["verdict"] = "thiếu A10"
if results["arms"].get("A11", {}).get("label_H7_OOF4") == "có lợi" and results["verdict"] != "ĐẠT":
    results["note_A11"] = "A11 có lợi nhưng chưa có bản lặp: cần bản lặp, không kết luận"
print("KẾT LUẬN theo luật ghi trước:", results["verdict"], results.get("note_A11", ""), flush=True)

rows = []
for tag, r in results["arms"].items():
    for h in ("H7", "H6", "H8", "lpca"):
        rows.append({"nhánh": tag, "đối chứng": r["control"], "hệ": h, **{f"Δ {k}": r[h][k]["delta"] for k in ("OOF4", "VAL4", "g/v4_en", "g/en_ext", "ng/v4_en", "ng/en_ext") if k in r[h]}})
summary = pd.DataFrame(rows)
print(summary.round(3).to_string(index=False))

# %% [markdown]
# ## Cell 4. Lưu kết quả

# %%
print("[cell] 4. lưu kết quả", flush=True)
summary.to_csv(OUT / "aninfo_summary.csv", index=False)
json.dump(results, open(OUT / "results_aninfo.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / "results_aninfo.json", flush=True)
