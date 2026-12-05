# %% [markdown]
# # 31. Ablation và chẩn đoán: đóng góp của từng thành phần (ABL-01)
#
# Notebook này trả lời câu hỏi "thành phần nào của ba hệ IC-Fusion thật sự mang lợi, ở ô nào, và vì sao", theo kế hoạch ghi trước ở `Experiment/ABL-01/README.md`. Nó không học lại đầu nào: mọi phép tính dùng bảng luồng điểm mà các notebook 20, 21, 22 đã lưu, nên chạy trên CPU.
#
# Ba hệ được dựng lại từ bảng luồng đúng như notebook 20, 23 và 30: H6 là bộ trộn RFX (dòng 6), H7 là F1s′ cộng logit RFX theo tỉ lệ 1 : 1 (dòng 7), H8 là H7 với độ chuẩn hoá của bộ trộn và tỉ lệ RFX chọn trên OOF (dòng 8). Trên điểm OOF, mọi bộ trộn được học chéo theo fold, nên điểm của một cặp thử không đến từ bộ trộn đã thấy chính cặp đó.
#
# Các phần của notebook: kiểm tái lập (dựng lại dòng 3, 6, 7, 8 và so với file điểm chính thức), bỏ một / thêm một và giá trị Shapley theo nhóm luồng, vai trò của điều kiện giới và tuổi, độ nhạy của bộ trộn, độ bổ trợ giữa các luồng, số seed, phân tầng lỗi, chẩn đoán từng dòng của bảng so sánh, và cuối cùng là các nhánh học lại của mức B nếu output của chúng đã được gắn.
#
# Cần gắn: `flag2027-1354-traindev-p`, relay `feats` (cặp thử, fold, đặc trưng ImageBind), relay `streams` (bảng luồng của 20, 21, 22). Gắn thêm nếu có: relay `final` (điểm dòng 1–8), dataset `flag2027-r01-hindi-p` (ô Hindi chỉ để chấm), relay `abl` (các nhánh mức B). CPU, khoảng 30–60 phút.

# %% [markdown]
# ## Cell 1. Chuẩn bị
#
# Khối Cấu hình ghi tên luồng, nhóm luồng của phép Shapley, lưới tinh chỉnh của H8 (như notebook 30) và số lần bootstrap. Bootstrap rút lại người mặt có hoàn lại, và cùng một bộ mẫu được dùng cho mọi hệ và mọi nhánh, nên hiệu giữa hai hệ là hiệu ghép cặp.

# %%
print("[cell] 1. chuẩn bị: thư viện, cấu hình, bảng luồng", flush=True)
print("[boot] 31: ablation và chẩn đoán", flush=True)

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

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_31")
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
# ## Cell 3. Kiểm tái lập
#
# Trước khi phân tích, notebook dựng lại các dòng của bảng từ đầu vào và so với file điểm chính thức: dòng 3 (cos ImageBind, tính lại từ đặc trưng), dòng 6 (bộ trộn RFX trên bảng luồng), dòng 7 (F1s′ + RFX) và dòng 8 (bản tinh chỉnh). Nếu phần dựng lại khớp, các phép ablation phía sau dùng đúng hệ đã báo trong bảng. Notebook cũng ghi phiên bản của mọi file đầu vào (đường dẫn, kích thước, mã băm) để người khác chạy lại được.

# %%
print("[cell] 3. kiểm tái lập", flush=True)
import hashlib

repro = {}
official = {}
for path in find_any("scores_row*.csv"):           # relay final và streams; bỏ file của các nhánh mức B
    if not any(part.startswith("abl_") for part in path.parts):
        official.setdefault(path.stem.replace("scores_", ""), pd.read_csv(path))
print("file điểm chính thức:", sorted(official))


def compare(name, table, mine):
    if name not in official:
        repro[name] = "không có file chính thức"
        return
    ref = official[name].set_index("key").loc[table["key"], "score"].to_numpy()
    diff = float(np.max(np.abs(ref - mine)))
    rho = float(spearmanr(ref, mine)[0])
    eer_ref, eer_mine = dev_table(table, ref)["VAL4"], dev_table(table, mine)["VAL4"]
    repro[name] = {"max_abs_diff": diff, "spearman": rho, "VAL4_official": eer_ref, "VAL4_rebuilt": eer_mine}
    print(f"  {name}: lệch tuyệt đối lớn nhất {diff:.2e}, Spearman {rho:.6f}, VAL4 {eer_ref:.3f} / {eer_mine:.3f}")


# Kiểm luôn trên bảng luồng của đợt 3 (bảng đã cho ra các dòng 6–8), kể cả khi gốc phân tích là nhánh đối chứng mức B.
w3_oof, w3_dev = (merged(wave3, "oof"), merged(wave3, "dev")) if use_arm_controls else (oof, dev)
w3_oof = w3_oof[w3_oof["cell"] != "hi_ext"].reset_index(drop=True)
base_h = system(w3_oof, w3_dev, ALL_STREAMS)
compare("row6_rfx", w3_dev, base_h["H6"][1])
compare("row7_icfusion_full", w3_dev, base_h["F1"][1] + w3_dev["rfx_logit_official"].to_numpy())
(h8_oof, h8_dev), h8_choice = tuned(w3_oof, w3_dev, ALL_STREAMS)
repro["row8_chosen"] = h8_choice
compare("row8_ours_tuned", w3_dev, h8_dev)
if True:
    try:
        def load_feature(kind, name):
            path = find_file(f"{kind}_{name}.npy")
            index = pd.read_csv(path.parent / f"{kind}s_index.csv")
            return np.load(path, mmap_mode="r"), dict(zip(index["relpath"], range(len(index))))
        F_ib, f_row = load_feature("face", "imagebind")
        V_ib, v_row = load_feature("voice", "imagebind")
        fi, vi = dev["key"].map(dict(zip(dev_trials["key"], dev_trials["face"]))).map(f_row), \
            dev["key"].map(dict(zip(dev_trials["key"], dev_trials["voice"]))).map(v_row)
        a, b = np.asarray(F_ib[fi.to_numpy().astype(int)], float), np.asarray(V_ib[vi.to_numpy().astype(int)], float)
        cos = (a / np.linalg.norm(a, axis=1, keepdims=True) * (b / np.linalg.norm(b, axis=1, keepdims=True))).sum(1)
        compare("row3_ib", dev, cos)
    except FileNotFoundError as e:
        repro["row3_ib"] = f"bỏ qua: {e}"
inputs = []
for pattern in ("streams_*_dev.csv", "streams_*_oof.csv", "oof_trials*.csv", "dev_trials.csv", "folds.csv", "results_*.json", "scores_row*.csv"):
    for p in find_any(pattern):
        inputs.append({"file": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
print("số file đầu vào đã ghi mã băm:", len(inputs))

# %% [markdown]
# ## Cell 4. Bỏ một, thêm một và giá trị Shapley theo nhóm luồng
#
# Tám nhóm luồng là tám "người chơi". Với mỗi tập con trong 2⁸ = 256 tập, hệ được dựng lại đúng cấu trúc của H7 (F1s′ trên phần luồng của 22 / 21, bộ trộn RFX trên phần luồng của 20, cộng hai logit), và giá trị của tập là −EER từng ô. Từ cùng 256 tập ta có ba thước đo: bỏ một (hệ đầy đủ trừ một nhóm: phần đóng góp riêng, không ai thay được), thêm một (nhóm đứng riêng), và Shapley (chia phần lợi của hệ đầy đủ một cách công bằng khi các nhóm trùng thông tin). Một nhóm có Shapley lớn mà bỏ một gần 0 là nhóm thừa: thông tin của nó đã có ở nhóm khác.

# %%
print("[cell] 4. bỏ một, thêm một, Shapley", flush=True)
players = list(GROUPS)
subset_scores = {}
t0 = time.time()
for r in range(len(players) + 1):
    for combo in itertools.combinations(players, r):
        streams = [s for g in combo for s in GROUPS[g]]
        if not streams:
            subset_scores[combo] = (np.zeros(len(oof)), np.zeros(len(dev)))
            continue
        subset_scores[combo] = system(oof, dev, streams)["H7"]
    print(f"  tập cỡ {r}: xong [{time.time() - t0:.0f} s]", flush=True)

full = tuple(players)
point_rows, boot_store = {}, {}
for combo, (so, sd) in subset_scores.items():
    if not combo:
        continue
    point_rows[combo] = {**oof_table(oof, so), **dev_table(dev, sd)}
chance = {c: 50.0 for c in point_rows[full]}
shap_boot = Boot(oof, "oof", N_BOOT_SHAPLEY, BOOT_SEED + 1), Boot(dev, "dev", N_BOOT_SHAPLEY, BOOT_SEED + 1)
for combo, (so, sd) in subset_scores.items():
    if combo:
        boot_store[combo] = pd.concat([shap_boot[0].eers(so), shap_boot[1].eers(sd)], axis=1)
columns = list(boot_store[full].columns)
empty_boot = pd.DataFrame(50.0, index=boot_store[full].index, columns=columns)


def value(combo, boot=False):
    if not combo:
        return empty_boot if boot else pd.Series(chance)
    return -(boot_store[combo] if boot else pd.Series(point_rows[combo]))


n = len(players)
shapley, shapley_ci, loo, add_one, shapley_boot = {}, {}, {}, {}, {}
for p in players:
    phi, phi_boot = 0, 0
    others = [q for q in players if q != p]
    for r in range(n):
        for combo in itertools.combinations(others, r):
            weight = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            with_p = tuple(q for q in players if q in combo or q == p)
            without = tuple(q for q in players if q in combo)
            phi = phi + weight * (value(with_p) - (value(without) if without else -pd.Series(chance)))
            phi_boot = phi_boot + weight * (value(with_p, True) - (value(without, True) if without else -empty_boot))
    shapley[p] = phi
    shapley_boot[p] = phi_boot
    shapley_ci[p] = {c: [float(phi_boot[c].quantile(0.025)), float(phi_boot[c].quantile(0.975))] for c in columns}
    rest = tuple(q for q in players if q != p)
    loo[p] = pd.Series(point_rows[rest]) - pd.Series(point_rows[full])          # dương: bỏ nhóm thì tệ hơn
    add_one[p] = pd.Series(point_rows[(p,)])
shapley_table = pd.DataFrame(shapley).T[columns]
loo_table = pd.DataFrame(loo).T
add_table = pd.DataFrame(add_one).T
print("Shapley (EER giảm nhờ nhóm, điểm):")
print(shapley_table[[c for c in ("OOF4", "OOF-Hi", "VAL4", "ng/Ur", "g/Ur") if c in shapley_table]].round(2).to_string())
print("Bỏ một (EER tăng khi bỏ nhóm):")
print(loo_table[[c for c in ("OOF4", "OOF-Hi", "VAL4") if c in loo_table]].round(2).to_string())
interaction = {}
for a_, b_ in itertools.combinations(players, 2):
    rest = tuple(q for q in players if q not in (a_, b_))
    both, only_a, only_b = full, tuple(q for q in players if q != b_), tuple(q for q in players if q != a_)
    interaction[f"{a_} × {b_}"] = float(point_rows[only_a]["OOF4"] + point_rows[only_b]["OOF4"]
                                        - point_rows[both]["OOF4"] - point_rows[rest]["OOF4"]) if rest else float("nan")
print("tương tác (OOF4; dương: hai nhóm bổ trợ):", {k: round(v, 2) for k, v in sorted(interaction.items(), key=lambda x: -x[1])[:6]})

# Bỏ một theo cấu trúc H8: với hệ đầy đủ và mỗi tập "bỏ một nhóm", C của F1s′ và tỉ lệ RFX được chọn lại trên OOF.
h8_scores = {}
for combo in [full] + [tuple(q for q in players if q != p) for p in players]:
    streams = [s for g in combo for s in GROUPS[g]]
    h8_scores[combo], _ = tuned(oof, dev, streams)
loo_h8 = {}
for p in players:
    r = h8_scores[tuple(q for q in players if q != p)]
    loo_h8[p] = paired(r[0], h8_scores[full][0], r[1], h8_scores[full][1])
print("Bỏ một theo H8 (ΔOOF4):", {p: round(v["OOF4"]["delta"], 2) for p, v in loo_h8.items()}, flush=True)

# %% [markdown]
# ## Cell 5. Điều kiện giới và tuổi (CAIF)
#
# Ba chế độ cho F1s′: không điều kiện, điều kiện như cột riêng, và CAIF (thêm tích luồng × điều kiện); bộ trộn RFX bật / tắt tích ở file "ng". Tiếp theo là bỏ từng điều kiện trong sáu, và một phép chẩn đoán: thay giới đoán bằng giới thật của người trong cặp. Hiệu giữa giới thật và giới đoán là trần của mọi cải tiến bộ đoán giới; phép này không dùng được khi thi.

# %%
print("[cell] 5. điều kiện giới và tuổi", flush=True)
reference = system(oof, dev, ALL_STREAMS)
cond_arms = {
    "F1 không điều kiện": system(oof, dev, ALL_STREAMS, f1_mode="none"),
    "F1 điều kiện là cột": system(oof, dev, ALL_STREAMS, f1_mode="main"),
    "RFX không tích ở ng": system(oof, dev, ALL_STREAMS, products=False),
    "giới thật (chẩn đoán)": system(oof, dev, ALL_STREAMS, oracle=True),
}
for c in F1_CONDITIONS:
    cond_arms[f"bỏ điều kiện {c}"] = system(oof, dev, ALL_STREAMS, drop=(c,))
condition_results = {}
for name, r in cond_arms.items():
    condition_results[name] = paired(r["H7"][0], reference["H7"][0], r["H7"][1], reference["H7"][1])
    d = condition_results[name]
    print(f"  {name}: ΔOOF4 {d['OOF4']['delta']:+.2f} {d['OOF4']['ci95']} | ΔVAL4 {d['VAL4']['delta']:+.2f}")

# %% [markdown]
# ## Cell 6. Độ nhạy của tầng trộn
#
# Lưới C của bộ trộn F1s′ và tỉ lệ RFX (như notebook 30, nhưng in cả bảng), bộ trộn RFX dùng chung cho hai giao thức thay vì riêng từng giao thức, và thay luồng `rfx_ib` (ImageBind có LoRA C1) bằng `xall_ib` (ImageBind gốc) để đo LoRA C1 ở mức hệ.

# %%
print("[cell] 6. độ nhạy của tầng trộn", flush=True)
mixer_grid = []
rfx_o = cross_fit(oof, lambda t: rfx_fit(t, ALL_STREAMS))
rfx_d = full_fit(oof, dev, lambda t: rfx_fit(t, ALL_STREAMS))
for C in GRID_C:
    f1_o = cross_fit(oof, lambda t: f1_fit(t, ALL_STREAMS, "caif", C))
    f1_d = full_fit(oof, dev, lambda t: f1_fit(t, ALL_STREAMS, "caif", C))
    for w in GRID_RFX_WEIGHT:
        so, sd = 2 * ((1 - w) * f1_o + w * rfx_o), 2 * ((1 - w) * f1_d + w * rfx_d)
        mixer_grid.append({"C": C, "rfx_weight": w, **oof_table(oof, so), **dev_table(dev, sd)})
mixer_grid = pd.DataFrame(mixer_grid)
print(mixer_grid[["C", "rfx_weight", "OOF4", "VAL4"]].round(2).to_string(index=False))
pooled = system(oof, dev, ALL_STREAMS, pooled=True)
swap = oof.copy(), dev.copy()
for t in swap:
    t["rfx_ib"] = t["xall_ib"]
no_c1 = system(swap[0], swap[1], ALL_STREAMS)
no_c1_scores = no_c1["H7"]
mixer_tests = {"RFX một bộ trộn chung": paired(pooled["H7"][0], reference["H7"][0], pooled["H7"][1], reference["H7"][1]),
               "rfx_ib (C1) → ImageBind gốc": paired(no_c1["H7"][0], reference["H7"][0], no_c1["H7"][1], reference["H7"][1])}
for k, v in mixer_tests.items():
    print(f"  {k}: ΔOOF4 {v['OOF4']['delta']:+.2f} {v['OOF4']['ci95']} | ΔVAL4 {v['VAL4']['delta']:+.2f}")

# %% [markdown]
# ## Cell 7. Độ bổ trợ giữa các luồng và dư địa của tầng trộn
#
# Tương quan hạng giữa mọi cặp luồng, tính riêng trên cặp đúng và cặp sai của OOF tiếng Anh (hai luồng tương quan thấp trên cặp sai là hai luồng sai ở những chỗ khác nhau). Sau đó, ở ngưỡng EER của từng luồng, đếm tỉ lệ cặp mà mọi luồng cùng sai (không cách trộn nào cứu được) và tỉ lệ cặp mà ít nhất một luồng đúng nhưng H7 sai (phần một bộ trộn tốt hơn, ví dụ trộn theo từng cặp, còn có thể lấy).

# %%
print("[cell] 7. độ bổ trợ, dư địa của tầng trộn", flush=True)
en = oof[oof["cell"].isin(EN_CELLS)]
corr = {lab: en.loc[en["label"] == lab, ALL_STREAMS].rank().corr() for lab in (1, 0)}
headroom = {}
for c, p in OOF_CELLS:
    m = cell_mask(oof, c, p)
    if not m.any():
        continue
    d = oof[m]
    wrong = []
    for s in ALL_STREAMS:
        fpr, tpr, thr = roc_curve(d["label"], d[s])
        t = thr[np.nanargmin(np.abs((1 - tpr) - fpr))]
        wrong.append(((d[s] >= t).to_numpy() != (d["label"] == 1).to_numpy()))
    wrong = np.array(wrong)
    h = reference["H7"][0][m]
    fpr, tpr, thr = roc_curve(d["label"], h)
    t = thr[np.nanargmin(np.abs((1 - tpr) - fpr))]
    h_wrong = (h >= t) != (d["label"] == 1).to_numpy()
    headroom[f"{p}/{c}"] = {"H7_sai_%": 100 * h_wrong.mean(), "mọi_luồng_sai_%": 100 * wrong.all(0).mean(),
                            "có_luồng_đúng_mà_H7_sai_%": 100 * (h_wrong & ~wrong.all(0)).mean()}
headroom = pd.DataFrame(headroom).T
print(headroom.round(2).to_string())

# %% [markdown]
# ## Cell 8. Số seed
#
# Đầu CA lấy trung bình z-score của nhiều seed; RFX lấy trung bình cos của ba seed. Ở đây hệ H7 được dựng lại với k seed đầu tiên (CA: 1, 2, 3, 5, …; RFX: 1, 2, 3), các luồng khác giữ nguyên. Đường cong cho biết ensemble seed đã bão hoà chưa. Với RFX chỉ luồng cos được tính lại theo seed; luồng độ dài vector vẫn là trung bình ba seed.

# %%
print("[cell] 8. số seed", flush=True)
seed_curve, seed_scores = [], {}
if "abl_I01" in {p.parent.name for p in find_any("streams_ca_dev.csv")} and use_arm_controls:
    # I00 (seed 0–4) + I01 (seed 5–9) = bộ 10 seed gốc: ghép điểm từng seed của I01 thành ca_s5 … ca_s9
    i01 = head_folder("ca", "I01")
    for part, table in (("oof", oof), ("dev", dev)):
        extra = pd.read_csv(i01 / f"streams_ca_{part}.csv")
        extra = extra[["key"] + [c for c in extra.columns if c.startswith("ca_s")]]
        extra = extra.rename(columns={c: f"ca_s{int(c[4:]) + 5}" for c in extra.columns if c.startswith("ca_s")})
        extra = table[["key"]].assign(key=table["key"].str.replace("_v2$", "", regex=True)).merge(extra, on="key", how="left")
        for c in extra.columns[1:]:
            table[c] = extra[c].to_numpy()
ca_cols = sorted([c for c in oof.columns if c.startswith("ca_s")], key=lambda c: int(c[4:]))
t3_cols = sorted([c for c in oof.columns if c.startswith("t3_s")], key=lambda c: int(c[4:]))
for head, cols, target in (("CA", ca_cols, "ca"), ("RFX", t3_cols, "lpca")):
    if not cols or not all(c in dev.columns for c in cols):
        print(f"  {head}: không có điểm từng seed trên cả OOF và dev")
        continue
    for k in sorted({1, 2, 3, 5, 7, len(cols)} & set(range(1, len(cols) + 1))):
        o2, d2 = oof.copy(), dev.copy()
        o2[target], d2[target] = o2[cols[:k]].mean(axis=1), d2[cols[:k]].mean(axis=1)
        r = system(o2, d2, ALL_STREAMS)
        seed_curve.append({"đầu": head, "số seed": k, **oof_table(o2, r["H7"][0]), **dev_table(d2, r["H7"][1])})
        seed_scores[(head, k)] = r["H7"]
seed_curve = pd.DataFrame(seed_curve)
if len(seed_curve):
    print(seed_curve[["đầu", "số seed", "OOF4", "VAL4"]].round(2).to_string(index=False))

# %% [markdown]
# ## Cell 9. Phân tầng lỗi và chẩn đoán từng dòng của bảng
#
# Với mỗi dòng của bảng so sánh (file `scores_row*.csv`) và mỗi hệ dựng lại, notebook tính các con số dùng để giải thích kết quả:
#
# - EER từng cột và VAL4; với dòng có nhiều seed: độ lệch chuẩn giữa các seed.
# - Mức dựa vào giới: ở file "ng", AUC phân biệt cặp sai khác giới với cặp sai cùng giới theo điểm (gần 1: mô hình chủ yếu dùng giới để loại cặp sai), và hiệu EER(g) − EER(ng).
# - Khoảng cách ngôn ngữ: EER trên Urdu trừ EER trên tiếng Anh của cùng 14 người MAV (`en_ext`).
# - Khoảng cách miền: EER của người bản 4 so với người MAV ở tiếng Anh.
# - Tỉ lệ cặp sai bị nhận nhầm theo chênh tuổi đoán (ba khoảng), ở ngưỡng EER của file.

# %%
print("[cell] 9. phân tầng lỗi, chẩn đoán từng dòng", flush=True)
dev_info = dev_trials.set_index("key")


def diagnose(scores):
    s = dev_trials[["key", "cell", "protocol", "label", "face_person", "same_gender"]].merge(scores[["key", "score"]], on="key")
    out = dev_table(s, s["score"].to_numpy())
    ng_neg = s[(s["protocol"] == "ng") & (s["label"] == 0)]
    if ng_neg["same_gender"].nunique() == 2:
        out["AUC_giới_ở_ng"] = float(roc_auc_score(ng_neg["same_gender"], ng_neg["score"]))
    out["g−ng(En)"] = out["g/En"] - out["ng/En"]
    v4 = s[s["cell"] == "v4_en"]
    mav = s[s["cell"] == "en_ext"]
    out["v4−MAV(En)"] = (np.mean([compute_eer(v4.loc[v4["protocol"] == p, "score"], v4.loc[v4["protocol"] == p, "label"]) for p in ("ng", "g")])
                         - np.mean([compute_eer(mav.loc[mav["protocol"] == p, "score"], mav.loc[mav["protocol"] == p, "label"]) for p in ("ng", "g")]))
    return out


row_diag = {}
for name, s in sorted(official.items()):
    if {"key", "score"} <= set(s.columns):
        row_diag[name] = diagnose(s)
for prefix in ("row1_btc", "row2_fop", "row4", "row5"):
    per_seed = [v for k, v in row_diag.items() if k.startswith(prefix + "_s")]
    if len(per_seed) > 1:
        frame = pd.DataFrame(per_seed)
        row_diag[prefix + " (trung bình seed)"] = {**frame.mean().to_dict(), **{f"sd_{c}": float(frame[c].std()) for c in ("VAL4", "ng/En", "g/En", "ng/Ur", "g/Ur")}}
        # ghép seed như notebook 40: trung bình điểm thô của các seed
        names = [k for k in official if k.startswith(prefix + "_s")]
        joined = official[names[0]][["key"]].copy()
        joined["score"] = np.mean([official[k].set_index("key").loc[joined["key"], "score"].to_numpy() for k in names], axis=0)
        row_diag[prefix + " (ghép seed)"] = diagnose(joined)
row_diag = pd.DataFrame(row_diag).T
print(row_diag[[c for c in ("VAL4", "AUC_giới_ở_ng", "g−ng(En)", "Ur−En-MAV", "v4−MAV(En)", "sd_VAL4") if c in row_diag]].round(2).to_string())

age_strata = {}
for name, (so, sd) in (("H7", reference["H7"]),):
    d = dev.assign(score=sd, gap=np.abs(dev["agef"] - dev["agev"]))
    for p in ("ng", "g"):
        dd = d[d["protocol"] == p]
        fpr, tpr, thr = roc_curve(dd["label"], dd["score"])
        t = thr[np.nanargmin(np.abs((1 - tpr) - fpr))]
        neg = dd[dd["label"] == 0]
        bins = pd.qcut(neg["gap"], 3, labels=["chênh tuổi nhỏ", "vừa", "lớn"])
        age_strata[f"{name} {p}"] = (neg["score"] >= t).groupby(bins).mean().mul(100).round(2).to_dict()
print("tỉ lệ cặp sai bị nhận nhầm theo chênh tuổi đoán (%):", age_strata)

# %% [markdown]
# ## Cell 10. Mức B: các nhánh học lại
#
# Mỗi nhánh mức B là một lượt chạy lại notebook 20, 21 hoặc 22 với một thay đổi (biến `ABL`), output nằm trong thư mục `abl_<tag>`. Ở đây mỗi nhánh thay bảng luồng của đúng đầu học đó trong bảng gốc, rồi dựng lại H6, H7 và H8 (H8 chỉnh lại C và tỉ lệ RFX trên OOF của chính nhánh). Hiệu so với đối chứng cùng đầu được đọc theo luật ghi trước: "có ích" khi CI 95 % không chứa 0 và hiệu lớn hơn hai lần sàn seed; "không đóng góp" khi CI nằm trong ±0,3; còn lại "chưa kết luận". Sàn seed đo bằng hai đối chứng chạy với hai bộ seed khác nhau (L00 / L01, I00 / I01).

# %%
print("[cell] 10. mức B: các nhánh học lại", flush=True)
arm_dirs = sorted({p.parent for p in find_any("streams_*_dev.csv") if p.parent.name.startswith("abl_")})
HEAD_OF = {"rfx": "rfx", "ca": "ca", "f1": "f1"}
arms, arm_results, arm_scores = {}, {}, {}
for d in arm_dirs:
    tag = d.name[4:]
    head = [h for h in ("rfx", "ca", "f1") if (d / f"streams_{h}_dev.csv").exists()][0]
    config = {}
    for j in d.glob("results_*.json"):
        config = json.load(open(j, encoding="utf-8")).get("config", {})
    arms[tag] = {"head": head, "abl": config.get("abl", {}), "folder": d}
print("nhánh mức B:", {t: (a["head"], a["abl"]) for t, a in arms.items()})

floors = {}
if arms and use_arm_controls:
    base7 = system(oof, dev, ALL_STREAMS)
    (base8_o, base8_d), base8_choice = tuned(oof, dev, ALL_STREAMS)
    base = {"H6": base7["H6"], "H7": base7["H7"], "H8": (base8_o, base8_d)}
    for tag, a in arms.items():
        folders = dict(base_folders)
        folders[a["head"]] = a["folder"]
        o2, d2 = merged(folders, "oof"), merged(folders, "dev")
        assert (o2["key"].to_numpy() == oof["key"].to_numpy()).all() and (d2["key"].to_numpy() == dev["key"].to_numpy()).all()
        for t in (o2, d2):
            t["true_pf"], t["true_pv"] = 0.0, 0.0
        r7 = system(o2, d2, ALL_STREAMS)
        (r8_o, r8_d), choice = tuned(o2, d2, ALL_STREAMS)
        mine = {"H6": r7["H6"], "H7": r7["H7"], "H8": (r8_o, r8_d)}
        arm_results[tag] = {"head": a["head"], "abl": a["abl"], "chosen_H8": choice}
        arm_scores[tag] = mine
        for h in ("H6", "H7", "H8"):
            # hiệu "nhánh − đối chứng": dương nghĩa là thay đổi của nhánh làm hệ tệ hơn (thành phần bị bỏ có ích)
            arm_results[tag][h] = paired(mine[h][0], base[h][0], mine[h][1], base[h][1])
        print(f"  {tag} ({a['head']}): ΔOOF4 H7 {arm_results[tag]['H7']['OOF4']['delta']:+.2f} "
              f"{arm_results[tag]['H7']['OOF4']['ci95']} | ΔVAL4 H7 {arm_results[tag]['H7']['VAL4']['delta']:+.2f}", flush=True)
    for a_tag, b_tag in (("L01", "L00"), ("I01", "I00")):
        if a_tag in arm_results:
            floors[b_tag[0]] = abs(arm_results[a_tag]["H7"]["OOF4"]["delta"])
    for tag, r in arm_results.items():
        floor = floors.get(tag[0], SEED_FLOOR_DEFAULT)
        r["verdict_H7_OOF4"] = verdict(r["H7"]["OOF4"], floor)
        r["seed_floor"] = floor
    # kiểm tái lập: đối chứng học lại so với đợt 3 (cùng công thức, lượt GPU khác)
    for tag, head in (("L00", "rfx"), ("X00", "f1")):
        if tag in arms:
            w3 = pd.read_csv(wave3[head] / f"streams_{head}_dev.csv")
            ar = pd.read_csv(arms[tag]["folder"] / f"streams_{head}_dev.csv").set_index("key").loc[w3["key"]]
            num = [c for c in w3.columns if c in ar.columns and w3[c].dtype.kind == "f" and c not in ("label",)]
            repro[f"{tag} so với đợt 3"] = {c: float(spearmanr(w3[c], ar[c])[0]) for c in num}
    if "I00" in arms and "I01" in arms:
        w3 = pd.read_csv(wave3["ca"] / "streams_ca_dev.csv")
        i0 = pd.read_csv(arms["I00"]["folder"] / "streams_ca_dev.csv").set_index("key").loc[w3["key"]]
        i1 = pd.read_csv(arms["I01"]["folder"] / "streams_ca_dev.csv").set_index("key").loc[w3["key"]]
        ten = (i0[[c for c in i0.columns if c.startswith("ca_s")]].sum(1) + i1[[c for c in i1.columns if c.startswith("ca_s")]].sum(1)) / 10
        repro["I00 + I01 (10 seed) so với đợt 3"] = {"spearman": float(spearmanr(w3["ca"], ten)[0]),
                                                      "max_abs_diff": float(np.max(np.abs(w3["ca"].to_numpy() - ten.to_numpy())))}
    print("sàn seed:", floors, "| tái lập:", {k: v for k, v in repro.items() if "so với" in k})

# %% [markdown]
# ## Cell 10b. Kiểm chín giả thuyết ghi trước (H1–H9) và hiệu chỉnh Holm
#
# Mỗi giả thuyết ở mục 6 của README ABL-01 có một phép kiểm chính, viết thành một hiệu EER tính trên cùng bộ mẫu bootstrap. Giá trị p hai phía lấy từ bootstrap: hai lần tỉ lệ mẫu nằm ở phía bên kia số 0. Với giả thuyết dạng "không khác" (H3, H9), phép kiểm là tương đương: p là tỉ lệ mẫu lớn hơn nằm ngoài biên. Các giá trị p được hiệu chỉnh Holm; cột "đúng dự đoán" so điểm ước lượng với dự đoán đã ghi. Giả thuyết thiếu dữ liệu (chưa có nhánh mức B tương ứng) được liệt kê riêng.

# %%
print("[cell] 10b. giả thuyết H1–H9, hiệu chỉnh Holm", flush=True)


def both_rows(scores):
    return {**oof_table(oof, scores[0]), **dev_table(dev, scores[1])}


def samples_of(scores, columns):
    cells = pd.concat([boot_oof.eers(scores[0]), boot_dev.eers(scores[1])], axis=1)
    return cells[columns].mean(axis=1).to_numpy()


def delta(a, b, columns):
    # EER(a) − EER(b), trung bình trên các cột: điểm ước lượng và mẫu bootstrap ghép cặp
    point = float(np.mean([both_rows(a)[c] for c in columns]) - np.mean([both_rows(b)[c] for c in columns]))
    return point, samples_of(a, columns) - samples_of(b, columns)


def p_two_sided(s):
    return float(min(1.0, 2 * min((s <= 0).mean(), (s >= 0).mean())))


def p_equivalence(s, margin):
    return float(max((s >= margin).mean(), (s <= -margin).mean()))


def summary(point, s, p, met, note=""):
    return {"điểm": float(point), "ci95": [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))], "p": p,
            "đúng dự đoán": bool(met), "ghi chú": note}


G_CELLS, NG_CELLS = ["g/v4_en", "g/en_ext"], ["ng/v4_en", "ng/en_ext"]
UR, EN = ["ng/Ur", "g/Ur"], ["ng/En", "g/En"]
full_h7 = subset_scores[full]
hyp = {}
base_h = {}
if arm_scores:
    base7 = system(oof, dev, ALL_STREAMS)
    base_h = {"H6": base7["H6"], "H7": base7["H7"]}

if "L30" in arm_scores:
    pt, s = delta(arm_scores["L30"]["H6"], base_h["H6"], ["OOF4"])
    note = ""
    if "I20" in arm_scores:
        note = f"I20 ΔOOF4 H7 = {delta(arm_scores['I20']['H7'], base_h['H7'], ['OOF4'])[0]:+.2f} (dự đoán +0,2…+0,5)"
    hyp["H1 LPCA sống nhờ người phụ (L30, H6)"] = summary(pt, s, p_two_sided(s), pt >= 3, note)

if {"ISPA", "LPCA"} <= set(players):
    without_lpca = tuple(q for q in players if q != "LPCA")
    without_ispa = tuple(q for q in players if q != "ISPA")
    rest2 = tuple(q for q in players if q not in ("ISPA", "LPCA"))
    rows = {k: both_rows(subset_scores[k])["OOF4"] for k in (without_lpca, without_ispa, full, rest2)}
    pt = rows[without_lpca] + rows[without_ispa] - rows[full] - rows[rest2]
    s = (samples_of(subset_scores[without_lpca], ["OOF4"]) + samples_of(subset_scores[without_ispa], ["OOF4"])
         - samples_of(full_h7, ["OOF4"]) - samples_of(subset_scores[rest2], ["OOF4"]))
    rho = float(corr[0].loc["ca", "lpca"])
    d_ispa, d_lpca = loo_h8["ISPA"]["OOF4"]["delta"], loo_h8["LPCA"]["OOF4"]["delta"]
    note = f"bỏ một theo H8: ISPA {d_ispa:+.2f}, LPCA {d_lpca:+.2f}; Spearman cặp sai ca–lpca {rho:.2f} (dự đoán < 0,7)"
    hyp["H2 ISPA và LPCA bổ trợ (tương tác, OOF4)"] = summary(pt, s, p_two_sided(s), pt > 0 and d_ispa > 0 and d_lpca > 0 and rho < 0.7, note)

old_groups = [g for g in ("XALL sâu", "T3 sâu", "CCA") if g in players]
if old_groups:
    parts, ps, points, all_s = [], [], [], []
    for g in old_groups:
        pt, s = delta(subset_scores[tuple(q for q in players if q != g)], full_h7, ["OOF4"])
        parts.append(f"{g} {pt:+.2f} (Shapley {shapley_table.loc[g, 'OOF4']:.2f})")
        ps.append(p_equivalence(s, EQUIV_MARGIN)); points.append(pt); all_s.append(s)
    worst = int(np.argmax(np.abs(points)))
    hyp["H3 luồng cũ thừa (bỏ một, tương đương ±0,3)"] = summary(points[worst], all_s[worst], max(ps),
                                                              all(abs(x) < EQUIV_MARGIN for x in points), "; ".join(parts))

if "ImageBind" in players:
    order = list(shapley_table["OOF4"].sort_values(ascending=False).index)
    rank = order.index("ImageBind") + 1
    boot_rank = pd.DataFrame({g: shapley_boot[g]["OOF4"] for g in players}).rank(axis=1, ascending=False)["ImageBind"]
    s = shapley_boot["ImageBind"]["OOF4"].to_numpy()
    hyp["H4 ImageBind là phần bù lớn thứ ba (Shapley)"] = summary(
        shapley_table.loc["ImageBind", "OOF4"], s, p_two_sided(s), rank == 3,
        f"hạng {rank} trong {len(players)}; P(hạng 3) theo bootstrap {float((boot_rank == 3).mean()):.2f}")

if "I31" in arm_scores:
    pt, s = delta(arm_scores["I31"]["H7"], base_h["H7"], G_CELLS)
    pc = delta(no_c1_scores, reference["H7"], ["OOF4"])[0]
    hyp["H5 adapter C5s có ích ở ô g; C1 không (I31; rfx_ib → xall_ib)"] = summary(
        pt, s, p_two_sided(s), pt >= 0.3 and abs(pc) < EQUIV_MARGIN, f"C1 → ImageBind gốc: ΔOOF4 {pc:+.2f}")

pt, s = delta(cond_arms["F1 không điều kiện"]["H7"], reference["H7"], NG_CELLS)
pg, sg = delta(cond_arms["F1 không điều kiện"]["H7"], reference["H7"], G_CELLS)
hyp["H6 CAIF giúp ô ng, không giúp ô g"] = summary(
    pt, s, p_two_sided(s), pt > 0 and abs(pg) < EQUIV_MARGIN,
    f"ô g: Δ {pg:+.2f}, CI [{np.quantile(sg, 0.025):+.2f}, {np.quantile(sg, 0.975):+.2f}]")

if "I14" in arm_scores:
    pt, s = delta(arm_scores["I14"]["H7"], base_h["H7"], ["OOF4"])
    extra = [f"{tag} {delta(arm_scores[tag]['H7'], base_h['H7'], cols)[0]:+.2f}"
             for tag, cols in (("I23", ["OOF4"]), ("I20", ["OOF4"]), ("I12", G_CELLS)) if tag in arm_scores]
    hyp["H7 lịch nhiệt độ của CA có ích nhỏ (I14)"] = summary(pt, s, p_two_sided(s), 0 < pt < 1.0, "; ".join(extra))

if "L30" in arm_scores:
    pu, su = delta(arm_scores["L30"]["H7"], base_h["H7"], UR)
    pe, se = delta(arm_scores["L30"]["H7"], base_h["H7"], EN)
    note = ""
    if "L32" in arm_scores:
        q = delta(arm_scores["L32"]["H7"], base_h["H7"], UR)[0] - delta(arm_scores["L32"]["H7"], base_h["H7"], EN)[0]
        note += f"L32: ΔUr − ΔEn {q:+.2f}; "
    if HAS_HINDI:
        ph = delta(arm_scores["L30"]["H7"], base_h["H7"], ["OOF-Hi"])[0] - delta(arm_scores["L30"]["H7"], base_h["H7"], ["OOF4"])[0]
        note += f"L30 trên OOF: ΔHi − ΔEn {ph:+.2f}"
    hyp["H8 người phụ giúp Urdu nhiều hơn English (L30, dev)"] = summary(pu - pe, su - se, p_two_sided(su - se), pu - pe > 0, note)

if ("CA", 5) in seed_scores and ("CA", 10) in seed_scores:
    pt, s = delta(seed_scores[("CA", 10)], seed_scores[("CA", 5)], ["OOF4"])
    hyp["H9 ensemble seed đã bão hoà (CA 10 so với 5 seed)"] = summary(pt, s, p_equivalence(s, 0.15), abs(pt) < 0.15)

# Holm trên các giả thuyết có dữ liệu
names = sorted(hyp, key=lambda k: hyp[k]["p"])
running = 0.0
for i, k in enumerate(names):
    running = max(running, min(1.0, (len(names) - i) * hyp[k]["p"]))
    hyp[k]["p_holm"] = running
missing = [h for h in ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9") if not any(k.startswith(h + " ") for k in hyp)]
if hyp:
    print(pd.DataFrame(hyp).T[["điểm", "p", "p_holm", "đúng dự đoán", "ghi chú"]].to_string())
print("chưa có dữ liệu:", missing, flush=True)

# %% [markdown]
# ## Cell 11. Lưu kết quả và hình
#
# Mọi bảng được lưu thành CSV và gom vào `results_ablation.json` (dùng để viết bản trình bày). Ba hình: Shapley theo nhóm và theo ô, bỏ một theo nhóm, và đường cong số seed.

# %%
print("[cell] 11. lưu kết quả, vẽ hình", flush=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

shapley_table.to_csv(OUT / "shapley.csv")
loo_table.to_csv(OUT / "leave_one_out.csv")
add_table.to_csv(OUT / "add_one.csv")
mixer_grid.to_csv(OUT / "mixer_grid.csv", index=False)
headroom.to_csv(OUT / "headroom.csv")
row_diag.to_csv(OUT / "row_diagnostics.csv")
corr[0].to_csv(OUT / "spearman_negatives.csv")
corr[1].to_csv(OUT / "spearman_positives.csv")
if len(seed_curve):
    seed_curve.to_csv(OUT / "seed_curve.csv", index=False)

show = [c for c in ("OOF4", "OOF-Hi", "VAL4", "ng/Ur", "g/Ur") if c in shapley_table]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
shapley_table[show].plot.barh(ax=axes[0])
axes[0].set_title("Shapley: EER giảm nhờ mỗi nhóm luồng (điểm EER)")
loo_table[show].plot.barh(ax=axes[1])
axes[1].set_title("Bỏ một: EER tăng khi bỏ nhóm")
for ax in axes:
    ax.axvline(0, color="k", lw=0.8)
fig.tight_layout()
fig.savefig(OUT / "figures" / "shapley_loo.png", dpi=150)
if len(seed_curve):
    fig, ax = plt.subplots(figsize=(6, 4))
    for head, d in seed_curve.groupby("đầu"):
        ax.plot(d["số seed"], d["OOF4"], marker="o", label=f"{head} (OOF4)")
    ax.set_xlabel("số seed"); ax.set_ylabel("EER %"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "figures" / "seed_curve.png", dpi=150)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr[0].to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(ALL_STREAMS)), ALL_STREAMS, rotation=90); ax.set_yticks(range(len(ALL_STREAMS)), ALL_STREAMS)
ax.set_title("Spearman giữa các luồng, cặp sai (OOF tiếng Anh)"); fig.colorbar(im); fig.tight_layout()
fig.savefig(OUT / "figures" / "spearman_negatives.png", dpi=150)

json.dump({"base": "nhánh đối chứng mức B" if use_arm_controls else "đợt 3", "has_hindi": HAS_HINDI,
           "repro": repro, "inputs": inputs,
           "reference_H7": {**oof_table(oof, reference["H7"][0]), **dev_table(dev, reference["H7"][1])},
           "shapley": shapley_table.round(4).to_dict(orient="index"), "shapley_ci95": shapley_ci,
           "leave_one_out": loo_table.round(4).to_dict(orient="index"), "add_one": add_table.round(4).to_dict(orient="index"),
           "interaction_OOF4": interaction, "conditions": condition_results, "mixer_tests": mixer_tests,
           "mixer_grid": mixer_grid.round(4).to_dict(orient="records"), "headroom": headroom.round(4).to_dict(orient="index"),
           "seed_curve": seed_curve.round(4).to_dict(orient="records") if len(seed_curve) else [],
           "row_diagnostics": row_diag.round(4).to_dict(orient="index"), "age_strata": age_strata,
           "arms": arm_results, "seed_floors": floors,
           "leave_one_out_H8": loo_h8, "hypotheses": hyp, "hypotheses_missing": missing},
          open(OUT / "results_ablation.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / "results_ablation.json", flush=True)
