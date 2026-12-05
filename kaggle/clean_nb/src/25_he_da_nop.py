# %% [markdown]
# # 25. Hệ đã nộp Evaluation 13.54 (dòng 9)
#
# Hệ đã nộp lượt Evaluation 13.54 (lượt 10, `xjf_r10_trsig.zip`, bản LoRA sửa khoá) giữ nguyên hệ chính FACTOR_ENFUSE ở file Bangla, còn ở file English cộng thêm điểm z của bộ chiếu nhận dạng (`Experiment/XJF-01/blend.py`):
#
#     điểm English = điểm hệ chính / σ[giao thức] + 1.0 × z
#
# Trong bảng REPRO-01, hệ chính là dòng 7 (IC-Fusion Full) và z là output của notebook 24. σ là độ lệch chuẩn điểm của hệ chính trên cặp thử của người bản 4 giữ ra (hệ gốc: 5.098 cho giao thức không cùng giới, 3.838 cho giao thức cùng giới). Ở đây σ đo lại theo cùng định nghĩa: độ lệch chuẩn điểm OOF của dòng 7 trên ô `v4_en`. Hai ô Urdu giữ đúng điểm dòng 7, như file Bangla của hệ đã nộp.
#
# Luật đọc ghi trước (README REPRO-01 §10, mục 27/11 17:20): nếu dòng 9 tốt hơn dòng 7 ít nhất 1.0 EER ở cả hai ô tiếng Anh thì giả thuyết "lợi 13.54 trên Evaluation đến từ trùng bản ghi với MAV-Celeb v1 / v2" phải xét lại; ngược lại, đây là bằng chứng thứ ba cho giả thuyết đó.
#
# Cần gắn: relay `flag2027-r01-feats-p` (cặp thử, fold), relay `flag2027-r01-streams-p` (bảng luồng của notebook 20, 21, 22) và output của notebook 24 (`streams_rec_oof.csv`, `streams_rec_dev.csv`, `results_rec.json`). Gắn thêm nếu có: relay `final` (điểm chính thức của dòng 7, để đối chiếu). Chỉ CPU, vài phút. Kết quả: `scores_row9_main.csv`, `results_row9_main.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị và ghép bảng
#
# Bảng luồng của ba đầu học (F1 của notebook 22, CA của notebook 21, RFX của notebook 20) được ghép theo khoá cặp thử, cùng cột người mặt từ bảng cặp thử của notebook 09, như notebook 31. Các thư mục `abl_*` (nhánh ablation) bị bỏ qua: chỉ dùng bảng luồng của đợt chính.

# %%
print("[cell] 1. chuẩn bị, ghép bảng", flush=True)
print("[boot] 25: hệ đã nộp (dòng 9)", flush=True)
import os, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

ROW = "row9_main"
REC_WEIGHT = 1.0                       # r của blend.py: trọng số 1 : 1 như báo cáo gốc
Z_F1 = ["xall_deep", "xall_cca", "xall_ib", "xall_age", "t3_deep", "t3_cca", "ca"]
RFX_G = ["lpca", "rfx_ib", "rfx_nf", "rfx_nv"]
RFX_NG = ["lpca", "rfx_ib", "rfx_nf", "rfx_nv", "rfx_age"]
RFX_CONDITIONS = ["p_face_male", "p_voice_male", "gender_agree", "protocol_gender"]
EN_CELLS = ["v4_en", "en_ext"]
N_BOOTSTRAP = 1000
if os.environ.get("SMOKE", "0") == "1":
    N_BOOTSTRAP = 20
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_25")
OUT.mkdir(parents=True, exist_ok=True)


def search_roots():
    return [r for r in (os.environ.get("DATA_ROOT", ""), os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]


def find_main(name):
    # File `name` ở độ sâu nhỏ nhất, bỏ các thư mục nhánh ablation `abl_*`.
    for depth in range(8):
        hits = sorted({os.path.realpath(h) for root in search_roots() for h in glob.glob(os.path.join(root, *["*"] * depth, name))})
        hits = [Path(h) for h in hits if not Path(h).parent.name.startswith("abl_")]
        if hits:
            return hits[0]
    return None


def need(name):
    path = find_main(name)
    if path is None:
        raise FileNotFoundError(f"không thấy {name}: hãy gắn các dataset ghi ở đầu notebook")
    return path


oof_trials = pd.read_csv(need("oof_trials.csv"))
dev_trials = pd.read_csv(need("dev_trials.csv"))


def merged(part):
    f1 = pd.read_csv(need(f"streams_f1_{part}.csv"))
    ca = pd.read_csv(need(f"streams_ca_{part}.csv"))[["key", "ca"]]
    rfx = pd.read_csv(need(f"streams_rfx_{part}.csv"))
    rfx = rfx[["key", "t3", "ib", "nf", "nv", "age", "logit"] + RFX_CONDITIONS].rename(
        columns={"t3": "lpca", "ib": "rfx_ib", "nf": "rfx_nf", "nv": "rfx_nv", "age": "rfx_age", "logit": "rfx_logit_official"})
    table = f1.drop(columns=[c for c in ("cell", "protocol", "label", "fold", "face_person") if c in f1.columns]).merge(ca, on="key").merge(rfx, on="key")
    trials = oof_trials if part == "oof" else dev_trials
    cols = ["key", "cell", "protocol", "label", "face_person"] + (["fold"] if part == "oof" else [])
    return trials[cols].merge(table, on="key")


oof = merged("oof")
oof = oof[oof["cell"].isin(EN_CELLS)].reset_index(drop=True)
dev = merged("dev")
rec_oof = pd.read_csv(need("streams_rec_oof.csv"))[["key", "z"]]
rec_dev = pd.read_csv(need("streams_rec_dev.csv"))[["key", "z"]]
rec_info = json.load(open(need("results_rec.json"), encoding="utf-8"))
oof = oof.merge(rec_oof, on="key", how="left")
dev = dev.merge(rec_dev, on="key", how="left")
assert dev["z"].notna().all() and len(dev) == len(dev_trials), "thiếu điểm z cho một số cặp thử dev"
print(f"OOF {len(oof)} cặp thử (có z: {int(oof['z'].notna().sum())}), dev {len(dev)} cặp thử", flush=True)

# %% [markdown]
# ## Cell 2. Điểm dòng 7 trên dev và trên OOF
#
# Trên dev, điểm dòng 7 dựng lại đúng như notebook 23: bộ trộn F1s′ (hồi quy logistic trên 55 cột, C = 1) học trên mọi cặp thử OOF tiếng Anh, cộng logit chính thức của RFX. Nếu có gắn output của notebook 23, notebook đối chiếu hai bản (phải trùng tới sai số làm tròn).
#
# Trên OOF, logit chính thức của RFX là điểm trong mẫu (bộ trộn RFX đã học trên chính các cặp đó), nên không đo σ trên nó được. Ta dựng điểm OOF của dòng 7 bằng học chéo theo fold, như notebook 31: với fold k, bộ trộn F1s′ và bộ trộn RFX học trên các ô tiếng Anh của bốn fold còn lại rồi chấm fold k; điểm OOF là tổng hai logit.

# %%
print("[cell] 2. điểm dòng 7 trên dev và OOF", flush=True)


def logistic(X, y, C=1.0):
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(X), y)
    return lambda Z: model.decision_function(scaler.transform(Z))


def f1_design(s):
    z = s[Z_F1].to_numpy(float)
    c = np.column_stack([s["pf"], s["pv"], np.abs(s["pf"] - s["pv"]), s["agef"], s["agev"], np.abs(s["agef"] - s["agev"])])
    return np.hstack([z, c, (z[:, :, None] * c[:, None, :]).reshape(len(z), -1)])


def f1_fit(train):
    f = logistic(f1_design(train), train["label"])
    return lambda s: f(f1_design(s))


def rfx_design(s, streams, with_products):
    st = s[streams].to_numpy(float)
    if not with_products:
        return st
    cond = s[RFX_CONDITIONS].to_numpy(float)
    return np.hstack([st, cond, (st[:, :, None] * cond[:, None, :]).reshape(len(st), -1)])


def rfx_fit(train):
    # Bộ trộn của notebook 20: một hồi quy cho mỗi giao thức; giao thức "ng" thêm điều kiện giới và tích luồng × điều kiện.
    parts = {}
    for p, cols, prod in (("g", RFX_G, False), ("ng", RFX_NG, True)):
        d = train[train["protocol"] == p]
        parts[p] = (cols, prod, logistic(rfx_design(d, cols, prod), d["label"]))

    def predict(s):
        out = np.zeros(len(s))
        for p, (cols, prod, f) in parts.items():
            m = (s["protocol"] == p).to_numpy()
            if m.any():
                out[m] = f(rfx_design(s[m], cols, prod))
        return out
    return predict


def cross_fit(table, make):
    out = np.zeros(len(table))
    for fold in sorted(table["fold"].unique()):
        held = (table["fold"] == fold).to_numpy()
        out[held] = make(table[~held])(table[held])
    return out


dev["row7"] = f1_fit(oof)(dev) + dev["rfx_logit_official"].to_numpy()
official = find_main("scores_row7_icfusion_full.csv")
check = None
if official is not None:
    o = dev[["key", "row7"]].merge(pd.read_csv(official)[["key", "score"]], on="key")
    check = float(np.abs(o["row7"] - o["score"]).max())
    print(f"đối chiếu với output notebook 23: lệch lớn nhất {check:.2e} trên {len(o)} cặp thử")
    assert check < 1e-4, "điểm dòng 7 dựng lại không trùng output của notebook 23"
else:
    print("không gắn output notebook 23: dùng điểm dòng 7 dựng lại (cùng công thức)")
oof["row7"] = cross_fit(oof, f1_fit) + cross_fit(oof, rfx_fit)
SIGMA = {p: float(oof.loc[(oof["cell"] == "v4_en") & (oof["protocol"] == p), "row7"].std(ddof=0)) for p in ("ng", "g")}
print("σ theo giao thức (độ lệch chuẩn điểm OOF dòng 7 trên ô v4_en):", {p: round(s, 4) for p, s in SIGMA.items()},
      "| hệ gốc: ng 5.098, g 3.838", flush=True)

# %% [markdown]
# ## Cell 3. Điểm dòng 9
#
# Ô tiếng Anh: điểm dòng 7 / σ[giao thức] + 1.0 × z. Ô Urdu: điểm dòng 7. Mọi điểm theo quy ước "lớn = cùng người" (zip nộp lưu điểm âm, nên `blend.py` viết dấu trừ trước z). Cùng phép ghép áp lên điểm OOF ở hai ô tiếng Anh để xem bộ chiếu giúp hay hại trên người train giữ ra.

# %%
print("[cell] 3. điểm dòng 9", flush=True)


def blend(table):
    english = table["cell"].isin(EN_CELLS).to_numpy()
    sigma = table["protocol"].map(SIGMA).to_numpy()
    return np.where(english, table["row7"].to_numpy() / sigma + REC_WEIGHT * table["z"].fillna(0).to_numpy(), table["row7"].to_numpy())


dev["score"] = blend(dev)
oof["row9"] = blend(oof)
en = dev[dev["cell"].isin(EN_CELLS)]
rho = {p: float(spearmanr(d["row7"], d["z"]).statistic) for p, d in en.groupby("protocol")}
print("tương quan hạng giữa dòng 7 và z trên ô tiếng Anh dev:", {p: round(r, 3) for p, r in rho.items()}, flush=True)

# %% [markdown]
# ## Cell 4. Bảng EER, khoảng tin cậy và lưu kết quả
#
# Bảng chính so ba điểm trên cùng cặp thử dev: dòng 7, bộ chiếu nhận dạng đứng riêng (z) và dòng 9, với bốn cột của bảng REPRO-01 và bốn ô con của English (bản 4, MAV-Celeb). Chênh lệch dòng 9 − dòng 7 có khoảng tin cậy 95 % bằng bootstrap ghép cặp theo người mặt (hai hệ cùng một mẫu rút trong mỗi lần). Bảng OOF cho cùng ba điểm trên người train giữ ra ở hai ô tiếng Anh.

# %%
print("[cell] 4. bảng EER, khoảng tin cậy, lưu", flush=True)


def compute_eer(scores, labels):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}
SUB = {"ng/En-v4": ("ng", ["v4_en"]), "g/En-v4": ("g", ["v4_en"]), "ng/En-MAV": ("ng", ["en_ext"]), "g/En-MAV": ("g", ["en_ext"])}


def eer_table(table, score_column, columns=COLUMNS, val4=True):
    row = {}
    for name, (protocol, cells) in columns.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    if val4:
        row["VAL4"] = float(np.mean([row[c] for c in COLUMNS]))
    return row


def bootstrap(table, n, seed=0):
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    nine, diff = [], []
    for _ in range(n):
        sample = pd.concat([by_person[p] for p in rng.choice(people, len(people))])
        a, b = eer_table(sample, "score"), eer_table(sample, "row7")
        nine.append(a)
        diff.append({c: a[c] - b[c] for c in a})
    q = lambda rows: {c: (float(pd.DataFrame(rows)[c].quantile(0.025)), float(pd.DataFrame(rows)[c].quantile(0.975))) for c in rows[0]}
    return q(nine), q(diff)


names = {"row7": "IC-Fusion Full (dòng 7)", "z": "Bộ chiếu nhận dạng (z, đứng riêng)", "score": "Hệ đã nộp 13.54 (dòng 9)"}
table = pd.DataFrame({names[c]: eer_table(dev, c) for c in names}).T
sub = pd.DataFrame({names[c]: eer_table(dev, c, SUB, val4=False) for c in names}).T
ci, diff_ci = bootstrap(dev, N_BOOTSTRAP)
delta = (table.loc[names["score"]] - table.loc[names["row7"]]).to_dict()
oof_cells = {f"{cell} {p}": (cell, p) for cell in EN_CELLS for p in ("ng", "g")}
oof_table = pd.DataFrame({names[c]: {k: compute_eer(oof.loc[(oof["cell"] == cell) & (oof["protocol"] == p), col],
                                                     oof.loc[(oof["cell"] == cell) & (oof["protocol"] == p), "label"])
                                     for k, (cell, p) in oof_cells.items()}
                          for c, col in (("row7", "row7"), ("z", "z"), ("score", "row9"))}).T
print(table.round(2).to_string())
print(sub.round(2).to_string())
print("dòng 9 − dòng 7:", {c: f"{delta[c]:+.2f} ({diff_ci[c][0]:+.2f} … {diff_ci[c][1]:+.2f})" for c in delta})
print(f"CI 95 % của VAL4 (dòng 9): {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")
print("OOF (người train giữ ra):")
print(oof_table.round(2).to_string())
better_both = delta["ng/En"] <= -1.0 and delta["g/En"] <= -1.0
print("luật đọc ghi trước:", "dòng 9 tốt hơn dòng 7 ≥ 1.0 ở cả hai ô tiếng Anh → xét lại giả thuyết trùng bản ghi" if better_both
      else "không tốt hơn ≥ 1.0 ở cả hai ô tiếng Anh → bằng chứng thứ ba cho giả thuyết trùng bản ghi", flush=True)

dev[["key", "cell", "protocol", "label", "face_person", "score", "row7", "z"]].to_csv(OUT / f"scores_{ROW}.csv", index=False)
json.dump({"row": ROW, "table": table.round(4).to_dict(orient="index"), "subcells": sub.round(4).to_dict(orient="index"),
           "ci95": ci, "delta_vs_row7": delta, "delta_ci95": diff_ci, "oof_table": oof_table.round(4).to_dict(orient="index"),
           "sigma": SIGMA, "sigma_original": {"ng": 5.098, "g": 3.838}, "rec_weight": REC_WEIGHT,
           "z_constants": rec_info.get("z_constants"), "spearman_row7_z_dev_en": rho, "row7_check_vs_nb23": check,
           "reading_rule_better_both_en": bool(better_both)},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
