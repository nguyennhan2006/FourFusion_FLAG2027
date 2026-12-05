# %% [markdown]
# # 30. Khung ISPA + LPCA + CAIF: phân tích thành phần và tinh chỉnh
#
# Notebook này đọc hệ đầy đủ như một khung kiến trúc gồm ba phần, không như một bản ghép nhiều mô hình:
#
# - **ISPA** (Identity-Supervised Prototype Alignment): đầu CA của notebook 21. Mặt và giọng của một người bị kéo về cùng một nguyên mẫu danh tính, học trên số ít người có nhãn.
# - **LPCA** (Large-Scale Pair-Contrastive Alignment): lớp chiếu RFX của notebook 20. Chỉ học "cặp này khớp" bằng InfoNCE, nhưng trên gần 19 nghìn người phụ.
# - **CAIF** (Condition-Aware Interaction Fusion): bộ trộn logistic trên [điểm | điều kiện | điểm × điều kiện], trong đó điều kiện là giới và tuổi đoán từ mặt và từ giọng.
#
# Hai câu hỏi được trả lời bằng số. (1) ISPA và LPCA có bổ trợ nhau không, nhất là ở ngôn ngữ chưa nghe khi train (Urdu đóng vai Bangla)? (2) Các tích điểm × điều kiện của CAIF có giúp gì so với chỉ thêm điều kiện như cột riêng, hay so với không dùng điều kiện? Sau đó notebook tinh chỉnh hai nút của hệ đầy đủ (độ chuẩn hoá của bộ trộn và tỉ lệ cộng với RFX), chọn hoàn toàn trên OOF, rồi mới chấm dev một lần.
#
# Cần output của notebook 20, 21, 22. Chỉ CPU, khoảng 5 phút. Kết quả: `results_framework.json`, `scores_row8_ours_tuned.csv`.

# %% [markdown]
# ## Cell 1. Chuẩn bị và ghép bảng luồng
#
# Luồng cos của RFX được gọi là `lpca` để khỏi lẫn với đầu T3; các luồng phụ của RFX mang tiền tố `rfx_`. Sáu điều kiện lấy từ notebook 22.

# %%
print("[cell] 1. chuẩn bị, ghép bảng luồng", flush=True)
print("[boot] 30: khung ISPA + LPCA + CAIF", flush=True)

import os, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

Z_F1 = ["xall_deep", "xall_cca", "xall_ib", "xall_age", "t3_deep", "t3_cca", "ca"]
RFX_STREAMS = ["lpca", "rfx_ib", "rfx_nf", "rfx_nv", "rfx_age"]
ALL_STREAMS = Z_F1 + RFX_STREAMS
GRID_C = [0.01, 0.1, 1.0, 10.0]
GRID_RFX_WEIGHT = [0.3, 0.4, 0.5, 0.6, 0.7]
N_BOOTSTRAP = 1000
if os.environ.get("SMOKE", "0") == "1":
    N_BOOTSTRAP = 20
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_30")
OUT.mkdir(parents=True, exist_ok=True)


def search_roots():
    return [r for r in (os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]


def find_file(name):
    for root in search_roots():
        for depth in range(7):
            hits = glob.glob(os.path.join(root, *["*"] * depth, name))
            if hits:
                return Path(hits[0])
    raise FileNotFoundError(f"không thấy {name}: hãy gắn output của notebook 20, 21, 22")


def merged(part):
    f1 = pd.read_csv(find_file(f"streams_f1_{part}.csv"))
    ca = pd.read_csv(find_file(f"streams_ca_{part}.csv"))[["key", "ca"]]
    rfx = pd.read_csv(find_file(f"streams_rfx_{part}.csv"))
    rfx = rfx[["key", "t3", "ib", "nf", "nv", "age", "p_face_male", "p_voice_male", "gender_agree", "protocol_gender", "logit"]]
    rfx = rfx.rename(columns={"t3": "lpca", "ib": "rfx_ib", "nf": "rfx_nf", "nv": "rfx_nv", "age": "rfx_age", "logit": "rfx_logit"})
    return f1.merge(ca, on="key").merge(rfx, on="key")


oof, dev = merged("oof"), merged("dev")
oof = oof[oof["cell"].isin(["v4_en", "en_ext"])].reset_index(drop=True)   # ô hi_ext (ABL-01) nếu có: không học, không chọn
dev["lang"] = np.where(dev["cell"] == "urdu", "Ur", "En")
print("cặp thử OOF:", len(oof), "| cặp thử dev:", len(dev))

# %% [markdown]
# ## Cell 2. Công cụ: bộ trộn, OOF chéo và EER
#
# `design` dựng ma trận đầu vào cho ba chế độ điều kiện: `none` (chỉ điểm), `main` (điểm và điều kiện, mỗi thứ một cột) và `caif` (thêm mọi tích điểm × điều kiện). `fit_mixer` chuẩn hoá cột rồi hồi quy logistic.
#
# Để chọn cấu hình mà không nhìn dev, mỗi bộ trộn còn được chấm bằng OOF chéo: ở fold k, bộ trộn học trên cặp thử OOF của bốn fold kia rồi chấm fold k. Thước đo chọn là `OOF4`, trung bình EER của bốn ô OOF (bản 4 và MAV-Celeb, mỗi ô hai giao thức), đều là tiếng Anh. Dev có cả Urdu và chỉ dùng để báo cáo.

# %%
print("[cell] 2. công cụ: bộ trộn, OOF chéo, EER", flush=True)


def condition_matrix(s):
    return np.column_stack([s["pf"], s["pv"], np.abs(s["pf"] - s["pv"]),
                            s["agef"], s["agev"], np.abs(s["agef"] - s["agev"])])


def design(s, streams, mode):
    z = s[streams].to_numpy()
    if mode == "none":
        return z
    c = condition_matrix(s)
    if mode == "main":
        return np.hstack([z, c])
    return np.hstack([z, c, (z[:, :, None] * c[:, None, :]).reshape(len(z), -1)])


def fit_mixer(train, streams, mode, C=1.0):
    X = design(train, streams, mode)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(X), train["label"])
    return lambda s: model.decision_function(scaler.transform(design(s, streams, mode)))


def cross_fit(s, make):
    out = np.zeros(len(s))
    for fold in sorted(s["fold"].unique()):
        held = (s["fold"] == fold).to_numpy()
        out[held] = make(s[~held])(s[held])
    return out


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


def eer_threshold(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    return thresholds[np.nanargmin(np.abs((1 - tpr) - fpr))]


COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}


def eer_table(table, score_column):
    row = {}
    for name, (protocol, cells) in COLUMNS.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    row["VAL4"] = np.mean([row[c] for c in COLUMNS])
    return row


def oof4(s, score):
    eers = []
    for cell in ("v4_en", "en_ext"):
        for p in ("g", "ng"):
            m = ((s["cell"] == cell) & (s["protocol"] == p)).to_numpy()
            eers.append(compute_eer(score[m], s.loc[m, "label"]))
    return float(np.mean(eers))


def paired_bootstrap(table, a, b, n, seed=0):
    # Hiệu EER(a) − EER(b) khi rút lại người mặt có hoàn lại; âm nghĩa là a tốt hơn b.
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    deltas = []
    for _ in range(n):
        sample = pd.concat([by_person[p] for p in rng.choice(people, len(people))])
        ea, eb = eer_table(sample, a), eer_table(sample, b)
        deltas.append({c: ea[c] - eb[c] for c in ea})
    deltas = pd.DataFrame(deltas)
    point_a, point_b = eer_table(table, a), eer_table(table, b)
    return {c: {"delta": point_a[c] - point_b[c], "ci95": [float(deltas[c].quantile(0.025)), float(deltas[c].quantile(0.975))],
                "p_better": float((deltas[c] < 0).mean())} for c in deltas.columns}

# %% [markdown]
# ## Cell 3. Bảng các nhánh của khung
#
# Mười nhánh, mỗi nhánh là một bộ luồng cộng một chế độ điều kiện. Năm nhánh đầu chỉ dùng hai luồng cốt lõi (ISPA = `ca`, LPCA = `lpca`) để trả lời câu hỏi bổ trợ ở dạng gọn nhất. Năm nhánh sau dùng mọi luồng của hệ đầy đủ; hai nhánh "bỏ ISPA" và "bỏ LPCA" cho biết mỗi nửa còn đóng góp gì khi nửa kia đã có mặt cùng mọi luồng phụ.

# %%
print("[cell] 3. bảng các nhánh của khung", flush=True)
ARMS = {
    "ISPA": (["ca"], "none"),
    "LPCA": (["lpca"], "none"),
    "ISPA + LPCA": (["ca", "lpca"], "none"),
    "ISPA + LPCA + điều kiện": (["ca", "lpca"], "main"),
    "ISPA + LPCA + CAIF": (["ca", "lpca"], "caif"),
    "mọi luồng": (ALL_STREAMS, "none"),
    "mọi luồng + điều kiện": (ALL_STREAMS, "main"),
    "mọi luồng + CAIF": (ALL_STREAMS, "caif"),
    "mọi luồng + CAIF, bỏ ISPA": ([s for s in ALL_STREAMS if s != "ca"], "caif"),
    "mọi luồng + CAIF, bỏ LPCA": (Z_F1, "caif"),
}
rows, arm_column = {}, {}
for i, (name, (streams, mode)) in enumerate(ARMS.items()):
    column = f"arm{i}"
    arm_column[name] = column
    oof[column] = cross_fit(oof, lambda t: fit_mixer(t, streams, mode))
    dev[column] = fit_mixer(oof, streams, mode)(dev)
    rows[name] = {"OOF4": oof4(oof, oof[column].to_numpy()), **eer_table(dev, column)}
arms_table = pd.DataFrame(rows).T
print(arms_table.round(2).to_string())

# %% [markdown]
# ## Cell 4. ISPA và LPCA có bổ trợ nhau không?
#
# Hai luồng bổ trợ khi chúng sai ở những cặp khác nhau. Với mỗi cột của bảng, notebook đo tương quan hạng (Spearman) giữa `ca` và `lpca` riêng trên cặp đúng và trên cặp sai, rồi đặt mỗi luồng ở ngưỡng EER của chính nó và đếm tỉ lệ cặp thử mà cả hai cùng sai, chỉ ISPA sai, chỉ LPCA sai. Tỉ lệ "cùng sai" càng nhỏ so với từng luồng thì phép trộn càng có lợi. Cột cuối là mức lợi của nhánh "ISPA + LPCA" so với luồng tốt hơn trong hai luồng. Sau bảng là phép so có cặp (bootstrap theo người) giữa "ISPA + LPCA" và luồng đơn có OOF4 thấp hơn; luồng đó được chọn trên OOF, không nhìn dev.

# %%
print("[cell] 4. ISPA và LPCA có bổ trợ nhau không", flush=True)
complement = {}
for name, (protocol, cells) in COLUMNS.items():
    d = dev[(dev["protocol"] == protocol) & dev["cell"].isin(cells)]
    wrong = {}
    for col in ("ca", "lpca"):
        threshold = eer_threshold(d[col], d["label"])
        wrong[col] = ((d[col] >= threshold).to_numpy() != (d["label"] == 1).to_numpy())
    complement[name] = {
        "spearman_cặp_đúng": spearmanr(d.loc[d["label"] == 1, "ca"], d.loc[d["label"] == 1, "lpca"])[0],
        "spearman_cặp_sai": spearmanr(d.loc[d["label"] == 0, "ca"], d.loc[d["label"] == 0, "lpca"])[0],
        "cùng_sai_%": 100 * float((wrong["ca"] & wrong["lpca"]).mean()),
        "chỉ_ISPA_sai_%": 100 * float((wrong["ca"] & ~wrong["lpca"]).mean()),
        "chỉ_LPCA_sai_%": 100 * float((~wrong["ca"] & wrong["lpca"]).mean()),
        "lợi_so_với_luồng_tốt_hơn": min(rows["ISPA"][name], rows["LPCA"][name]) - rows["ISPA + LPCA"][name],
    }
complement_table = pd.DataFrame(complement).T
print(complement_table.round(3).to_string())
better_single = "ISPA" if rows["ISPA"]["OOF4"] <= rows["LPCA"]["OOF4"] else "LPCA"
pair_test = paired_bootstrap(dev, arm_column["ISPA + LPCA"], arm_column[better_single], N_BOOTSTRAP)
print(f"ISPA + LPCA so với {better_single} (hiệu EER, CI 95 %, xác suất tốt hơn):")
for c, r in pair_test.items():
    print(f"  {c}: {r['delta']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}], P = {r['p_better']:.2f}")

# %% [markdown]
# ## Cell 5. CAIF có giúp không?
#
# Ba phép so có cặp, mỗi phép trên cùng cặp thử dev và cùng mẫu bootstrap theo người: điều kiện như cột riêng so với không điều kiện, CAIF so với điều kiện như cột riêng, và CAIF so với không điều kiện. Làm cho cả khung gọn (hai luồng) lẫn khung đầy đủ (mọi luồng). Hiệu âm nghĩa là nhánh có CAIF tốt hơn; P là tỉ lệ mẫu bootstrap mà nhánh đó tốt hơn. Cột English và Urdu tách riêng để thấy tác dụng có giữ ở ngôn ngữ chưa nghe hay không.

# %%
print("[cell] 5. CAIF có giúp không", flush=True)
caif_tests = {}
for scope, prefix in (("hai luồng", "ISPA + LPCA"), ("mọi luồng", "mọi luồng")):
    none, main, caif = (arm_column[prefix], arm_column[prefix + " + điều kiện"], arm_column[prefix + " + CAIF"])
    for label, a, b in (("điều kiện − không", main, none), ("CAIF − điều kiện", caif, main), ("CAIF − không", caif, none)):
        caif_tests[f"{scope}: {label}"] = paired_bootstrap(dev, a, b, N_BOOTSTRAP)
caif_table = pd.DataFrame({k: {c: f"{r['delta']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] P={r['p_better']:.2f}"
                               for c, r in v.items()} for k, v in caif_tests.items()}).T
print(caif_table.to_string())

# %% [markdown]
# ## Cell 6. Tinh chỉnh hệ đầy đủ, chọn trên OOF
#
# Hệ đầy đủ (dòng 7) có hai nút chọn tay: độ chuẩn hoá C của bộ trộn F1s′ (mặc định 1) và tỉ lệ cộng logit RFX (mặc định 0,5, tức 1 : 1). Lưới gồm 4 × 5 = 20 cấu hình. Để chấm một cấu hình trên OOF, cả bộ trộn F1s′ lẫn bộ trộn của RFX đều được học lại theo OOF chéo (bộ trộn RFX dựng lại đúng như notebook 20: 4 luồng ở file "g", 29 cột ở file "ng"). Cấu hình có `OOF4` thấp nhất được học lại trên mọi cặp thử OOF và chấm dev đúng một lần.

# %%
print("[cell] 6. tinh chỉnh hệ đầy đủ, chọn trên OOF", flush=True)
RFX_G = ["lpca", "rfx_ib", "rfx_nf", "rfx_nv"]
RFX_NG = ["lpca", "rfx_ib", "rfx_nf", "rfx_nv", "rfx_age"]
RFX_CONDITIONS = ["p_face_male", "p_voice_male", "gender_agree", "protocol_gender"]


def rfx_design(s, protocol):
    st = s[RFX_G if protocol == "g" else RFX_NG].to_numpy()
    if protocol == "g":
        return st
    cond = s[RFX_CONDITIONS].to_numpy()
    return np.hstack([st, cond, (st[:, :, None] * cond[:, None, :]).reshape(len(st), -1)])


def fit_rfx(train):
    models = {}
    for p in ("g", "ng"):
        d = train[train["protocol"] == p]
        scaler = StandardScaler().fit(rfx_design(d, p))
        models[p] = (scaler, LogisticRegression(max_iter=5000).fit(scaler.transform(rfx_design(d, p)), d["label"]))

    def predict(s):
        out = np.zeros(len(s))
        for p, (scaler, model) in models.items():
            m = (s["protocol"] == p).to_numpy()
            out[m] = model.decision_function(scaler.transform(rfx_design(s[m], p)))
        return out
    return predict


oof_rfx = cross_fit(oof, fit_rfx)
grid = []
for C in GRID_C:
    oof_f1 = cross_fit(oof, lambda t: fit_mixer(t, Z_F1, "caif", C))
    for w in GRID_RFX_WEIGHT:
        grid.append({"C": C, "rfx_weight": w, "OOF4": oof4(oof, 2 * ((1 - w) * oof_f1 + w * oof_rfx))})
grid = pd.DataFrame(grid).sort_values("OOF4").reset_index(drop=True)
best = grid.iloc[0]
default = grid[(grid["C"] == 1.0) & (grid["rfx_weight"] == 0.5)].iloc[0]
print(grid.head(8).round(3).to_string())
print(f"chọn: C = {best['C']}, tỉ lệ RFX = {best['rfx_weight']} (OOF4 {best['OOF4']:.2f}; mặc định {default['OOF4']:.2f})")

dev["default"] = dev[arm_column["mọi luồng + CAIF, bỏ LPCA"]] + dev["rfx_logit"]
dev["tuned"] = 2 * ((1 - best["rfx_weight"]) * fit_mixer(oof, Z_F1, "caif", best["C"])(dev) + best["rfx_weight"] * dev["rfx_logit"])
tuned_table = pd.DataFrame({"hệ đầy đủ, mặc định (dòng 7)": eer_table(dev, "default"),
                            "hệ đầy đủ, đã tinh chỉnh": eer_table(dev, "tuned")}).T
print(tuned_table.round(2).to_string())
tuned_test = paired_bootstrap(dev, "tuned", "default", N_BOOTSTRAP)
print("đã tinh chỉnh − mặc định, VAL4:", f"{tuned_test['VAL4']['delta']:+.2f}",
      f"[{tuned_test['VAL4']['ci95'][0]:+.2f}, {tuned_test['VAL4']['ci95'][1]:+.2f}]")

# %% [markdown]
# ## Cell 7. Lưu kết quả
#
# `scores_row8_ours_tuned.csv` theo cùng định dạng với các dòng khác để notebook 40 đưa vào bảng tổng. `results_framework.json` giữ mọi bảng của notebook này.

# %%
print("[cell] 7. lưu kết quả", flush=True)
dev[["key", "cell", "protocol", "label", "face_person"]].assign(score=dev["tuned"]).to_csv(
    OUT / "scores_row8_ours_tuned.csv", index=False)
json.dump({"arms": arms_table.round(4).to_dict(orient="index"), "arm_definitions": {k: list(v) for k, v in ARMS.items()},
           "complementarity": complement_table.round(4).to_dict(orient="index"), "ispa_plus_lpca_vs_better_single": {"better_single": better_single, "test": pair_test},
           "caif_tests": caif_tests, "grid": grid.round(4).to_dict(orient="records"),
           "chosen": {"C": float(best["C"]), "rfx_weight": float(best["rfx_weight"])},
           "tuned_table": tuned_table.round(4).to_dict(orient="index"), "tuned_vs_default": tuned_test},
          open(OUT / "results_framework.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / "results_framework.json", flush=True)
