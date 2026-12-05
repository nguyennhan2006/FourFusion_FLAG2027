# %% [markdown]
# # 23. IC-Fusion (Full): hệ đầy đủ — dòng 7 của bảng
#
# Hệ đầy đủ cộng hai nửa. Nửa thứ nhất (F1s′) là một bộ trộn có tương tác điều kiện trên bảy luồng của ba đầu học có giám sát danh tính: XALL (`xall_deep`, `xall_cca`, `xall_ib`, `xall_age`), T3 (`t3_deep`, `t3_cca`) và CA (`ca`). Nửa thứ hai là logit của RFX (dòng 6). Điểm cuối là tổng hai logit theo tỉ lệ 1 : 1, như hệ FACTOR_ENFUSE đã nộp.
#
# Bộ trộn của F1s′ là một hồi quy logistic trên 55 cột: 7 luồng Z, 6 điều kiện C (xác suất mặt là nam, xác suất giọng là nam, độ lệch hai xác suất, tuổi mặt, tuổi giọng, độ lệch tuổi), và 42 tích Z × C. Các tích cho phép trọng số của mỗi luồng đổi theo giới và tuổi của cặp, chẳng hạn tin luồng tuổi ít hơn khi hai bên lệch giới. Hệ gốc có thêm cột `is_en` (file tiếng Anh hay không); tập train ở đây chỉ có tiếng Anh nên cột này hằng và bị bỏ, và cùng một bộ trộn chấm cả file English lẫn Urdu.
#
# Lỗi chỉ số trong bản cũ: LoRA C1 dùng cho luồng `ib` của RFX là bản đã sửa khoá video (notebook 05), nên dòng này là "IC-Fusion (Full, đã sửa lỗi indexing)".
#
# Cần output của notebook 20, 21, 22. Chỉ CPU, vài phút. Kết quả: `scores_row7_icfusion_full.csv`, `results_row7_icfusion_full.json`.

# %% [markdown]
# ## Cell 1. Chuẩn bị và ghép bảng luồng
#
# Ba bảng luồng OOF (một dòng mỗi cặp thử OOF) được ghép theo khoá cặp thử; tương tự cho dev. Mọi điểm đều theo quy ước "lớn = cùng người".

# %%
print("[cell] 1. chuẩn bị, ghép bảng luồng", flush=True)
print("[boot] 23: IC-Fusion Full", flush=True)

import os, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

ROW = "row7_icfusion_full"
Z_STREAMS = ["xall_deep", "xall_cca", "xall_ib", "xall_age", "t3_deep", "t3_cca", "ca"]
MIXER_C = 1.0
RFX_WEIGHT = 0.5                       # điểm cuối = 2 × (0.5 × F1s′ + 0.5 × RFX), tức tổng 1 : 1
N_BOOTSTRAP = 1000
if os.environ.get("SMOKE", "0") == "1":
    N_BOOTSTRAP = 20
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_23")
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
    rfx = pd.read_csv(find_file(f"streams_rfx_{part}.csv"))[["key", "logit"]].rename(columns={"logit": "rfx"})
    return f1.merge(ca, on="key").merge(rfx, on="key")


oof, dev = merged("oof"), merged("dev")
oof = oof[oof["cell"].isin(["v4_en", "en_ext"])].reset_index(drop=True)   # ô hi_ext (ABL-01) nếu có: không học, không chọn
print("cặp thử OOF:", len(oof), "| cặp thử dev:", len(dev))

# %% [markdown]
# ## Cell 2. Bộ trộn có tương tác điều kiện
#
# `condition_matrix` dựng 6 điều kiện, `mixer_matrix` ghép [Z | C | Z × C]. Bộ trộn chuẩn hoá từng cột rồi hồi quy logistic (C = 1), học trên mọi cặp thử OOF của cả hai giao thức, như hệ gốc học trên mọi hàng SAFE-04.
#
# Logit RFX ở bảng OOF là điểm trong mẫu của bộ trộn RFX (học trên chính các cặp đó), nên chỉ dùng ở dev; trên OOF ta chỉ báo EER của F1s′.

# %%
print("[cell] 2. bộ trộn có tương tác điều kiện", flush=True)


def condition_matrix(s):
    return np.column_stack([s["pf"], s["pv"], np.abs(s["pf"] - s["pv"]),
                            s["agef"], s["agev"], np.abs(s["agef"] - s["agev"])])


def mixer_matrix(s):
    z, c = s[Z_STREAMS].to_numpy(), condition_matrix(s)
    return np.hstack([z, c, (z[:, :, None] * c[:, None, :]).reshape(len(z), -1)])


scaler = StandardScaler().fit(mixer_matrix(oof))
mixer = LogisticRegression(C=MIXER_C, max_iter=5000).fit(scaler.transform(mixer_matrix(oof)), oof["label"])
print("số cột bộ trộn:", mixer.coef_.shape[1])
oof["f1"] = mixer.decision_function(scaler.transform(mixer_matrix(oof)))
dev["f1"] = mixer.decision_function(scaler.transform(mixer_matrix(dev)))
dev["full"] = 2 * ((1 - RFX_WEIGHT) * dev["f1"] + RFX_WEIGHT * dev["rfx"])

# %% [markdown]
# ## Cell 3. Bảng EER và lưu kết quả
#
# Bảng so ba hệ trên cùng cặp thử dev: F1s′ một mình, RFX một mình (dòng 6) và tổng hai bên (dòng 7). Khoảng tin cậy 95 % lấy bằng bootstrap theo người mặt.

# %%
print("[cell] 3. bảng EER, lưu kết quả", flush=True)


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}


def eer_table(table, score_column):
    row = {}
    for name, (protocol, cells) in COLUMNS.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    row["VAL4"] = np.mean([row[c] for c in COLUMNS])
    return row


def bootstrap_ci(table, score_column, n, seed=0):
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    samples = pd.DataFrame([eer_table(pd.concat([by_person[p] for p in rng.choice(people, len(people))]), score_column)
                            for _ in range(n)])
    return {c: (float(samples[c].quantile(0.025)), float(samples[c].quantile(0.975))) for c in samples.columns}


for p in ("g", "ng"):
    d = oof[oof["protocol"] == p]
    print(f"  OOF {p}: EER F1s′ {compute_eer(d['f1'], d['label']):.2f} (trong mẫu của bộ trộn)")
table = pd.DataFrame({"F1s′ (bộ trộn 55 cột)": eer_table(dev, "f1"), "RFX (dòng 6)": eer_table(dev, "rfx"),
                      "IC-Fusion Full (dòng 7)": eer_table(dev, "full")}).T
ci = bootstrap_ci(dev, "full", N_BOOTSTRAP)
print(table.round(2).to_string())
print(f"CI 95 % của VAL4 (dòng 7): {ci['VAL4'][0]:.2f} - {ci['VAL4'][1]:.2f}")

scores = dev[["key", "cell", "protocol", "label", "face_person"]].assign(score=dev["full"], f1=dev["f1"], rfx=dev["rfx"])
scores.to_csv(OUT / f"scores_{ROW}.csv", index=False)
names = Z_STREAMS + ["pf", "pv", "|pf-pv|", "agef", "agev", "|agef-agev|"]
names += [f"{z}*{c}" for z in Z_STREAMS for c in names[len(Z_STREAMS):len(Z_STREAMS) + 6]]
json.dump({"row": ROW, "table": table.round(4).to_dict(orient="index"), "ci95": ci,
           "mixer": {"columns": names, "coef": mixer.coef_[0].round(5).tolist(), "intercept": float(mixer.intercept_[0]),
                     "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "C": MIXER_C},
           "rfx_weight": RFX_WEIGHT},
          open(OUT / f"results_{ROW}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("đã lưu", OUT / f"scores_{ROW}.csv", flush=True)
