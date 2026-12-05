# %% [markdown]
# # 40. Bảng tổng hợp
#
# Notebook cuối gom file điểm của mọi dòng (notebook 10–14, 20, 23, 30) thành một bảng. Mọi dòng được chấm trên cùng một bộ cặp thử dev, nên các số so được trực tiếp. Mỗi dòng có bốn cột EER (ng/En, g/En, ng/Ur, g/Ur), cột VAL4 là trung bình bốn cột, khoảng tin cậy 95 % của VAL4 (bootstrap theo người mặt), và nếu dòng có nhiều seed thì thêm trung bình ± độ lệch chuẩn của VAL4 theo seed.
#
# Cần output của các notebook dòng. Chỉ CPU, vài phút. Kết quả: `summary_table.csv`, `summary_table.md`, `summary_table.tex`.

# %% [markdown]
# ## Cell 1. Chuẩn bị và đọc file điểm
#
# Dòng 1, 2, 4 và 5 chạy một notebook cho mỗi seed nên có nhiều file (`scores_row1_btc_s1.csv`, `scores_row4_s1.csv`, …). Điểm ghép seed của dòng có nhiều file là trung bình điểm thô của các seed, không chuẩn hoá theo tập dev.

# %%
print("[cell] 1. chuẩn bị, đọc file điểm", flush=True)
print("[boot] 40: bảng tổng hợp", flush=True)

import os, glob
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROWS = [
    ("Official Baseline (VGG-Face + ECAPA)", "row1_btc_s*"),
    ("FOP (ICASSP 2022)", "row2_fop_s*"),
    ("ImageBind zero-shot (CVPR 2023)", "row3_ib"),
    ("SOTA 1: XM-ALIGN (Fang 2025)", "row4_s*"),
    ("SOTA 2: Adapter / LoRA", "row5_s*"),
    ("IC-Fusion (Lightweight)", "row6_rfx"),
    ("IC-Fusion (Full, đã sửa lỗi indexing)", "row7_icfusion_full"),
    ("ISPA + LPCA + CAIF (đã tinh chỉnh)", "row8_ours_tuned"),
    ("Hệ đã nộp 13.54 (dòng 7 + bộ chiếu nhận dạng)", "row9_main"),
]
N_BOOTSTRAP = 1000
if os.environ.get("SMOKE", "0") == "1":
    N_BOOTSTRAP = 20
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_40")
OUT.mkdir(parents=True, exist_ok=True)
KEEP = ["key", "cell", "protocol", "label", "face_person"]


def search_roots():
    return [r for r in (os.environ.get("FEATURE_ROOT", ""), "/kaggle/input") if r]


def find_files(pattern):
    found = {}
    for root in search_roots():
        for depth in range(7):
            for hit in glob.glob(os.path.join(root, *["*"] * depth, f"scores_{pattern}.csv")):
                found.setdefault(Path(hit).name, Path(hit))
    return [found[k] for k in sorted(found)]


def load_row(pattern):
    # Trả về bảng cặp thử với cột `score` (ghép seed) và danh sách cột điểm từng seed.
    files = find_files(pattern)
    if not files:
        return None, []
    if len(files) == 1:
        table = pd.read_csv(files[0])
        return table, sorted(c for c in table.columns if c.startswith("score_s"))
    table = pd.read_csv(files[0])[KEEP]
    seeds = []
    for f in files:
        name = "score_" + f.stem.split("_")[-1]
        table = table.merge(pd.read_csv(f)[["key", "score"]].rename(columns={"score": name}), on="key")
        seeds.append(name)
    table["score"] = table[seeds].mean(axis=1)
    return table, seeds


loaded = {}
for name, pattern in ROWS:
    table, seeds = load_row(pattern)
    if table is None:
        print(f"  thiếu: {name} ({pattern})")
        continue
    loaded[name] = (table, seeds)
    print(f"  {name}: {len(table)} cặp thử, {len(seeds)} seed")
key_sets = {name: frozenset(t["key"]) for name, (t, _) in loaded.items()}
assert len(set(key_sets.values())) == 1, "các dòng không chấm cùng bộ cặp thử dev"

# %% [markdown]
# ## Cell 2. Bảng chính
#
# Ngoài bốn cột chính, bảng có bốn ô con của English (bản 4 và MAV-Celeb, mỗi ô hai giao thức) để thấy dòng nào mạnh ở nguồn nào, và cột ΔVAL4 so với baseline của Ban tổ chức.

# %%
print("[cell] 2. bảng chính", flush=True)


def compute_eer(scores, labels):
    if len(np.unique(labels)) < 2:      # mẫu bootstrap nhỏ có thể thiếu hẳn một nhãn
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return 100 * float(fpr[i] + 1 - tpr[i]) / 2


COLUMNS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]),
           "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}
SUB_CELLS = {"v4 ng": ("ng", ["v4_en"]), "v4 g": ("g", ["v4_en"]), "MAV ng": ("ng", ["en_ext"]), "MAV g": ("g", ["en_ext"])}


def eer_table(table, score_column, columns=COLUMNS):
    row = {}
    for name, (protocol, cells) in columns.items():
        d = table[(table["protocol"] == protocol) & table["cell"].isin(cells)]
        row[name] = compute_eer(d[score_column], d["label"])
    if columns is COLUMNS:
        row["VAL4"] = np.mean([row[c] for c in COLUMNS])
    return row


def bootstrap_val4(table, score_column, n, seed=0):
    rng = np.random.default_rng(seed)
    by_person = {p: d for p, d in table.groupby("face_person")}
    people = list(by_person)
    values = [eer_table(pd.concat([by_person[p] for p in rng.choice(people, len(people))]), score_column)["VAL4"]
              for _ in range(n)]
    return float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975))


summary = {}
for name, (table, seeds) in loaded.items():
    row = eer_table(table, "score")
    low, high = bootstrap_val4(table, "score", N_BOOTSTRAP)
    row["CI95 VAL4"] = f"{low:.2f}–{high:.2f}"
    if len(seeds) >= 2:
        per_seed = [eer_table(table, s)["VAL4"] for s in seeds]
        row["VAL4 theo seed"] = f"{np.mean(per_seed):.2f} ± {np.std(per_seed):.2f} (n={len(seeds)})"
    else:
        row["VAL4 theo seed"] = "-"
    row.update(eer_table(table, "score", SUB_CELLS))
    summary[name] = row
summary = pd.DataFrame(summary).T
baseline = ROWS[0][0]
if baseline in summary.index:
    summary["ΔVAL4"] = (summary["VAL4"].astype(float) - float(summary.loc[baseline, "VAL4"])).round(2)
numeric = list(COLUMNS) + ["VAL4"] + list(SUB_CELLS)
summary[numeric] = summary[numeric].astype(float).round(2)
print(summary.to_string())

# %% [markdown]
# ## Cell 3. Lưu bảng
#
# Ba định dạng: CSV để xử lý tiếp, Markdown để dán vào báo cáo, LaTeX (bốn cột chính và VAL4) để dán vào bài.

# %%
print("[cell] 3. lưu bảng", flush=True)
summary.to_csv(OUT / "summary_table.csv")
try:
    markdown = summary.to_markdown()          # cần gói tabulate
except ImportError:
    markdown = summary.to_string()
(OUT / "summary_table.md").write_text(markdown, encoding="utf-8")
latex_rows = [" & ".join([name] + [f"{summary.loc[name, c]:.2f}" for c in list(COLUMNS) + ["VAL4"]]) + r" \\"
              for name in summary.index]
latex = "\n".join([r"\begin{tabular}{lccccc}", r"\toprule",
                   r"Method & ng/En & g/En & ng/Ur & g/Ur & VAL4 \\", r"\midrule"] + latex_rows + [r"\bottomrule", r"\end{tabular}"])
(OUT / "summary_table.tex").write_text(latex, encoding="utf-8")
print(latex)
print("đã lưu", OUT / "summary_table.csv", flush=True)
