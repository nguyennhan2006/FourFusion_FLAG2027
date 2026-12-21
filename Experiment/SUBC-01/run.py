"""SUBC-01: tham số điều chuẩn C của bộ trộn trong trò chơi tập con (luật: README.md, ghi 08/12 trước khi chạy).

Chạy trên Kaggle CPU trong gói <owner>/flag2027-p2review-p (pack.py của BOOT10K-01); ở máy: DATA_ROOT=D:/FLAG2027_p2review_pack.
Nhánh: C1 (kiểm nối dây), Clo (0.1), Chi (10), Ctu (dò theo từng tập con, lưới 0.01–100, một C chung cho hai logit).
Trò chơi C như CONDBASE-01: logit không còn luồng nào giữ biến điều kiện; C áp cho cả logit chỉ điều kiện. Ra subc.json, report.txt.
"""
print("[boot] SUBC-01", flush=True)
import copy, glob, itertools, json, math, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def find_root():
    for r in (os.environ.get("DATA_ROOT", ""), "/kaggle/input"):
        if r:
            hits = sorted(glob.glob(os.path.join(r, "**", "spec.json"), recursive=True))
            if hits:
                return Path(hits[0]).parent
    raise FileNotFoundError("spec.json")


DATA = find_root()
sys.path.insert(0, str(DATA))
import estim  # noqa: E402
import fuser_core as FC  # noqa: E402

SMOKE = os.environ.get("SMOKE", "0") == "1"
GRID = [0.1, 1.0] if SMOKE else [0.01, 0.1, 1.0, 10.0, 100.0]
ARMS = {"C1": 1.0, "Clo": 0.1, "Chi": 10.0, "Ctu": "tuned"} if not SMOKE else {"C1": 1.0, "Clo": 0.1, "Ctu": "tuned"}
N_BOOT, N_SH = (100, 50) if SMOKE else (1000, 200)
METHOD = "official"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out_subc")
OUT.mkdir(exist_ok=True)
NPROC = max(1, min(4, os.cpu_count() or 1))
T0 = time.time()
MO, MALL = ("OOF4", "M_MAV"), ("OOF4", "M_MAV", "VAL4")
OOF4_CELLS = ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"]

print("[cell] 1. nạp gói", flush=True)
spec = json.load(open(DATA / "spec.json", encoding="utf-8"))
G7, G7_EN, P_IDX, I_IDX = spec["G7"], spec["G7_EN"], spec["P_IDX"], spec["I_IDX"]
oof = pd.read_parquet(DATA / "oof.parquet")
dev = pd.read_parquet(DATA / "dev.parquet")
SC = pd.read_parquet(DATA / "scores_oof.parquet")
SCD = pd.read_parquet(DATA / "scores_dev.parquet")
H7S = [s for s in FC.ALL_STREAMS if s not in FC.GROUPS["ImageBind"]]
folds = sorted(oof["fold"].unique())
EN = oof["cell"].isin(FC.EN_CELLS).to_numpy()
FOLD = oof["fold"].to_numpy()
ALL_BITS = list(itertools.product([0, 1], repeat=7))
FAM_P, FAM_I, PAIR = ["LPCA", "LPCA norms"], ["ISPA", "XALL", "T3", "CCA"], ["LPCA", "ISPA"]
KEEPS = {f"K1:{g}": [g] for g in G7_EN} | {"K2:P": FAM_P, "K2:I": FAM_I, "K2:P_age": FAM_P + ["age"],
                                           "K2:I_age": FAM_I + ["age"], "K3": PAIR}
bits_of = lambda groups: tuple(1 if g in groups else 0 for g in G7_EN)
col = lambda bits: "".join(map(str, bits))
if SMOKE:
    need = {bits_of(v) for v in KEEPS.values()} | {(1,) * 7, (0,) * 7} | {bits_of([g]) for g in G7_EN}
    ALL_BITS = [b for b in ALL_BITS if b in need]


def streams_of(bits):
    keep = {s for g, b in zip(G7, bits) if b for s in FC.GROUPS[g]}
    return [s for s in H7S if s in keep]


def keys_of(bits):
    st = streams_of(bits)
    eP, eI = not any(bits[i] for i in P_IDX), not any(bits[i] for i in I_IDX)
    ki = "I0" if eI else tuple(s for s in st if s in FC.Z_F1)
    kp = "P0" if eP else tuple(s for s in st if s in FC.RFX_G or s in FC.RFX_NG)
    assert (ki == "I0") == (not any(s in FC.Z_F1 for s in st)), bits
    assert ki == "I0" or len(ki) and (kp == "P0" or len(kp))
    return ki, kp


def fit_predict(task):
    """task = (split, C, key) → điểm của logit trên hàng chấm của split."""
    split, C, key = task
    tr, te = SPLITS[split]
    train = oof[tr]
    test = oof[te] if split != "full" else dev
    if key == "I0":
        f = FC.logistic(FC.condition_matrix(train), train["label"], C)
        return task, f(FC.condition_matrix(test))
    if key == "P0":
        d = train[train["protocol"] == "ng"]
        f = FC.logistic(FC.rfx_conditions(d), d["label"], C)
        out = np.zeros(len(test))
        m = (test["protocol"] == "ng").to_numpy()
        if m.any():
            out[m] = f(FC.rfx_conditions(test[m]))
        return task, out
    if key[0] == "I":
        f = FC.f1_fit(train, list(key[1]), C=C)
    else:
        f = FC.rfx_fit(train, list(key[1]), C=C)
    assert f is not None, key
    return task, f(test)


# splits: outer k (học EN của các fold ≠ k, chấm mọi hàng fold k); inner (k, j) (học EN các fold ∉ {k, j}, chấm hàng EN fold j);
# full (học mọi EN, chấm dev)
SPLITS = {("o", k): (EN & (FOLD != k), FOLD == k) for k in folds}
SPLITS |= {("i", k, j): (EN & (FOLD != k) & (FOLD != j), EN & (FOLD == j)) for k in folds for j in folds if j != k}
SPLITS["full"] = (EN, None)
KEYS = sorted({("I", ki) if ki != "I0" else "I0" for b in ALL_BITS for ki in [keys_of(b)[0]]} |
              {("P", kp) if kp != "P0" else "P0" for b in ALL_BITS for kp in [keys_of(b)[1]]}, key=str)
kk = lambda k: "I0" if k == "I0" else "P0" if k == "P0" else k
print(f"{len(ALL_BITS)} tập con, {len(KEYS)} logit khác nhau, {len(SPLITS)} split, lưới C {GRID} ({time.time() - T0:.0f} s)", flush=True)

print("[cell] 2. học bộ trộn: mọi split × C × logit", flush=True)
tasks = [(s, C, k) for s in SPLITS for C in GRID for k in KEYS]
PRED = {}
t0 = time.time()
with mp.get_context("fork").Pool(NPROC) as pool:
    for i, (task, out) in enumerate(pool.imap_unordered(fit_predict, tasks, chunksize=4)):
        PRED[task] = out
        if (i + 1) % 200 == 0 or i + 1 == len(tasks):
            print(f"  {i + 1}/{len(tasks)} lần học [{time.time() - t0:.0f} s]", flush=True)


def kI(bits):
    ki = keys_of(bits)[0]
    return "I0" if ki == "I0" else ("I", ki)


def kP(bits):
    kp = keys_of(bits)[1]
    return "P0" if kp == "P0" else ("P", kp)


def score_split(split, C, bits):
    return PRED[(split, C, kI(bits))] + PRED[(split, C, kP(bits))]


def oof4_point(rows_mask, s):
    t = oof[rows_mask]
    e = []
    for c in OOF4_CELLS:
        p, cell = c.split("/")
        m = np.asarray(FC.cell_mask(t, cell, p), bool)
        e.append(estim.eer_w(s[m], t["label"].to_numpy(float)[m], None, METHOD))
    return float(np.mean(e))


print("[cell] 3. chọn C theo từng tập con (Ctu, CV lồng)", flush=True)
CHOICE = {}
order = sorted(GRID, key=lambda c: (abs(math.log10(c)), c))      # hoà → C gần 1 nhất


def pick(crit):
    best = min(crit.values())
    return next(c for c in order if crit[c] <= best + 1e-12)


for bits in ALL_BITS:
    ch = {}
    for k in folds:
        rows = EN & (FOLD != k)
        crit = {}
        for C in GRID:
            s = np.zeros(len(oof))
            for j in folds:
                if j != k:
                    s[EN & (FOLD == j)] = score_split(("i", k, j), C, bits)
            crit[C] = oof4_point(rows, s[rows])
        ch[k] = pick(crit)
    crit = {}
    for C in GRID:          # VAL4: CV 5 fold trên toàn bộ ô tiếng Anh của OOF = điểm học chéo, chỉ ô tiếng Anh
        s = np.zeros(len(oof))
        for k in folds:
            s[FOLD == k] = score_split(("o", k), C, bits)
        crit[C] = oof4_point(EN, s[EN])
    ch["full"] = pick(crit)
    CHOICE[col(bits)] = ch
print(f"  xong ({time.time() - T0:.0f} s)", flush=True)

print("[cell] 4. điểm của từng nhánh", flush=True)
SCORE = {}
for arm, C in ARMS.items():
    so, sd = {}, {}
    for bits in ALL_BITS:
        o = np.zeros(len(oof))
        for k in folds:
            o[FOLD == k] = score_split(("o", k), CHOICE[col(bits)][k] if C == "tuned" else C, bits)
        so[col(bits)] = o
        sd[col(bits)] = score_split("full", CHOICE[col(bits)]["full"] if C == "tuned" else C, bits)
    SCORE[arm] = (so, sd)
chk = max(max(float(np.abs(SCORE["C1"][0][c] - SC["C:" + c].to_numpy(float)).max()),
              float(np.abs(SCORE["C1"][1][c] - SCD["C:" + c].to_numpy(float)).max())) for c in SCORE["C1"][0])
print(f"kiểm nối dây C1 so với cột trò chơi C của gói (logit, chỉ báo): {chk:.1e}", flush=True)
# Ghi thêm 08/12, trước khi có kết quả (README §3): lbfgs dừng ở điểm khác nhau theo máy / BLAS (smoke 2: lệch 0.02 dù cùng
# phiên bản sklearn / scipy / numpy), nên kiểm nối dây chuyển sang mức nhãn: C1 học lại tại chỗ phải cho cùng nhãn K1–K4 với
# cột trò chơi C của gói ("PK" = số của bài) và |ΔK| ≤ 0.05; mọi nhánh so với C1 học lại tại chỗ.
SCORE["PK"] = ({c: SC["C:" + c].to_numpy(float) for c in SCORE["C1"][0]},
               {c: SCD["C:" + c].to_numpy(float) for c in SCORE["C1"][1]})

print("[cell] 5. thống kê: K1–K4, Shapley, ba cách nhìn", flush=True)
BO, BD = FC.Boot(oof, "oof", N_BOOT, 0), FC.Boot(dev, "dev", N_BOOT, 0)
B2 = copy.copy(BO)
B2.counts = BO.counts[:N_SH]


def stat_task(task):
    arm, c, kind = task
    if kind == "o":
        s = SCORE[arm][0][c]
        return task, (estim.boot_eers(BO, s, METHOD, unit=True).iloc[0], estim.boot_eers(BO, s, METHOD))
    if kind == "d":
        s = SCORE[arm][1][c]
        return task, (estim.boot_eers(BD, s, METHOD, unit=True).iloc[0], estim.boot_eers(BD, s, METHOD))
    s = SCORE[arm][0][c]
    return task, (estim.boot_eers(B2, s, METHOD, unit=True).iloc[0], estim.boot_eers(B2, s, METHOD))


kcols = {col(bits_of(v)) for v in KEEPS.values()} | {col((1,) * 7)}
stasks = [(a, c, k) for a in list(ARMS) + ["PK"] for c in kcols for k in ("o", "d")]
if not SMOKE:
    stasks += [(a, col(b), "s") for a in ARMS for b in ALL_BITS]
ST = {}
t0 = time.time()
with mp.get_context("fork").Pool(NPROC) as pool:
    for i, (task, out) in enumerate(pool.imap_unordered(stat_task, stasks)):
        ST[task] = out
        if (i + 1) % 50 == 0 or i + 1 == len(stasks):
            print(f"  {i + 1}/{len(stasks)} cột [{time.time() - t0:.0f} s]", flush=True)


def diff(arm, a, r, m, arm_r=None):
    kind = "d" if m == "VAL4" else "o"
    A, R = ST[(arm, a, kind)], ST[(arm_r or arm, r, kind)]
    return A[0][m] - R[0][m], (A[1][m] - R[1][m]).to_numpy()


full = col((1,) * 7)
res = {"grid": GRID, "arms": list(ARMS), "check_C1": chk, "smoke": SMOKE, "keep": {}, "K4": {}, "full_vs_H7s": {}}
for arm in list(ARMS) + ["PK"]:
    res["keep"][arm] = {k: {m: estim.summarize(*diff(arm, col(bits_of(v)), full, m)) for m in MALL} for k, v in KEEPS.items()}
    res["K4"][arm] = {f"pair_minus_{g}": {m: estim.summarize(*diff(arm, col(bits_of(PAIR)), col(bits_of([g])), m)) for m in MALL}
                      for g in PAIR}
    if arm != "PK":
        res["full_vs_H7s"][arm] = {m: estim.summarize(*diff(arm, full, full, m, "PK")) for m in MALL}
pairs_K = [(res[t]["C1"][k][m], res[t]["PK"][k][m]) for t in ("keep", "K4") for k in res[t]["C1"] for m in MALL]
chk_K = max(abs(a["delta"] - b["delta"]) for a, b in pairs_K)
flip_K = [(t, k, m) for t in ("keep", "K4") for k in res[t]["C1"] for m in MALL
          if res[t]["C1"][k][m]["verdict"] != res[t]["PK"][k][m]["verdict"]]
res["check_C1_K"] = {"max_abs_dK": chk_K, "label_flips": flip_K}
print(f"kiểm nối dây mức nhãn: |ΔK| lớn nhất {chk_K:.3f}; nhãn khác {flip_K}", flush=True)
assert chk_K <= 0.05 and not flip_K, (chk_K, flip_K)
res["keep_minus_C1"] = {arm: {k: {m: estim.summarize(*[x - y for x, y in zip(diff(arm, col(bits_of(v)), full, m),
                                                                                diff("C1", col(bits_of(v)), full, m))])
                                  for m in MALL} for k, v in KEEPS.items() if k.startswith(("K1", "K2", "K3"))}
                        for arm in ARMS if arm != "C1"}
nb = len(ALL_BITS)
res["tuned_C"] = {"n_subsets": nb, "count_by_C": {str(C): {str(k): sum(CHOICE[col(b)][k] == C for b in ALL_BITS) for k in folds + ["full"]}
                                                    for C in GRID},
                  "n_not_1_by_fold": {str(k): sum(CHOICE[col(b)][k] != 1.0 for b in ALL_BITS) for k in folds + ["full"]},
                  "keep_sets": {k: {str(f): c for f, c in CHOICE[col(bits_of(v))].items()} for k, v in KEEPS.items()}
                               | {"full": {str(f): c for f, c in CHOICE[full].items()}}}

if not SMOKE:
    res["shapley"], res["sums"] = {}, {}
    for arm in ARMS:
        empty = col((0,) * 7)
        val = {}
        for b in ALL_BITS:
            A, E = ST[(arm, col(b), "s")], ST[(arm, empty, "s")]
            val[b] = {m: (float(E[0][m] - A[0][m]), (E[1][m] - A[1][m]).to_numpy()) for m in MO}
        sh = {}
        for i, g in enumerate(G7_EN):
            acc = {m: [0.0, np.zeros(N_SH)] for m in MO}
            for b in ALL_BITS:
                if b[i]:
                    continue
                w = math.factorial(sum(b)) * math.factorial(6 - sum(b)) / math.factorial(7)
                wi = tuple(1 if j == i else v for j, v in enumerate(b))
                for m in MO:
                    acc[m][0] += w * (val[wi][m][0] - val[b][m][0])
                    acc[m][1] = acc[m][1] + w * (val[wi][m][1] - val[b][m][1])
            sh[g] = acc
        res["shapley"][arm] = {g: {m: {"point": sh[g][m][0], "ci95": np.nanpercentile(sh[g][m][1], [2.5, 97.5]).round(3).tolist()}
                                   for m in MO} for g in G7_EN}
        sums = {}
        for m in MO:
            fullpt = float(ST[(arm, full, "s")][0][m])
            alone = {g: val[bits_of([g])][m][0] for g in G7_EN}
            loo = {g: float(ST[(arm, col(tuple(0 if j == i else 1 for j in range(7))), "s")][0][m]) - fullpt
                   for i, g in enumerate(G7_EN)}
            sA, sS, sL = sum(alone.values()), sum(sh[g][m][0] for g in G7_EN), sum(loo.values())
            sums[m] = {"alone": sA, "shapley": sS, "loo": sL, "ratio_alone_loo": sA / sL, "ratio_alone_shapley": sA / sS,
                       "ratio_loo_shapley": sL / sS, "order_holds": sA > sS > sL,
                       "top2": sorted(G7_EN, key=lambda g: sh[g][m][0], reverse=True)[:2]}
        res["sums"][arm] = sums
    res["tau_vs_C1"] = {arm: {m: float(kendalltau([res["shapley"][arm][g][m]["point"] for g in G7_EN],
                                                  [res["shapley"]["C1"][g][m]["point"] for g in G7_EN])[0]) for m in MO}
                        for arm in ARMS if arm != "C1"}

# ---- đọc ----
flips = {arm: [(k, m, res["keep"]["C1"][k][m]["verdict"], res["keep"][arm][k][m]["verdict"]) for k in KEEPS for m in MO
               if res["keep"]["C1"][k][m]["verdict"] != res["keep"][arm][k][m]["verdict"]]
         + [(k, m, res["K4"]["C1"][k][m]["verdict"], res["K4"][arm][k][m]["verdict"]) for k in res["K4"][arm] for m in MO
            if res["K4"]["C1"][k][m]["verdict"] != res["K4"][arm][k][m]["verdict"]] for arm in ARMS if arm != "C1"}
gap_shift = {arm: max(abs(res["keep_minus_C1"][arm][k][m]["delta"]) for k in res["keep_minus_C1"][arm] for m in MO)
             for arm in res["keep_minus_C1"]}
narrow = {arm: min(res["keep_minus_C1"][arm][k][m]["delta"] for k in res["keep_minus_C1"][arm] for m in MO) for arm in res["keep_minus_C1"]}
rule = "S1" if not any(flips.values()) else ("S2" if flips.get("Ctu") else "S2 (chỉ Clo / Chi)")
res["read"] = {"flips": flips, "max_abs_gap_shift": gap_shift, "largest_narrowing": narrow, "rule": rule,
               "S4_ratio_alone_loo": {arm: {m: res["sums"][arm][m]["ratio_alone_loo"] for m in MO} for arm in ARMS} if not SMOKE else None,
               "S4_caveat": any(res["sums"][arm][m]["ratio_alone_loo"] <= 10 for arm in ARMS for m in MO) if not SMOKE else None}
res["seconds"] = time.time() - T0
def jkeys(o):
    """Khoá dict về str (khoá fold kiểu numpy int64 làm json.dump hỏng ở smoke 3)."""
    if isinstance(o, dict):
        return {str(k): jkeys(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jkeys(v) for v in o]
    return o


json.dump(jkeys(res), open(OUT / "subc.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
L = [f"SUBC-01 (smoke {SMOKE}): lưới {GRID}; kiểm C1 logit {chk:.1e}, |ΔK| {chk_K:.3f}, nhãn khác {flip_K}; {res['seconds']:.0f} s",
     f"Ctu chọn C ≠ 1: {res['tuned_C']['n_not_1_by_fold']} / {nb} tập con; theo C: {res['tuned_C']['count_by_C']}",
     f"C chọn cho tập giữ riêng: {res['tuned_C']['keep_sets']}"]
for arm in ARMS:
    L.append(f"[{arm}] hệ đầy đủ − H7s: " + ", ".join(f"{m} {f(res['full_vs_H7s'][arm][m])}" for m in MALL))
    for k in KEEPS:
        L.append(f"  {k:10s} " + " | ".join(f"{m} {f(res['keep'][arm][k][m])}" for m in MALL))
    for k, x in res["K4"][arm].items():
        L.append(f"  {k:16s} " + " | ".join(f"{m} {f(x[m])}" for m in MALL))
    if not SMOKE:
        for m in MO:
            s = res["sums"][arm][m]
            L.append(f"  tổng {m}: giữ riêng {s['alone']:.2f}, Shapley {s['shapley']:.2f}, LOO {s['loo']:.2f}; giữ riêng/LOO "
                     f"{s['ratio_alone_loo']:.1f}; giữ riêng/Shapley {s['ratio_alone_shapley']:.2f}; LOO/Shapley {s['ratio_loo_shapley']:.3f}; top2 {s['top2']}")
L.append(f"đổi nhãn so với C1: {flips}")
L.append(f"độ dịch khoảng giữ riêng lớn nhất: {gap_shift}; thu hẹp lớn nhất: {narrow}")
L.append(f"luật: {rule}; S4 cần điều kiện: {res['read']['S4_caveat']}")
txt = "\n".join(L)
print(txt, flush=True)
(OUT / "report.txt").write_text(txt + "\n", encoding="utf-8")
print("[cell] xong", flush=True)
