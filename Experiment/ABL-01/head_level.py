"""ABL-01: đọc tạm mức đầu học (28/11 đêm). Chạy: python Experiment/ABL-01/head_level.py Experiment/ABL-01 (CPU khoảng 7 phút; cần output các nhánh ở E:/FLAG2027_r01_outputs). OOF4 / VAL4 từng nhánh, Δ so với đối chứng, CI bootstrap ghép cặp theo người mặt.
Luật đọc README §2, áp ở mức đầu học (H6 cho nhánh L = bộ trộn RFX; CA đứng riêng cho nhánh I; T3 sâu cho nhánh X).
Mức hệ H7 / H8 do notebook 31 tính sau."""
import glob, json, os, sys
import numpy as np, pandas as pd

ROOT = "E:/FLAG2027_r01_outputs"
OUT = sys.argv[1]
B = 1000
rng = np.random.default_rng(2031)

fold_dir = f"{ROOT}/<account>__flag-2027-r01-09-fold"
cols = ["key", "cell", "protocol", "label", "face_person", "voice_person"]
oof_tr = pd.concat([pd.read_csv(f"{fold_dir}/oof_trials.csv", usecols=cols),
                    pd.read_csv("E:/FLAG2027_r01_hindi/oof_trials_hi.csv", usecols=cols)], ignore_index=True)
v2 = (oof_tr["cell"] == "en_ext") & oof_tr["voice_person"].str.startswith("mav_v2|")
oof_tr = pd.concat([oof_tr, oof_tr[v2].assign(cell="en_v2")], ignore_index=True)
oof_tr["c"] = oof_tr["protocol"] + "/" + oof_tr["cell"]
dev_tr = pd.read_csv(f"{fold_dir}/dev_trials.csv", usecols=cols + ["lang"])
dev_tr["c"] = dev_tr["protocol"] + "/" + np.where(dev_tr["lang"] == "Urdu", "Ur", "En")
OOF4 = ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"]
VAL4 = ["ng/En", "g/En", "ng/Ur", "g/Ur"]
EXTRA = ["ng/hi_ext", "g/hi_ext", "ng/en_v2", "g/en_v2"]


def boot_weights(tr):
    people = np.array(sorted(tr["face_person"].unique()))
    idx = pd.Series(np.arange(len(people)), index=people)[tr["face_person"]].to_numpy()
    draws = rng.integers(0, len(people), size=(B, len(people)))
    cnt = np.zeros((B, len(people)), dtype=np.float32)
    for b in range(B):
        np.add.at(cnt[b], draws[b], 1)
    return idx, cnt


oof_idx, oof_cnt = boot_weights(oof_tr)
dev_idx, dev_cnt = boot_weights(dev_tr)


def eer_w(score_sorted_lab, w):
    # score đã sắp giảm dần; w: (k, n) trọng số theo hàng. Trả EER (%) cho từng dòng của w.
    lab = score_sorted_lab
    wp, wn = w * lab, w * (1 - lab)
    tp, fp = np.cumsum(wp, 1), np.cumsum(wn, 1)
    P, N = tp[:, -1:], fp[:, -1:]
    fnr, fpr = 1 - tp / P, fp / N
    i = np.argmin(np.abs(fnr - fpr), 1)
    r = np.arange(len(i))
    return 100 * (fnr[r, i] + fpr[r, i]) / 2


def cell_eers(table, tr, idx, cnt, cells, col):
    m = tr[["key", "c", "label"]].assign(_i=idx).merge(table[["key", col]], on="key")
    point, boots = {}, {}
    for c in cells:
        s = m[m["c"] == c]
        if s.empty:
            continue
        o = np.argsort(-s[col].to_numpy(), kind="stable")
        lab = s["label"].to_numpy()[o].astype(np.float32)
        pi = s["_i"].to_numpy()[o]
        point[c] = float(eer_w(lab, np.ones((1, len(lab)), np.float32))[0])
        bb = []
        for k in range(0, B, 200):
            bb.append(eer_w(lab, cnt[k:k + 200][:, pi]))
        boots[c] = np.concatenate(bb)
    return point, boots


def find_arm(tag):
    hits = [d for d in glob.glob(f"{ROOT}/*__flag-2027-r01-abl-{tag.lower()}*/abl_{tag}") if "smoke" not in d]
    return hits[0] if hits else None


arms = [l.split("\t")[0] for l in open("Experiment/ABL-01/arms.tsv", encoding="utf-8").read().splitlines()[1:] if l.strip()]
spec = {"L": ("rfx", ["logit", "t3"]), "I": ("ca", ["ca"]), "X": ("f1", ["t3_deep", "t3_cca", "xall_deep"])}
res = {}
for tag in arms:
    d = find_arm(tag)
    if d is None:
        print("thiếu", tag); continue
    head, streams = spec[tag[0]]
    oof = pd.read_csv(f"{d}/streams_{head}_oof.csv")
    dev = pd.read_csv(f"{d}/streams_{head}_dev.csv")
    res[tag] = {"dir": d}
    for col in streams:
        po, bo = cell_eers(oof, oof_tr, oof_idx, oof_cnt, OOF4 + EXTRA, col)
        pd_, bd = cell_eers(dev, dev_tr, dev_idx, dev_cnt, VAL4, col)
        res[tag][col] = (po, bo, pd_, bd)
    print("xong", tag, flush=True)

# đợt 3 (kiểm tái lập)
ref = {"L": (f"{ROOT}/<account>__flag-2027-r01-20-rfx", "rfx", "logit"), "X": (f"{ROOT}/<account>__flag-2027-r01-22-xall-t3", "f1", "t3_deep")}

rows, summ = [], {}
def agg(p, keys):
    return float(np.mean([p[k] for k in keys]))
def aggb(b, keys):
    return np.mean([b[k] for k in keys], 0)

ctrl = {"L": "L00", "I": "I00", "X": "X00"}
main_col = {"L": "logit", "I": "ca", "X": "t3_deep"}
floor = {}
for g, (a, b) in {"L": ("L00", "L01"), "I": ("I00", "I01")}.items():
    if a in res and b in res:
        col = main_col[g]
        floor[g] = abs(agg(res[b][col][0], OOF4) - agg(res[a][col][0], OOF4))
floor.setdefault("X", 0.142)

for tag in res:
    g = tag[0]
    for col in spec[g][1]:
        po, bo, pdv, bd = res[tag][col]
        r = {"tag": tag, "stream": col, "OOF4": agg(po, OOF4), "VAL4": agg(pdv, VAL4) if all(k in pdv for k in VAL4) else np.nan}
        for k in OOF4 + EXTRA:
            r[k] = po.get(k, np.nan)
        for k in VAL4:
            r[k] = pdv.get(k, np.nan)
        r["hi_gap"] = (agg(po, ["ng/hi_ext", "g/hi_ext"]) - agg(po, ["ng/en_v2", "g/en_v2"])) if "ng/hi_ext" in po else np.nan
        c = ctrl[g]
        if c in res and tag != c:
            cpo, cbo, cpd, cbd = res[c][col]
            d_oof = r["OOF4"] - agg(cpo, OOF4)
            db = aggb(bo, OOF4) - aggb(cbo, OOF4)
            lo, hi = np.quantile(db, [0.025, 0.975])
            r["dOOF4"], r["dOOF4_lo"], r["dOOF4_hi"] = d_oof, lo, hi
            r["dVAL4"] = r["VAL4"] - agg(cpd, VAL4)
            dbd = aggb(bd, VAL4) - aggb(cbd, VAL4)
            r["dVAL4_lo"], r["dVAL4_hi"] = np.quantile(dbd, [0.025, 0.975])
            gcells = ["g/v4_en", "g/en_ext"]; ncells = ["ng/v4_en", "ng/en_ext"]
            r["d_g"] = agg(po, gcells) - agg(cpo, gcells)
            r["d_ng"] = agg(po, ncells) - agg(cpo, ncells)
            r["d_En_dev"] = agg(pdv, ["ng/En", "g/En"]) - agg(cpd, ["ng/En", "g/En"])
            r["d_Ur_dev"] = agg(pdv, ["ng/Ur", "g/Ur"]) - agg(cpd, ["ng/Ur", "g/Ur"])
            if col == main_col[g]:
                f = floor[g]
                if lo > 0 or hi < 0:
                    verdict = "có đóng góp" if abs(d_oof) > 2 * f else "chưa kết luận (CI ≠ 0 nhưng |Δ| ≤ 2 × sàn)"
                elif lo >= -0.3 and hi <= 0.3:
                    verdict = "không đóng góp"
                else:
                    verdict = "chưa kết luận"
                r["verdict"] = verdict
        rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/abl_head_level.csv", index=False, float_format="%.3f")
# kiểm tái lập so với đợt 3
rep = {}
for g, (dref, head, col) in ref.items():
    c = ctrl[g]
    if c in res and os.path.isdir(dref):
        a = pd.read_csv(f"{res[c]['dir']}/streams_{head}_oof.csv")[["key", col]]
        b = pd.read_csv(f"{dref}/streams_{head}_oof.csv")[["key", col]]
        m = a.merge(b, on="key")
        rep[g] = {"n": len(m), "max_abs": float((m[col + "_x"] - m[col + "_y"]).abs().max()),
                  "spearman": float(m[col + "_x"].rank().corr(m[col + "_y"].rank()))}
json.dump({"floor": floor, "repro": rep}, open(f"{OUT}/abl_meta.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
show = ["tag", "stream", "OOF4", "VAL4", "dOOF4", "dOOF4_lo", "dOOF4_hi", "d_g", "d_ng", "dVAL4", "d_En_dev", "d_Ur_dev", "hi_gap", "verdict"]
print(df[[c for c in show if c in df.columns]].round(2).to_string(index=False))
print("sàn seed:", floor); print("tái lập:", rep)
