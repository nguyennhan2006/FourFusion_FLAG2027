"""H7s: ghép các luồng điểm của notebook 20, 21, 22 thành điểm cuối, rồi chấm EER.

    python h7s.py --in out_09 out_20 out_21 out_22 --out out_h7s

--in   một hay nhiều thư mục (tìm cả thư mục con), chứa đủ tám bảng:
         oof_trials.csv, dev_trials.csv          notebook 09
         streams_rfx_{oof,dev}.csv               notebook 20 (LPCA)
         streams_ca_{oof,dev}.csv                notebook 21 (ISPA)
         streams_f1_{oof,dev}.csv                notebook 22 (XALL, T3)
       và tuỳ chọn oof_trials_hi.csv (tools/make_hindi.py) để có thước đo M_MAV.
--out  ghi scores_h7s_oof.csv, scores_h7s_dev.csv (điểm lớn = cùng người) và h7s.json (EER, khoảng tin cậy, trọng số bộ trộn).

Điểm H7s = logit phía ISPA + logit phía LPCA. Mỗi logit là một hồi quy logistic trên các luồng, các điều kiện về giới / tuổi và
tích luồng × điều kiện:
  phía ISPA  một bộ trộn chung cho mọi cặp;
  phía LPCA  hai bộ trộn, một cho giao thức "g" (cặp sai cùng giới) và một cho "ng"; bộ "g" chỉ dùng ba luồng, không điều kiện.
Bộ trộn chỉ học trên cặp thử tiếng Anh của người train. Điểm OOF của fold k đến từ bộ trộn học trên bốn fold còn lại; điểm dev
đến từ bộ trộn học trên cả năm fold. Nhãn dev chỉ dùng để tính EER.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ISPA_STREAMS = ["xall_deep", "xall_cca", "xall_age", "t3_deep", "t3_cca", "ca"]
LPCA_STREAMS = {"g": ["lpca", "nf", "nv"], "ng": ["lpca", "nf", "nv", "age"]}
LPCA_CONDITIONS = ["p_face_male", "p_voice_male", "gender_agree", "protocol_gender"]
FUSER_CELLS = ["v4_en", "en_ext"]

# thước đo = trung bình EER của các ô (giao thức, danh sách cell)
OOF_CELLS = {f"{p}/{c}": (p, [c]) for c in ("v4_en", "en_ext", "hi_ext") for p in ("ng", "g")}
DEV_CELLS = {"ng/En": ("ng", ["v4_en", "en_ext"]), "g/En": ("g", ["v4_en", "en_ext"]), "ng/Ur": ("ng", ["urdu"]), "g/Ur": ("g", ["urdu"])}
OOF_MEASURES = {"OOF4": ["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"], "M_MAV": ["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"]}
DEV_MEASURES = {"VAL4": list(DEV_CELLS)}


# ---------------------------------------------------------------- đọc bảng
def find(name, folders, required=True):
    hits = sorted({p.resolve() for d in folders for p in Path(d).rglob(name)})
    if len(hits) > 1 or (required and not hits):
        raise SystemExit(f"cần đúng một file {name} trong {[str(d) for d in folders]}, tìm thấy: {[str(h) for h in hits]}")
    return hits[0] if hits else None


def load(part, folders):
    trials = pd.read_csv(find(f"{part}_trials.csv", folders))
    hindi = find("oof_trials_hi.csv", folders, required=False) if part == "oof" else None
    if hindi:
        trials = pd.concat([trials, pd.read_csv(hindi)], ignore_index=True)
    table = trials[["key", "cell", "protocol", "label", "face_person", "voice_person"] + (["fold"] if part == "oof" else [])]
    wanted = {"f1": ISPA_STREAMS[:-1] + ["pf", "pv", "agef", "agev"], "ca": ["ca"], "rfx": LPCA_STREAMS["ng"] + LPCA_CONDITIONS}
    for head, columns in wanted.items():
        path = find(f"streams_{head}_{part}.csv", folders)
        streams = pd.read_csv(path).rename(columns={"t3": "lpca"})     # bảng chạy trước nhánh này gọi luồng lpca là t3
        table = table.merge(streams[["key"] + columns], on="key", how="left", validate="one_to_one")
        lost = int(table[columns].isna().any(axis=1).sum())
        if lost:
            raise SystemExit(f"{path}: {lost} / {len(table)} cặp thử thiếu điểm (bảng luồng và bảng cặp thử không cùng một lượt chạy?)")
    return table


# ---------------------------------------------------------------- bộ trộn
def with_products(streams, conditions):
    return np.hstack([streams, conditions, (streams[:, :, None] * conditions[:, None, :]).reshape(len(streams), -1)])


def ispa_design(t):
    face_male, voice_male, face_age, voice_age = (t[c].to_numpy(float) for c in ("pf", "pv", "agef", "agev"))
    conditions = np.column_stack([face_male, voice_male, np.abs(face_male - voice_male), face_age, voice_age, np.abs(face_age - voice_age)])
    return with_products(t[ISPA_STREAMS].to_numpy(float), conditions)


def lpca_design(t, protocol):
    streams = t[LPCA_STREAMS[protocol]].to_numpy(float)
    return streams if protocol == "g" else with_products(streams, t[LPCA_CONDITIONS].to_numpy(float))


def fit_logistic(X, y):
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(X), y)
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def logit(X, f):
    return (X - np.array(f["mean"])) / np.array(f["scale"]) @ np.array(f["coef"]) + f["intercept"]


def fit_fuser(t):
    t = t[t["cell"].isin(FUSER_CELLS)]
    fuser = {"ispa": fit_logistic(ispa_design(t), t["label"])}
    for p in ("g", "ng"):
        d = t[t["protocol"] == p]
        fuser[f"lpca_{p}"] = fit_logistic(lpca_design(d, p), d["label"])
    return fuser


def apply_fuser(t, fuser):
    score = logit(ispa_design(t), fuser["ispa"])
    for p in ("g", "ng"):
        m = (t["protocol"] == p).to_numpy()
        if m.any():
            score[m] += logit(lpca_design(t[m], p), fuser[f"lpca_{p}"])
    return score


def out_of_fold(t):
    score = np.zeros(len(t))
    for fold in sorted(t["fold"].unique()):
        held = (t["fold"] == fold).to_numpy()
        score[held] = apply_fuser(t[held], fit_fuser(t[~held]))
    return score


# ---------------------------------------------------------------- EER và bootstrap
def eer(score, label, weights=None):
    """EER (%) theo cách của script chấm chính thức: giao điểm FNR = FPR, nội suy tuyến tính trên đường ROC.

    weights (B × n): mỗi hàng là một lần rút bootstrap, trả về B giá trị. Không có weights thì trả về một số.
    """
    score, label = np.asarray(score, float), np.asarray(label, float)
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], label[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])              # điểm trùng nhau gom vào một ngưỡng
    w = np.ones((1, len(s))) if weights is None else np.asarray(weights, float)[:, order]
    tp, fp = np.cumsum(w * y, axis=1)[:, ends], np.cumsum(w * (1 - y), axis=1)[:, ends]
    zero = np.zeros((len(w), 1))
    with np.errstate(invalid="ignore", divide="ignore"):             # lần rút không có cặp đúng / sai nào cho ra NaN
        tpr, fpr = np.hstack([zero, tp / tp[:, -1:]]), np.hstack([zero, fp / fp[:, -1:]])
        gap = 1 - fpr - tpr                                          # giảm từ 1 xuống −1 dọc đường ROC
        j, r = np.argmax(gap <= 0, axis=1), np.arange(len(w))
        t = gap[r, j - 1] / (gap[r, j - 1] - gap[r, j])
        out = 100 * (fpr[r, j - 1] + t * (fpr[r, j] - fpr[r, j - 1]))
    return float(out[0]) if weights is None else out


def evaluate(table, score, cells, measures, n_boot, seed=0, chunk=250):
    """EER từng ô, thước đo, và khoảng tin cậy 95 % khi rút lại người mặt (mỗi người mang theo mọi cặp thử của mình)."""
    people, person = np.unique(table["face_person"], return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = [np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)) for _ in range(n_boot)]
    label, point, draws = table["label"].to_numpy(), {}, {}
    for name, (protocol, members) in cells.items():
        m = np.flatnonzero((table["protocol"] == protocol) & table["cell"].isin(members))
        if len(m):
            point[name] = eer(score[m], label[m])
            draws[name] = [eer(score[m], label[m], np.array(counts[i:i + chunk])[:, person[m]]) for i in range(0, n_boot, chunk)]
            draws[name] = np.concatenate(draws[name]) if n_boot else np.array([])
    for name, members in measures.items():
        if all(c in point for c in members):
            point[name] = float(np.mean([point[c] for c in members]))
            draws[name] = np.mean([draws[c] for c in members], axis=0)
    return {name: {"eer": point[name], "ci95": np.nanpercentile(draws[name], [2.5, 97.5]).tolist() if n_boot else None} for name in point}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="folders", nargs="+", required=True, help="thư mục chứa các bảng của notebook 09, 20, 21, 22")
    ap.add_argument("--out", default="out_h7s")
    ap.add_argument("--boot", type=int, default=1000, help="số lần rút bootstrap; 0 = không tính khoảng tin cậy")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    oof, dev = load("oof", args.folders), load("dev", args.folders)
    fuser = fit_fuser(oof)
    oof["score"], dev["score"] = out_of_fold(oof), apply_fuser(dev, fuser)
    result = {"oof": evaluate(oof, oof["score"].to_numpy(), OOF_CELLS, OOF_MEASURES, args.boot),
              "dev": evaluate(dev, dev["score"].to_numpy(), DEV_CELLS, DEV_MEASURES, args.boot)}
    for part, table in (("oof", oof), ("dev", dev)):
        table[["key", "cell", "protocol", "label", "face_person", "voice_person", "score"]].to_csv(out / f"scores_h7s_{part}.csv", index=False)
        print(f"{part}: {len(table)} cặp thử")
        for name, r in result[part].items():
            ci = f"  [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]" if r["ci95"] else ""
            print(f"  {name:10s} {r['eer']:6.2f}{ci}")
    result["fuser"] = {"streams": {"ispa": ISPA_STREAMS, "lpca": LPCA_STREAMS}, **fuser}
    (out / "h7s.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print("đã lưu", out / "h7s.json")


if __name__ == "__main__":
    main()
