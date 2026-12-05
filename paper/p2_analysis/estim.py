"""Ước lượng EER có trọng số và bộ rút bootstrap dùng chung cho các phân tích phản biện P2 (viết 01/12/2026).

Dùng bởi compute.py, dyad.py và Experiment/{EERPIN,ACTORBOOT,MULTI,SUBSET,FROZEN}-01/run.py.

eer_w(s, y, W, method): EER (%) của một vectơ điểm (cao = cùng người) dưới nhiều bộ trọng số W (B × n).
  method="official": như challenge/eval_submission.py của repo công khai SwapnilKhandoker101/FLAG_2027 (commit 4871141,
    18/09/2026): roc_curve (ngưỡng phân biệt, điểm trùng gom một bước) + brentq trên interp1d(fpr, tpr), tức điểm
    FNR = FPR nội suy tuyến tính trên đường ROC. Script đó tính trên −score vì file nộp lưu −score.
  method="step": như lớp Boot của notebook 32 (cumsum từng cặp, argmin |FNR − FPR|, trung bình hai tỉ lệ).
"""
import numpy as np
import pandas as pd

METHODS = ("official", "step")
CHUNK = 250


def _eer_block(s_sorted, y_sorted, W, ends, method):
    tp = np.cumsum(W * y_sorted, axis=1)
    fp = np.cumsum(W * (1.0 - y_sorted), axis=1)
    P, N = tp[:, -1:], fp[:, -1:]
    bad = (P[:, 0] <= 0) | (N[:, 0] <= 0)
    P, N = np.where(P > 0, P, 1.0), np.where(N > 0, N, 1.0)
    r = np.arange(len(W))
    if method == "step":
        fnr, fpr = 1 - tp / P, fp / N
        k = np.argmin(np.abs(fnr - fpr), axis=1)
        out = 100 * (fnr[r, k] + fpr[r, k]) / 2
    else:
        z = np.zeros((len(W), 1))
        tpr = np.hstack([z, tp[:, ends] / P])
        fpr = np.hstack([z, fp[:, ends] / N])
        g = 1.0 - fpr - tpr                      # không tăng dọc đường ROC; g[0] = 1, g[-1] = −1
        j = np.argmax(g <= 0, axis=1)            # đoạn đầu tiên cắt đường FNR = FPR (j ≥ 1)
        g0, g1 = g[r, j - 1], g[r, j]
        t = np.where(g0 - g1 > 0, g0 / np.where(g0 - g1 > 0, g0 - g1, 1.0), 0.0)
        out = 100 * (fpr[r, j - 1] + t * (fpr[r, j] - fpr[r, j - 1]))
    out[bad] = np.nan
    return out


def eer_w(s, y, W=None, method="official"):
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    if W is None:
        return float(_eer_block(s, y, np.ones((1, len(s))), ends, method)[0])
    W = np.atleast_2d(W)
    return np.concatenate([_eer_block(s, y, np.asarray(W[i:i + CHUNK][:, o], float), ends, method)
                           for i in range(0, len(W), CHUNK)])


def eer_official_reference(s, y):
    # Gọi đúng các hàm của script chính thức (điểm nội bộ cao = cùng người, nên không đổi dấu).
    from scipy.interpolate import interp1d
    from scipy.optimize import brentq
    from sklearn import metrics
    fpr, tpr, _ = metrics.roc_curve(y, s)
    return 100 * brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)


def boot_eers(boot, score, method="official", unit=False):
    """Như Boot.eers của notebook 32 nhưng chọn được ước lượng. unit=True: một hàng, trọng số 1 (ước lượng điểm)."""
    labels = boot.table["label"].to_numpy(float)
    out = {}
    for name, m in boot.groups:
        idx = np.flatnonzero(m)
        W = None if unit else boot.counts[:, boot.pidx[idx]]
        out[name] = np.atleast_1d(eer_w(score[idx], labels[idx], W, method))
    df = pd.DataFrame(out)
    if boot.kind == "oof":
        df["OOF4"] = df[["ng/v4_en", "g/v4_en", "ng/en_ext", "g/en_ext"]].mean(axis=1)
        if "ng/hi_ext" in df:
            df["OOF-Hi"] = df[["ng/hi_ext", "g/hi_ext"]].mean(axis=1)
            df["M_MAV"] = df[["ng/en_ext", "g/en_ext", "ng/hi_ext", "g/hi_ext"]].mean(axis=1)
    else:
        df["VAL4"] = df[["ng/En", "g/En", "ng/Ur", "g/Ur"]].mean(axis=1)
        df["En"] = df[["ng/En", "g/En"]].mean(axis=1)
        df["Ur"] = df[["ng/Ur", "g/Ur"]].mean(axis=1)
    return df


class TableDraws:
    """Bộ rút ở mức bảng, chung cho mọi ô: mỗi lần rút là vectơ đếm trên hợp người mặt và người giọng của bảng."""

    def __init__(self, table, n=1000, seed=0):
        fp, vp = table["face_person"].to_numpy(), table["voice_person"].to_numpy()
        ppl = np.unique(np.concatenate([fp, vp]))
        ix = pd.Series(np.arange(len(ppl)), index=ppl)
        self.fi, self.vi = ix[fp].to_numpy(), ix[vp].to_numpy()
        rng = np.random.default_rng(seed)
        p = np.full(len(ppl), 1 / len(ppl))
        self.d1 = rng.multinomial(len(ppl), p, size=n).astype(np.float32)
        self.d2 = rng.multinomial(len(ppl), p, size=n).astype(np.float32)
        self.n_persons = len(ppl)

    def weights(self, idx, scheme):
        if scheme == "actor":
            return self.d1[:, self.fi[idx]] * self.d1[:, self.vi[idx]]
        if scheme == "dyad":
            return self.d1[:, self.fi[idx]] * self.d2[:, self.vi[idx]]
        raise ValueError(scheme)


def verdict(d, ci95, ci90, margin=0.3):
    if abs(d) >= margin and (ci95[0] > 0 or ci95[1] < 0):
        return "harm" if d > 0 else "help"
    if -margin <= ci90[0] and ci90[1] <= margin:
        return "equiv"
    return "inconcl"


def summarize(d_point, d_boot, margin=0.3):
    d_boot = np.asarray(d_boot, float)
    ci95 = np.nanpercentile(d_boot, [2.5, 97.5]).round(3).tolist()
    ci90 = np.nanpercentile(d_boot, [5, 95]).round(3).tolist()
    return {"delta": float(d_point), "ci95": ci95, "ci90": ci90, "verdict": verdict(d_point, ci95, ci90, margin)}
