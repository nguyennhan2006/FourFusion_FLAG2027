"""IDEAREPRO-01: chấm các ý B1–B9 trên r01 (luật: README.md, ghi 05/12 trước khi chạy).

    python Experiment/IDEAREPRO-01/score.py b5     # máy: bốn mạng trộn (FUSENET-01) trên luồng H7s → out/b5.json
    python Experiment/IDEAREPRO-01/score.py b1     # khi abl_R1a / abl_R1b đã về E:/FLAG2027_r01_outputs → out/b1.json

Hệ gốc, bộ trộn học chéo, ước lượng EER và bootstrap như FUSERABL-01 (SUBSET-01.load_ns, paper/p2_analysis/estim).
"""
import importlib.util, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S01 = _load("subset01", ROOT / "Experiment/SUBSET-01/run.py")
ISPA = _load("ispa_score", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
METHOD = S01.METHOD
NG, G = ["ng/v4_en", "ng/en_ext"], ["g/v4_en", "g/en_ext"]
RULE, DESC = ("OOF4", "M_MAV"), ("OOF4_ng", "OOF4_g", "v4_en", "en_ext")
T0 = time.time()


def say(msg):
    print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)


class Scorer:
    """H7s gốc + mọi điểm của chương trình, cùng bảng cặp thử và cùng bootstrap theo người."""

    def __init__(self):
        self.ns = ns = S01.load_ns()
        self.oof, self.dev = ns["oof"], ns["dev"]
        self.H7S = [s for s in ns["ALL_STREAMS"] if s not in ns["GROUPS"]["ImageBind"]]
        self.scores, self.memo = {}, {}
        self.scores["base"] = self.system(self.H7S)
        ref = pd.read_parquet(ROOT / "Experiment/SUBSET-01/out/subsets_oof.parquet", columns=["S1111111"])["S1111111"]
        self.check = float(np.abs(self.scores["base"][0] - ref.to_numpy()).max())
        say(f"H7s = {self.H7S}; kiểm với SUBSET-01 {self.check:.1e}")
        assert self.check <= 1e-9, self.check

    def system(self, streams, **kw):
        return self.ns["system"](self.oof, self.dev, streams, **kw)["H7"]

    def add_stream(self, name, tag, head="ca", col="ca", side="f1"):
        """Thêm cột `col` của abl_<tag>/streams_<head>_* vào bảng OOF / dev (khoá en_v2 dùng lại hàng en_ext)."""
        folder = ISPA.arm_folder(tag, head)
        assert folder is not None, f"chưa có output của nhánh {tag}"
        for t, part in ((self.oof, "oof"), (self.dev, "dev")):
            raw = pd.read_csv(folder / f"streams_{head}_{part}.csv").set_index("key")[col]
            key = np.where(t["cell"] == "en_v2", t["key"].str.replace("_v2$", "", regex=True), t["key"])
            missing = pd.Index(key).difference(raw.index)
            assert not len(missing), f"{tag}: thiếu {len(missing)} cặp thử, ví dụ {list(missing[:3])}"
            t[name] = raw.loc[key].to_numpy(float)
        lists = [self.ns["Z_F1"]] if side == "f1" else [self.ns["RFX_NG"], self.ns["RFX_G"]]
        for lst in lists:      # sửa tại chỗ: các hàm của notebook 32 đọc đúng những danh sách này
            if name not in lst:
                lst.append(name)
        say(f"thêm luồng {name} từ {folder}")

    def stats(self, k):
        if k not in self.memo:
            o, d = self.scores[k]
            po = estim.boot_eers(self.ns["boot_oof"], o, METHOD, unit=True).iloc[0].copy()
            bo = estim.boot_eers(self.ns["boot_oof"], o, METHOD)
            for x, ax in ((po, 0), (bo, 1)):
                x["OOF4_ng"] = x[NG].mean(axis=ax)
                x["OOF4_g"] = x[G].mean(axis=ax)
                x["v4_en"] = x[["ng/v4_en", "g/v4_en"]].mean(axis=ax)
                x["en_ext"] = x[["ng/en_ext", "g/en_ext"]].mean(axis=ax)
            self.memo[k] = dict(po=po, bo=bo, pd=estim.boot_eers(self.ns["boot_dev"], d, METHOD, unit=True).iloc[0],
                                bd=estim.boot_eers(self.ns["boot_dev"], d, METHOD))
        return self.memo[k]

    def point(self, k):
        S = self.stats(k)
        return {m: round(float(S["po"][m]), 3) for m in RULE + DESC} | {"VAL4": round(float(S["pd"]["VAL4"]), 3)}

    def contrast(self, a, r="base"):
        A, R = self.stats(a), self.stats(r)
        out = {m: estim.summarize(A["po"][m] - R["po"][m], (A["bo"][m] - R["bo"][m]).to_numpy()) for m in RULE + DESC}
        out["VAL4"] = estim.summarize(A["pd"]["VAL4"] - R["pd"]["VAL4"], (A["bd"]["VAL4"] - R["bd"]["VAL4"]).to_numpy())
        return out

    def stream_alone(self, col, tables=None):
        o, d = tables or (self.oof, self.dev)
        k = f"alone:{col}:{id(o)}"
        self.scores[k] = (o[col].to_numpy(float), d[col].to_numpy(float))
        return self.point(k)

    def swap(self, k, **tags):
        """H7s với bảng luồng của một đầu học thay bằng output nhánh (head=tag, head ∈ ca / rfx / f1), như ISPA-FACTOR-01."""
        fo = dict(self.ns["base_folders"])
        for head, tag in tags.items():
            fo[head] = ISPA.arm_folder(tag, head)
            assert fo[head] is not None, f"chưa có output của nhánh {tag}"
        o, d = self.ns["merged"](fo, "oof"), self.ns["merged"](fo, "dev")
        assert (o["key"].to_numpy() == self.oof["key"].to_numpy()).all(), f"{k}: thứ tự cặp thử khác gốc"
        self.scores[k] = self.ns["system"](o, d, self.H7S)["H7"]
        say(f"{k} xong ({fo})")
        return o, d


def show(res):
    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
    for k, x in res.items():
        print(f"{k:10s} OOF4 {f(x['OOF4'])} | MAV {f(x['M_MAV'])} | VAL4 {f(x['VAL4'])} | "
              f"ng {x['OOF4_ng']['delta']:+.2f} g {x['OOF4_g']['delta']:+.2f} | v4_en {x['v4_en']['delta']:+.2f} en_ext {x['en_ext']['delta']:+.2f}")


def dump(name, res):
    OUT.mkdir(exist_ok=True)
    json.dump(res, open(OUT / f"{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


# ---------------- B1: đầu đối chiếu CC ----------------
def b1():
    S = Scorer()
    S.add_stream("cc", "R1a")
    S.add_stream("cc_b", "R1b")
    H, noca = S.H7S, [s for s in S.H7S if s != "ca"]
    arms = {"Q1_add": H + ["cc"], "Q2_swap": noca + ["cc"], "R1b_add": H + ["cc_b"], "R1b_swap": noca + ["cc_b"]}
    for k, st in arms.items():
        S.scores[k] = S.system(st)
        say(f"{k} xong")
    res = {"check_base": S.check, "base": S.point("base"),
           "rule": {k: S.contrast(k) for k in ("Q1_add", "Q2_swap")},
           "desc": {"R1b_add": S.contrast("R1b_add"), "R1b_swap": S.contrast("R1b_swap"),
                    "R1b_vs_R1a_add": S.contrast("R1b_add", "Q1_add")},
           "alone": {c: S.stream_alone(c) for c in ("cc", "cc_b", "ca")}}
    dump("b1", res)
    show(res["rule"] | res["desc"])
    print("đứng riêng:", res["alone"])


# ---------------- B4: người Nam Á vào tập người chính (thay bảng ISPA) ----------------
def b4():
    S = Scorer()
    ta = S.swap("R4a", ca="R4a")
    tc = S.swap("R4c", ca="R4c")
    res = {"check_base": S.check, "base": S.point("base"),
           "rule": {"Q1_R4a_vs_H7s": S.contrast("R4a"), "Q2_R4a_vs_R4c": S.contrast("R4a", "R4c")},
           "desc": {"R4c_vs_H7s": S.contrast("R4c")},
           "alone": {"ca_I00": S.stream_alone("ca"), "ca_R4a": S.stream_alone("ca", ta), "ca_R4c": S.stream_alone("ca", tc)}}
    dump("b4", res)
    show(res["rule"] | res["desc"])
    print("đứng riêng:", res["alone"])


# ---------------- B8: lô âm khó theo láng giềng trong LPCA (thay bảng RFX) ----------------
def b8():
    S = Scorer()
    ta = S.swap("R8a", rfx="R8a")
    tb = S.swap("R8b", rfx="R8b")
    tl = S.swap("L01", rfx="L01")
    res = {"check_base": S.check, "base": S.point("base"),
           "rule": {"Q1_R8a_vs_H7s": S.contrast("R8a"), "rep_R8b_vs_L01": S.contrast("R8b", "L01")},
           "desc": {"L01_vs_H7s": S.contrast("L01")},
           "alone": {"lpca_L00": S.stream_alone("lpca"), "lpca_R8a": S.stream_alone("lpca", ta),
                     "lpca_L01": S.stream_alone("lpca", tl), "lpca_R8b": S.stream_alone("lpca", tb)}}
    dump("b8", res)
    show(res["rule"] | res["desc"])
    print("đứng riêng:", res["alone"])


# ---------------- B2: adapter mặt B3 (thay bảng RFX và ISPA) ----------------
def b2():
    S = Scorer()
    tl = S.swap("R2L", rfx="R2L")
    ti = S.swap("R2I", ca="R2I")
    S.swap("R2", rfx="R2L", ca="R2I")
    res = {"check_base": S.check, "base": S.point("base"), "rule": {"Q1_R2_vs_H7s": S.contrast("R2")},
           "desc": {"R2L_only": S.contrast("R2L"), "R2I_only": S.contrast("R2I")},
           "alone": {"lpca_L00": S.stream_alone("lpca"), "lpca_R2L": S.stream_alone("lpca", tl),
                     "ca_I00": S.stream_alone("ca"), "ca_R2I": S.stream_alone("ca", ti)}}
    dump("b2", res)
    show(res["rule"] | res["desc"])
    print("đứng riêng:", res["alone"])


# ---------------- B9: chưng cất câu nói, thầy video (thay bảng ISPA) ----------------
def b9():
    S = Scorer()
    t = S.swap("R9a", ca="R9a")
    res = {"check_base": S.check, "base": S.point("base"), "rule": {"R9a_vs_H7s": S.contrast("R9a")},
           "alone": {"ca_I00": S.stream_alone("ca"), "ca_R9a": S.stream_alone("ca", t)}}
    dump("b9", res)
    show(res["rule"])
    print("đứng riêng:", res["alone"])


# ---------------- B5: bộ trộn phi tuyến (mạng của FUSENET-01, công thức cố định) ----------------
# make_net / huấn luyện chép từ Experiment/FUSENET-01/run.py (không import: module đó nạp cả FUSEARCH-01 lúc import).
SEEDS, EPOCHS, BATCH, C_LIN, LR, WD = (0, 1), 30, 1024, 0.1, 3e-3, 1e-2
NETS = ["MLP", "RES", "GATE", "SET"]


def make_net(kind, d, ns, k, sign, lin0):
    import torch, torch.nn as nn, torch.nn.functional as F

    class MLP(nn.Module):
        def __init__(s):
            super().__init__()
            s.b = nn.Sequential(nn.Linear(ns + k, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))

        def forward(s, X):
            return s.b(X[:, :ns + k]).squeeze(1)

    class RES(nn.Module):
        def __init__(s):
            super().__init__(); s.lin = nn.Linear(d, 1); s.b = nn.Sequential(nn.Linear(ns + k, 16), nn.GELU(), nn.Linear(16, 1))
            with torch.no_grad():
                s.lin.weight.copy_(torch.tensor(np.asarray(lin0[0]), dtype=torch.float32)[None]); s.lin.bias.fill_(float(lin0[1]))
                s.b[2].weight.zero_(); s.b[2].bias.zero_()

        def forward(s, X):
            return (s.lin(X) + s.b(X[:, :ns + k])).squeeze(1)

    class GATE(nn.Module):
        def __init__(s):
            super().__init__(); s.h = nn.Sequential(nn.Linear(k, 16), nn.GELU()); s.a = nn.Linear(16, ns); s.c = nn.Linear(16, 1)
            s.register_buffer("sg", torch.tensor(np.asarray(sign), dtype=torch.float32))

        def forward(s, X):
            h = s.h(X[:, ns:ns + k])
            return (F.softplus(s.a(h)) * s.sg * X[:, :ns]).sum(1) + s.c(h).squeeze(1)

    class SET(nn.Module):
        def __init__(s):
            super().__init__(); s.e = nn.Parameter(torch.randn(ns, 8) * 0.1); s.i = nn.Linear(1 + 8 + k, 16)
            s.t = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.1, batch_first=True); s.o = nn.Linear(16, 1)

        def forward(s, X):
            n = len(X)
            tok = torch.cat([X[:, :ns, None], s.e[None].expand(n, -1, -1), X[:, None, ns:ns + k].expand(-1, ns, -1)], 2)
            return s.o(s.t(s.i(tok)).mean(1)).squeeze(1)

    return {"MLP": MLP, "RES": RES, "GATE": GATE, "SET": SET}[kind]()


def net_scores(kind, Xtr, ytr, Xte, ns, k):
    import torch, torch.nn.functional as F
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(4)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(np.asarray(ytr, np.float32))
    Xe = torch.tensor(Xte, dtype=torch.float32)
    n, d = Xt.shape
    lin0 = sign = None
    if kind == "RES":
        lr = LogisticRegression(C=C_LIN, max_iter=8000).fit(Xtr, ytr)
        lin0 = (lr.coef_[0], lr.intercept_[0])
    if kind == "GATE":
        sign = [1.0 if np.nan_to_num(spearmanr(Xtr[:, i], ytr)[0]) >= 0 else -1.0 for i in range(ns)]
    out, steps = np.zeros(len(Xte)), EPOCHS * math.ceil(n / BATCH)
    for sd in SEEDS:
        torch.manual_seed(sd)
        g = torch.Generator().manual_seed(sd)
        m = make_net(kind, d, ns, k, sign, lin0)
        if kind == "RES":
            opt = torch.optim.AdamW([{"params": m.lin.parameters(), "lr": 1e-3, "weight_decay": 0.0},
                                     {"params": m.b.parameters(), "lr": LR, "weight_decay": WD}])
        else:
            opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
        m.train()
        for _ in range(EPOCHS):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, BATCH):
                ix = perm[i:i + BATCH]
                loss = F.binary_cross_entropy_with_logits(m(Xt[ix]), yt[ix])
                if kind == "RES":
                    loss = loss + (m.lin.weight ** 2).sum() / (2 * C_LIN * n)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        m.eval()
        with torch.no_grad():
            out += np.concatenate([m(Xe[i:i + 8192]).numpy() for i in range(0, len(Xe), 8192)])
    assert np.isfinite(out).all(), f"{kind}: logit không hữu hạn"
    return out / len(SEEDS)


def b5():
    from sklearn.preprocessing import StandardScaler
    S = Scorer()
    ns_ = S.ns
    st = S.H7S

    def design(t):   # [luồng | điều kiện F1 (6) + điều kiện RFX (4) | tích luồng × điều kiện]; cùng thứ tự cột như FUSENET-01
        z = t[st].to_numpy(float)
        c = np.hstack([ns_["condition_matrix"](t), ns_["rfx_conditions"](t)])
        return np.hstack([z, c, (z[:, :, None] * c[:, None, :]).reshape(len(z), -1)]), c.shape[1]

    def make(kind):
        def fit(train):
            X, k = design(train)
            sc = StandardScaler().fit(X)
            Xtr, y = sc.transform(X), train["label"].to_numpy()
            return lambda t: net_scores(kind, Xtr, y, sc.transform(design(t)[0]), len(st), k)
        return fit

    cache = OUT / "b5_scores.npz"      # điểm OOF / dev của bốn mạng; chạy lại chỉ chấm, không học lại
    saved = dict(np.load(cache)) if cache.exists() else {}
    for kind in NETS:
        if f"{kind}_oof" in saved:
            S.scores[kind] = (saved[f"{kind}_oof"], saved[f"{kind}_dev"])
            continue
        S.scores[kind] = (ns_["cross_fit"](S.oof, make(kind)), ns_["full_fit"](S.oof, S.dev, make(kind)))
        saved |= {f"{kind}_oof": S.scores[kind][0], f"{kind}_dev": S.scores[kind][1]}
        OUT.mkdir(exist_ok=True)
        np.savez(cache, **saved)
        say(f"mạng {kind} xong")
    S.scores["AVG"] = tuple((S.scores["base"][i] / 2 + sum(S.scores[k][i] for k in NETS)) / (1 + len(NETS)) for i in range(2))
    res = {"check_base": S.check, "base": S.point("base"), "recipe": dict(SEEDS=SEEDS, EPOCHS=EPOCHS, BATCH=BATCH, LR=LR, WD=WD),
           "rule": {"AVG": S.contrast("AVG")}, "desc": {k: S.contrast(k) for k in NETS}}
    dump("b5", res)
    show(res["rule"] | res["desc"])


if __name__ == "__main__":
    {"b1": b1, "b2": b2, "b4": b4, "b5": b5, "b8": b8, "b9": b9}[sys.argv[1]]()
    say("xong")
