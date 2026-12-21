"""FUSERABL-01: ablation thiết kế bộ trộn của H7s (luật: README.md, ghi 02/12 trước khi chạy).

    python Experiment/FUSERABL-01/run.py      # máy, vài phút → out/report.json
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
SUB = ROOT / "Experiment/SUBSET-01"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

spec = importlib.util.spec_from_file_location("subset01", SUB / "run.py")
S01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S01)
METHOD = S01.METHOD

GENDER = ("pf", "pv", "|pf-pv|")
AGE = ("agef", "agev", "|agef-agev|")
ARMS = {  # mã: (mô tả, tham số system())
    "F1": ("I: no stream x condition products", dict(f1_mode="main")),
    "F2": ("I: no conditions", dict(f1_mode="none")),
    "F3": ("P: no conditions / products (NG)", dict(products=False)),
    "F4": ("no conditions in either logit", dict(f1_mode="none", products=False)),
    "F5": ("one LPCA logit for both protocols", dict(pooled=True)),
    "F6": ("I: no gender conditions", dict(drop=GENDER)),
    "F7": ("I: no age conditions", dict(drop=AGE)),
}
DESC = {f"w{w}": (f"LPCA logit weight {w}", dict(w=w)) for w in (0.3, 0.4, 0.6, 0.7)}
DESC |= {f"C{c}": (f"regularisation C = {c}", dict(C=c)) for c in (0.1, 10.0)}
DESC["oracle"] = ("true gender instead of estimated (diagnostic)", dict(oracle=True))
NG = ["ng/v4_en", "ng/en_ext"]
G = ["g/v4_en", "g/en_ext"]


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ns = S01.load_ns()
    oof, dev, boot_oof, boot_dev = ns["oof"], ns["dev"], ns["boot_oof"], ns["boot_dev"]
    GROUPS, ALL, system = ns["GROUPS"], ns["ALL_STREAMS"], ns["system"]
    H7S = [s for s in ALL if s not in GROUPS["ImageBind"]]
    print(f"nạp xong ({time.time() - t0:.0f} s); H7s = {H7S}", flush=True)

    scores = {"base": system(oof, dev, H7S)["H7"]}
    O = pd.read_parquet(SUB / "out/subsets_oof.parquet")
    D = pd.read_parquet(SUB / "out/subsets_dev.parquet")
    chk = max(float(np.abs(scores["base"][0] - O["S1111111"].to_numpy()).max()),
              float(np.abs(scores["base"][1] - D["S1111111"].to_numpy()).max()))
    print(f"kiểm gốc với SUBSET-01: {chk:.2e}", flush=True)
    assert chk <= 1e-9, chk
    for k, (_, kw) in (ARMS | DESC).items():
        scores[k] = system(oof, dev, H7S, **kw)["H7"]
        print(f"  {k} xong ({time.time() - t0:.0f} s)", flush=True)
    # 11/12: lưu điểm cho REVSTAT-01 (10 000 lần rút trên Kaggle); chỉ ghi file, không đổi phép tính
    for part, tab in ((0, oof), (1, dev)):
        pd.DataFrame({"key": tab["key"].to_numpy(), **{f"fuser:{k}": scores[k][part] for k in scores}}).to_parquet(
            OUT / f"fuser_scores_{'oof' if part == 0 else 'dev'}.parquet", index=False)

    memo = {}

    def st(k):
        if k not in memo:
            o, d = scores[k]
            po = estim.boot_eers(boot_oof, o, METHOD, unit=True).iloc[0]
            bo = estim.boot_eers(boot_oof, o, METHOD)
            for df in (bo,):
                df["OOF4_ng"] = df[NG].mean(axis=1)
                df["OOF4_g"] = df[G].mean(axis=1)
            po = po.copy()
            po["OOF4_ng"] = po[NG].mean()
            po["OOF4_g"] = po[G].mean()
            memo[k] = dict(po=po, bo=bo, pd=estim.boot_eers(boot_dev, d, METHOD, unit=True).iloc[0],
                           bd=estim.boot_eers(boot_dev, d, METHOD))
        return memo[k]

    def contrast(a, r="base"):
        A, R = st(a), st(r)
        out = {}
        for part, meas in (("o", ("OOF4", "M_MAV", "OOF4_ng", "OOF4_g")), ("d", ("VAL4",))):
            for m in meas:
                out[m] = estim.summarize(A[f"p{part}"][m] - R[f"p{part}"][m],
                                         (A[f"b{part}"][m] - R[f"b{part}"][m]).to_numpy())
        return out

    B = st("base")
    res = {"method": METHOD, "check_base": chk,
           "base": {m: float(B["po"][m]) for m in ("OOF4", "M_MAV", "OOF4_ng", "OOF4_g")} | {"VAL4": float(B["pd"]["VAL4"])},
           "arms": {}, "desc": {}}
    for k, (lab, kw) in ARMS.items():
        res["arms"][k] = {"label": lab, "kwargs": {a: list(b) if isinstance(b, tuple) else b for a, b in kw.items()},
                          **contrast(k)}
    for k, (lab, kw) in DESC.items():
        res["desc"][k] = {"label": lab, **contrast(k)}

    v = lambda k, m: res["arms"][k][m]["verdict"]
    vv = lambda k: [v(k, m) for m in ("OOF4", "M_MAV")]
    res["read"] = {
        "conditions": ("condition-aware fusion is needed" if "harm" in vv("F4") and "help" not in vv("F4")
                       else f"not established {vv('F4')}"),
        "products": ("products are needed" if "harm" in vv("F1") else
                     "products are not needed given the conditions" if vv("F1") == ["equiv", "equiv"]
                     else f"inconclusive {vv('F1')}"),
        "protocol_split": ("the protocol-specific LPCA logit is needed" if "harm" in vv("F5") else
                           "not needed" if vv("F5") == ["equiv", "equiv"] else f"inconclusive {vv('F5')}"),
    }
    res["seconds"] = time.time() - t0
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    f = lambda x: f"{x['delta']:+.2f} {x['ci95']} {x['verdict']}"
    print(f"gốc: {res['base']}")
    for part in ("arms", "desc"):
        for k, x in res[part].items():
            print(f"{k:6s} {x['label']:44s} OOF4 {f(x['OOF4'])} | MAV {f(x['M_MAV'])} | VAL4 {f(x['VAL4'])} | "
                  f"ng {x['OOF4_ng']['delta']:+.2f} g {x['OOF4_g']['delta']:+.2f}")
    print("đọc:", res["read"])
    print(f"xong ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
