"""ATTENFIX-01: Δ_str trên cosine của đầu học, ước lượng chính thức (luật: README.md, ghi 12/12 trước khi tính).

    python Experiment/ATTENFIX-01/run.py      # máy, vài phút; cần output các nhánh ở E:/FLAG2027_r01_outputs
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "Experiment"
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

HEAD = {"L": "rfx", "A": "rfx", "C": "rfx", "I": "ca", "X": "f1"}
MAIN = {"rfx": "t3", "ca": "ca", "f1": "t3_deep"}
OLD = {"rfx": "logit", "ca": "ca", "f1": "t3_deep"}
OOF4 = [("v4_en", "ng"), ("v4_en", "g"), ("en_ext", "ng"), ("en_ext", "g")]
CUTS = (0.2, 0.3, 0.5, 1.0)


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    S = load_mod("ispa_score", EXP / "ISPA-FACTOR-01/score.py")
    S.ensure_root()
    ns = S.load_nb32()
    oof = ns["oof"]
    tr = oof[[c in OOF4 for c in zip(oof["cell"], oof["protocol"])]][["key", "cell", "protocol", "label"]]
    R = json.load(open(ROOT / "paper/p2_analysis/out/results.json", encoding="utf-8"))
    arms = R["arms"]
    CAT = load_mod("p2compute", ROOT / "paper/p2_analysis/compute.py").CATEGORY
    scan = {t for v in CAT.values() for t in v}

    def folder(tag, head):
        if tag in ("L00", "I00", "X00"):
            return ns["base_folders"][head]
        # như NESTARM-01: bỏ lượt chạy lại của EXTSF-01 (`-r01-sf-`, thêm hàng SF); số của bài dựng trên output gốc.
        # Trước 12/12 chiều dòng này thiếu → IF2 và L01 đọc nhầm lượt sf (decision_log D1b).
        hits = sorted(S.OUTPUTS.glob(f"*/abl_{tag}/streams_{head}_oof.csv"))
        hits = [h for h in hits if (h.parent / f"streams_{head}_dev.csv").exists()
                and "smoke" not in h.parent.parent.name and "-r01-sf-" not in h.parent.parent.name]
        return hits[-1].parent if hits else None

    memo = {}

    def m_oof4(tag, head, column):
        k = (tag, head, column)
        if k not in memo:
            d = folder(tag, head)
            memo[k] = None
            if d is not None:
                st = pd.read_csv(Path(d) / f"streams_{head}_oof.csv")
                if column in st.columns:
                    m = tr.merge(st[["key", column]], on="key", how="left")
                    assert len(m) == len(tr) and m[column].notna().all(), (tag, column, int(m[column].isna().sum()))
                    memo[k] = float(np.mean([estim.eer_w(g[column].to_numpy(), g["label"].to_numpy())
                                             for _, g in m.groupby(["cell", "protocol"])]))
        return memo[k]

    hl = pd.read_csv(EXP / "ABL-01/head_level.csv")
    rows = []
    for tag, a in sorted(arms.items()):
        head = HEAD.get(tag[0])
        ref = a["ref"]
        r = {"tag": tag, "ref": ref, "category": a["category"], "in_scan": tag in scan, "family":
             {"rfx": "LPCA", "ca": "ISPA", "f1": "T3"}.get(head), "system": a["OOF4"]["delta"]}
        if head is None:
            r["reason"] = "no head prefix"
        else:
            ma, mr = m_oof4(tag, head, MAIN[head]), m_oof4(ref, head, MAIN[head])
            if ma is None or mr is None:
                r["reason"] = f"no {MAIN[head]} stream file for {tag if ma is None else ref}"
            else:
                r["stream"] = ma - mr
            old = hl[(hl["tag"] == tag) & (hl["stream"] == OLD[head])]
            r["stream_old"] = float(old["dOOF4"].iloc[0]) if len(old) else np.nan
        rows.append(r)
        print(f"  {tag} ({time.time() - t0:.0f} s): {r.get('stream', r.get('reason'))}", flush=True)
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "stream_level.csv", index=False)

    def summary(D, col):
        D = D[np.isfinite(D[col])]
        out = {"n_points": int(len(D)), "rho": float(D[col].rank().corr(D["system"].rank()))}
        for c in CUTS:
            s = D[(D[col].abs() >= c)]
            rr = s["system"] / s[col]
            out[f"cut{c}"] = {"n": int(len(s)), "median_ratio": float(rr.median()),
                              "median_abs_ratio": float((s["system"].abs() / s[col].abs()).median()),
                              "n_flip": int((rr < 0).sum()), "members": sorted(s["tag"]),
                              "family": {f: {"n": int(len(g)), "median_ratio": float((g["system"] / g[col]).median())}
                                         for f, g in s.groupby("family")}}
        return out

    arms_only = P[P["in_scan"]]
    with_ctrl = P[P["in_scan"] | (P["category"] == "control")]
    res = {"scan_arms_with_stream": int(arms_only["stream"].notna().sum()), "scan_arms": len(scan),
           "missing": {t: P.set_index("tag").loc[t, "reason"] for t in sorted(scan) if
                       not np.isfinite(P.set_index("tag").loc[t].get("stream", np.nan))},
           "controls_with_stream": sorted(P[(P["category"] == "control") & P["stream"].notna()]["tag"]),
           "new_arms_only": summary(arms_only, "stream"),
           "new_rho_with_controls": summary(with_ctrl, "stream")["rho"],
           "old_def_arms_only": summary(arms_only, "stream_old"),
           "seconds": time.time() - t0}
    json.dump(res, open(OUT / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    n, o = res["new_arms_only"], res["old_def_arms_only"]
    lines = [f"nhánh quét có Δ_str: {res['scan_arms_with_stream']} / {res['scan_arms']}; thiếu: {res['missing']}",
             f"đối chứng có Δ_str: {res['controls_with_stream']}",
             f"ρ mới (chỉ nhánh) {n['rho']:.3f}; kèm đối chứng {res['new_rho_with_controls']:.3f}; cũ (logit, bậc thang) {o['rho']:.3f}"]
    for c in CUTS:
        a, b = n[f"cut{c}"], o[f"cut{c}"]
        lines.append(f"ngưỡng {c}: mới n {a['n']} trung vị {a['median_ratio']:.3f} |.| {a['median_abs_ratio']:.3f} đổi dấu "
                     f"{a['n_flip']} họ {{{', '.join(f'{f}: {v['n']} / {v['median_ratio']:.2f}' for f, v in a['family'].items())}}}"
                     f" | cũ n {b['n']} trung vị {b['median_ratio']:.3f}")
    (HERE / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
