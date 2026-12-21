"""EERPIN-01, phần EXTSF-01: chấm lại SpeakingFaces bằng ước lượng EER chính thức (README §5: mọi bảng của bài một ước lượng).

    python Experiment/EERPIN-01/extsf_official.py     # máy, vài phút; cần ổ E: (output SF, relay)

Chạy nguyên Experiment/EXTSF-01/score.py (cùng bộ rút, cùng luật), chỉ thay hàm EER bằng estim.eer_w(method="official")
và ghi sang Experiment/EERPIN-01/out/extsf_official/ (không đụng output gốc của EXTSF-01).
"""
import importlib.util, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEW = HERE / "out/extsf_official"
sys.path.insert(0, str(ROOT / "paper/p2_analysis"))
import estim  # noqa: E402

spec = importlib.util.spec_from_file_location("extsf_score", ROOT / "Experiment/EXTSF-01/score.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
NL, IS = X.NL, X.IS
NEW.mkdir(parents=True, exist_ok=True)
X.OUT = NL.OUT = IS.OUT = NEW


def eer_single(s, y, w):
    return float(estim.eer_w(s, y, np.atleast_2d(np.asarray(w, float)), "official")[0])


def make_measure(S, B):
    memo = {}

    def cell(col, c, p):
        k = (col, c, p)
        if k not in memo:
            b = B[(c, p)]
            s = S[col].to_numpy(float)[b["m"]]
            memo[k] = dict(point=estim.eer_w(s, b["y"], None, "official"),
                           clean=estim.eer_w(s[b["clean"]], b["y"][b["clean"]], None, "official"),
                           face=estim.eer_w(s, b["y"], b["face"], "official"),
                           dyad=estim.eer_w(s, b["y"], b["dyad"], "official"))
        return memo[k]

    def measure(col, mname):
        parts = [cell(col, c, p) for c, p in IS.MEASURES[mname]]
        return {k: np.mean([x[k] for x in parts], axis=0) for k in ("point", "clean", "face", "dyad")}
    return measure


IS.eer_w = eer_single
NL.make_measure = make_measure

if __name__ == "__main__":
    X.main()
