"""Dựng notebook Kaggle CPU của FUSERCTL-01 (một notebook, họ bộ trộn đặt bằng biến FAMILY khi đẩy: --env 'FAMILY=J').

    python Experiment/FUSERCTL-01/build_nb.py   → Experiment/FUSERCTL-01/FLAG_P2R_fuserctl.ipynb

Đầu vào: <owner>/flag2027-p2review-p (bảng điểm) + <owner>/flag2027-p2fuserctl-p (mã + luồng 62 lượt).
Khuôn như Experiment/BOOT10K-01/build_nb.py: cell 1 ghim phiên bản, cell 2 chạy mã bằng tiến trình con `python -u`.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": "# FUSERCTL-01: bộ trộn đối chứng (họ J / G / A)\n\nLuật ghi trước "
     "ở Experiment/FUSERCTL-01/README.md trong repo FourFusion. Chỉ bảng điểm, không ảnh / giọng."},
    cell('print("[boot] FUSERCTL-01", flush=True)\n'
         'print("[cell] 1. tìm mã, ghim phiên bản", flush=True)\n'
         "import glob, os, subprocess, sys\n"
         'hits = sorted(glob.glob("/kaggle/input/**/fuserctl_run.py", recursive=True))\n'
         'assert hits, "thiếu gói flag2027-p2fuserctl-p"\n'
         "# mã mới nằm ở gói nhỏ flag2027-p2fuserctl-code-p (13/12); bản trong gói dữ liệu là bản cũ\n"
         'SCRIPT = ([h for h in hits if "p2fuserctl-code" in h] or hits)[0]\n'
         'print("mã:", SCRIPT, "| FAMILY =", os.environ.get("FAMILY"), "| SMOKE =", os.environ.get("SMOKE", "0"), flush=True)\n'
         'r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.7.2", "scipy==1.16.3",\n'
         '                    "numpy==2.3.5"], capture_output=True, text=True)\n'
         'print("pip:", r.returncode, r.stderr[-500:], flush=True)\n'
         'v = subprocess.run([sys.executable, "-c", "import sklearn, scipy, numpy, pandas; '
         'print(sklearn.__version__, scipy.__version__, numpy.__version__, pandas.__version__)"], capture_output=True, text=True)\n'
         'print("phiên bản:", v.stdout.strip(), v.stderr[-300:], flush=True)\n'
         '# sklearn khác 1.7.2 làm K1 lệch (13/12: notebook không mạng, sklearn 1.6.1, K1 = 0.17): dừng sớm, báo rõ\n'
         'assert v.stdout.startswith("1.7.2 1.16.3 2.3.5"), "cần --internet để pip ghim phiên bản"\n'),
    cell('print("[cell] 2. chạy fuserctl_run.py", flush=True)\n'
         'p = subprocess.Popen([sys.executable, "-u", SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,\n'
         '                     env=dict(os.environ), cwd="/kaggle/working")\n'
         "for line in p.stdout:\n"
         '    print(line, end="", flush=True)\n'
         "rc = p.wait()\n"
         'print("mã thoát:", rc, flush=True)\n'
         "assert rc == 0, rc\n"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "FLAG_P2R_fuserctl.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("đã dựng", out)
