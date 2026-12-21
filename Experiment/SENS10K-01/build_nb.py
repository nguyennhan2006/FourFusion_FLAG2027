"""Dựng notebook Kaggle CPU của SENS10K-01 (khuôn BOOT10K-01/build_nb.py):

    python Experiment/SENS10K-01/build_nb.py     → Experiment/SENS10K-01/FLAG_P2R_sens10k.ipynb

Đọc hai gói: <owner>/flag2027-sens10k-p (mã sens10k_run.py + cột thêm) và <owner>/flag2027-p2review-p.
Tham số của lượt lấy từ biến môi trường SENS_ARGS (kapi.py push --smoke / --env), mặc định "--nboot 10000 --seed 1".
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


title = "SENS10K-01: sáu phân tích độ nhạy của P2 ở 10 000 lần rút"
cells = [
    {"cell_type": "markdown", "metadata": {}, "source":
     f"# {title}\n\nChạy `sens10k_run.py` của gói `flag2027-sens10k-p` (bảng điểm, không ảnh / giọng), đọc thêm gói "
     "`flag2027-p2review-p`. Luật ghi trước: `Experiment/SENS10K-01/README.md` trong repo FourFusion."},
    cell(f'print("[boot] {title}", flush=True)\n'
         'print("[cell] 1. tìm mã trong gói, ghim phiên bản", flush=True)\n'
         "import glob, os, shlex, subprocess, sys\n"
         'hits = sorted(glob.glob("/kaggle/input/**/sens10k_run.py", recursive=True))\n'
         'assert hits, "thiếu gói flag2027-sens10k-p"\n'
         "SCRIPT = hits[0]\n"
         'ARGS = shlex.split(os.environ.get("SENS_ARGS", "--nboot 10000 --seed 1"))\n'
         'print("mã:", SCRIPT, "| tham số:", ARGS, flush=True)\n'
         'r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.7.2", "scipy==1.16.3",\n'
         '                    "numpy==2.3.5"], capture_output=True, text=True)\n'
         'print("pip:", r.returncode, r.stderr[-500:], flush=True)\n'
         'v = subprocess.run([sys.executable, "-c", "import sklearn, scipy, numpy, pandas; '
         'print(sklearn.__version__, scipy.__version__, numpy.__version__, pandas.__version__)"], capture_output=True, text=True)\n'
         'print("phiên bản:", v.stdout.strip(), v.stderr[-300:], flush=True)\n'
         'assert v.stdout.startswith("1.7.2 1.16.3 2.3.5"), "sai phiên bản (notebook thiếu --internet?)"\n'),
    cell('print("[cell] 2. chạy sens10k_run.py", flush=True)\n'
         'p = subprocess.Popen([sys.executable, "-u", SCRIPT] + ARGS, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,\n'
         '                     env=dict(os.environ), cwd="/kaggle/working")\n'
         "for line in p.stdout:\n"
         '    print(line, end="", flush=True)\n'
         "rc = p.wait()\n"
         'print("mã thoát:", rc, flush=True)\n'
         "assert rc == 0, rc\n"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "FLAG_P2R_sens10k.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("đã dựng", out)
