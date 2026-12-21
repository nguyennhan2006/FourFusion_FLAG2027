"""Dựng hai notebook Kaggle CPU cho gói <owner>/flag2027-p2review-p (viết 08/12):

    python Experiment/BOOT10K-01/build_nb.py     → Experiment/BOOT10K-01/FLAG_P2R_boot10k.ipynb, Experiment/SUBC-01/FLAG_P2R_subc.ipynb

Mỗi notebook: cell 1 tìm mã trong gói, cell 2 chạy mã bằng tiến trình con `python -u` và đẩy từng dòng ra log.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def build(script, title, out, pack="flag2027-p2review-p"):
    cells = [
        md(f"# {title}\n\nChạy `{script}` của gói `{pack}` (bảng điểm, không ảnh / giọng). Luật ghi trước ở README.md "
           f"của thí nghiệm trong repo FourFusion. Mã in `[cell]` ở mỗi bước và tiến độ theo khối."),
        cell(f'print("[boot] {title}", flush=True)\n'
             'print("[cell] 1. tìm mã trong gói", flush=True)\n'
             "import glob, os, subprocess, sys\n"
             f'hits = sorted(glob.glob("/kaggle/input/**/{script}", recursive=True))\n'
             f'assert hits, "thiếu gói {pack}"\n'
             "SCRIPT = hits[0]\n"
             'print("mã:", SCRIPT, "| SMOKE =", os.environ.get("SMOKE", "0"), flush=True)\n'
             '# cùng phiên bản với máy đã dựng số của bài (kiểm nối dây học lại bộ trộn tới 1e-9)\n'
             'r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.7.2", "scipy==1.16.3",\n'
             '                    "numpy==2.3.5"], capture_output=True, text=True)\n'
             'print("pip:", r.returncode, r.stderr[-500:], flush=True)\n'
             'v = subprocess.run([sys.executable, "-c", "import sklearn, scipy, numpy, pandas; '
             'print(sklearn.__version__, scipy.__version__, numpy.__version__, pandas.__version__)"], capture_output=True, text=True)\n'
             'print("phiên bản:", v.stdout.strip(), v.stderr[-300:], flush=True)\n'),
        cell(f'print("[cell] 2. chạy {script}", flush=True)\n'
             'p = subprocess.Popen([sys.executable, "-u", SCRIPT], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,\n'
             '                     env=dict(os.environ), cwd="/kaggle/working")\n'
             "for line in p.stdout:\n"
             '    print(line, end="", flush=True)\n'
             "rc = p.wait()\n"
             'print("mã thoát:", rc, flush=True)\n'
             'assert rc == 0, rc\n'),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("đã dựng", out)


build("boot10k_run.py", "BOOT10K-01: 10 000 lần rút bootstrap", ROOT / "Experiment/BOOT10K-01/FLAG_P2R_boot10k.ipynb")
build("subc_run.py", "SUBC-01: tham số C của bộ trộn trong trò chơi tập con", ROOT / "Experiment/SUBC-01/FLAG_P2R_subc.ipynb")
# REVSTAT-01 (11/12): mã nằm trong gói flag2027-p2revstat-p, đọc thêm gói flag2027-p2review-p
build("revstat_run.py", "REVSTAT-01: BCa, tương tác Shapley, bộ trộn lồng, thước đo vận hành",
      ROOT / "Experiment/REVSTAT-01/FLAG_P2R_revstat.ipynb", pack="flag2027-p2revstat-p")
