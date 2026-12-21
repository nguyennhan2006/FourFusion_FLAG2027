# %% [markdown]
# # 57. EXTV3-01: chấm H7s trên MAV-Celeb v3 (và kiểm nối dây trên SpeakingFaces)
#
# Notebook này chạy đúng `Experiment/EXTV3-01/score.py` và `game.py` (luật README §6–§8) trên Kaggle CPU, vì máy đang quá tải. Mã và các file kết quả cũ mà mã đọc nằm trong dataset `flag2027-r01-v3score-p` (dựng bằng `Experiment/EXTV3-01/make_kit.py`, giữ bố cục repo); các relay (`feats`, `streams`, `abl`, `hindi`, `sffeats`, `v3feats`) và output chín nhánh đầu v3 gắn thẳng vào notebook.
#
# Biến `MODE` chọn việc. `MODE=sf`: chấm lại SpeakingFaces bằng EER chính thức, 1 000 lần rút, seed 0; kết quả phải trùng `EERPIN-01/out/extsf_official/score.json` và trò chơi phải trùng `SFSUB-01/out/report.json` (kiểm nối dây của bộ chấm mới). `MODE=v3`: chấm v3, 10 000 lần rút người mặt, seed 1, rồi trò chơi 128 tập con. Không học gì trên v3; bộ trộn vẫn học trên ô tiếng Anh OOF. `SMOKE=1`: 20 lần rút, bỏ kiểm nối dây.

# %% [markdown]
# ## Cell 1. Chép bộ chấm
#
# Chép bộ chấm sang thư mục ghi được (mã ghi kết quả cạnh nó) và in danh sách đầu vào đã gắn.

# %%
print("[cell] 1. chép bộ chấm", flush=True)
print("[boot] 57: EXTV3-01 chấm", flush=True)

import os, sys, json, shutil, subprocess, time
from pathlib import Path

T0 = time.time()
# bộ trộn học LogisticRegression: ghim scikit-learn đúng bản ở máy đã chấm EERPIN-01 / SFSUB-01 (1.7.2); cần đẩy kèm --internet
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "scikit-learn==1.7.2"], check=True)
VERS = subprocess.run([sys.executable, "-c", "import sklearn, numpy, pandas, scipy; print(sklearn.__version__, numpy.__version__, pandas.__version__, scipy.__version__)"],
                      capture_output=True, text=True, check=True).stdout.split()
print("phiên bản sklearn / numpy / pandas / scipy:", VERS, flush=True)
assert VERS[0] == "1.7.2", VERS
MODE = os.environ.get("MODE", "v3")
SMOKE = os.environ.get("SMOKE", "0") == "1"
IN, WORK = Path("/kaggle/input"), Path("/kaggle/working")
kit_src = next(p.parents[3] for d in (2, 3, 4, 5, 6) for p in IN.glob("/".join(["*"] * d) + "/Experiment/EXTV3-01/score.py"))
KIT = Path("/tmp/kit")          # ngoài output: lượt lỗi không kéo bộ chấm vào output
if not KIT.exists():
    shutil.copytree(kit_src, KIT)
print("bộ chấm:", kit_src, "→", KIT, flush=True)
for p in sorted(IN.glob("*")) + sorted(IN.glob("*/*")):
    if p.is_dir():
        print("  gắn:", p, flush=True)

# %% [markdown]
# ## Cell 2. Chấm
#
# Chạy `score.py` (thêm `--sf` khi `MODE=sf`) trong tiến trình con, đẩy từng dòng ra log. Ra `out/<mode>/score.json`, `score_report.txt`, `score_systems.parquet`.

# %%
print("[cell] 2. score.py", flush=True)
env = dict(os.environ, EXTV3_KAGGLE="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
env.pop("SMOKE", None)          # SMOKE của notebook 32 thu nhỏ GROUPS / lưới C; ở đây smoke chỉ là ít lần rút
if SMOKE:
    env["EXTV3_NBOOT"] = "20"
if MODE == "sf":
    env["EXTV3_WIRE_TOL"] = "0.05"   # khác máy với EERPIN-01: dung sai theo EER (README §5)


def run(script, *args):
    cmd = [sys.executable, "-u", str(KIT / "repo/Experiment/EXTV3-01" / script), *args]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    assert p.wait() == 0, f"{script} lỗi ({p.returncode})"
    print(f"  {script} xong ({(time.time() - T0) / 60:.1f} phút)", flush=True)


run("score.py", *(["--sf"] if MODE == "sf" else []))

# %% [markdown]
# ## Cell 3. Trò chơi 128 tập con
#
# Như SFSUB-01, trên thước đo chính của chế độ (M_SF hoặc M_V3), cùng bộ rút với Cell 2. Ra `out/<mode>/game/report.json`.

# %%
print("[cell] 3. game.py", flush=True)
run("game.py", *(["--sf"] if MODE == "sf" else []))

# %% [markdown]
# ## Cell 4. Tóm tắt
#
# In báo cáo và dọn bộ chấm khỏi output (chỉ giữ `out/`).

# %%
print("[cell] 4. tóm tắt", flush=True)
out = WORK / "out" / ("wiring_sf" if MODE == "sf" else "v3")
for f in (out / "score_report.txt", out / "game/report.txt", out / "wiring.json"):
    if f.exists():
        print(f"==== {f.relative_to(WORK)}\n{f.read_text(encoding='utf-8')}", flush=True)
shutil.rmtree(KIT)
shutil.rmtree("/tmp/score_root", ignore_errors=True)
print(f"xong ({(time.time() - T0) / 60:.1f} phút)", flush=True)
