r"""Dựng nguồn notebook 44 (ARCHDIV-02; như build_42.py) từ notebook 34, như build_37.py.

Lấy cell 1, 2, 4 và phần đầu cell 6 (bộ khớp tuyến tính, tới trước lưới thầy; cho KEEP_A, fiA, viA, pidA, delta_ci) của
src/34_atlas_kiem_mo.py; thay cell 3 (trích SpeechBrain) bằng cell chỉ nạp torch; ghép phần riêng src/_44_tail.py.
Rồi chạy `python kaggle/clean_nb/make_nb.py 44_`.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
s = (SRC / "34_atlas_kiem_mo.py").read_text(encoding="utf-8")


def part(a, b):
    i, j = s.index(a), s.index(b)
    return s[i:j]


M = "# %% [markdown]\n# ## Cell "
c12 = part(M + "1.", M + "3.")
c4 = part(M + "4.", M + "5.")
c6 = part(M + "6.", "TEACH_F = ").replace("# ## Cell 6.", "# ## Cell 5.")
c6 = c6.replace('print("[cell] 6. bộ khớp tuyến tính, chế độ A", flush=True)', 'print("[cell] 5. bộ khớp tuyến tính, chế độ A", flush=True)')
c12 = c12.replace('print("[boot] 34: FEATATLAS-02, kiểm các câu hỏi còn mở của bản đồ encoder", flush=True)',
                  'print("[boot] 44: ARCHDIV-02, hai đầu trên một thân chung, đầu B kiểu CA", flush=True)')
c12 = c12.replace('OUT = WORK / "atlas2_out"', 'OUT = WORK / "archdiv2_out"')
c12 = c12.replace('SB_NAMES = ["ecapa_sb192", "ecapa_sb6144"]', 'SB_NAMES = []                       # notebook 44 không trích SpeechBrain')
assert "[boot] 44" in c12 and "archdiv2_out" in c12 and "SB_NAMES = []" in c12 and "[cell] 5." in c6
c3 = '''# %% [markdown]
# ## Cell 3. Thư viện học sâu
#
# Chỉ nạp torch và chọn thiết bị; notebook này không trích đặc trưng mới.

# %%
print("[cell] 3. thư viện học sâu", flush=True)
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("thiết bị:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

'''
tail = (SRC / "_44_tail.py").read_text(encoding="utf-8")
intro, rest = tail.split(M + "6.", 1)
text = intro + c12 + c3 + c4 + c6 + "\n\n" + M + "6." + rest
(SRC / "44_archdiv2.py").write_text(text, encoding="utf-8")
print("đã ghi", SRC / "44_archdiv2.py", len(text.splitlines()), "dòng")
