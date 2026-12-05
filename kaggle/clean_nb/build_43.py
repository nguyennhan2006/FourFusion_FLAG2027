r"""Dựng nguồn notebook 43 (MORPHCTL-01) từ src/36_morphpls.py: đổi dòng [boot] và thư mục output, chèn cell 6b
(src/_43_ctl.py) trước cell 7 và ghi kết quả của 6b vào morph_results.json. Rồi chạy `python kaggle/clean_nb/make_nb.py 43_`.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
s = (SRC / "36_morphpls.py").read_text(encoding="utf-8")
ctl = (SRC / "_43_ctl.py").read_text(encoding="utf-8")
old_boot = 'print("[boot] 36: MORPHPLS-01, hình dạng mặt (landmark) và giọng", flush=True)'
assert old_boot in s and 'OUT = WORK / "morph_out"' in s
s = s.replace(old_boot, 'print("[boot] 43: MORPHCTL-01, hình dạng mặt và giọng sau khi bỏ nguồn và tuổi", flush=True)')
s = s.replace('OUT = WORK / "morph_out"', 'OUT = WORK / "morphctl_out"')
c7 = "# %% [markdown]\n# ## Cell 7."
assert s.count(c7) == 1
s = s.replace(c7, ctl + c7)
assert s.count("**RES36, ") == 1
s = s.replace("**RES36, ", "**RES36, \"ctl\": RES43, ")
(SRC / "43_morphctl.py").write_text(s, encoding="utf-8")
print("đã ghi", SRC / "43_morphctl.py", len(s.splitlines()), "dòng")
