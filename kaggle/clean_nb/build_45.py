r"""Dựng nguồn notebook 45 (MORPHSTRATA-01) từ src/43_morphctl.py: đổi dòng [boot] và thư mục output, chèn cell 6c
(src/_45_strata.py) trước cell 7 và ghi kết quả của 6c vào morph_results.json. Rồi chạy `python kaggle/clean_nb/make_nb.py 45_`.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
s = (SRC / "43_morphctl.py").read_text(encoding="utf-8")
add = (SRC / "_45_strata.py").read_text(encoding="utf-8")
old_boot = 'print("[boot] 43: MORPHCTL-01, hình dạng mặt và giọng sau khi bỏ nguồn và tuổi", flush=True)'
assert old_boot in s and 'OUT = WORK / "morphctl_out"' in s
s = s.replace(old_boot, 'print("[boot] 45: MORPHSTRATA-01, vì sao tầng nữ VoxCeleb2 có liên hệ hình dạng–giọng thấp", flush=True)')
s = s.replace('OUT = WORK / "morphctl_out"', 'OUT = WORK / "morphstrata_out"')
c7 = "# %% [markdown]\n# ## Cell 7."
assert s.count(c7) == 1
s = s.replace(c7, add + c7)
assert s.count('"ctl": RES43, ') == 1
s = s.replace('"ctl": RES43, ', '"ctl": RES43, "strata": R45, ')
(SRC / "45_morphstrata.py").write_text(s, encoding="utf-8")
print("đã ghi", SRC / "45_morphstrata.py", len(s.splitlines()), "dòng")
