r"""Dựng nguồn notebook 47 (ATTEN-01) từ src/43_morphctl.py: đổi dòng [boot] và thư mục output, giữ hệ số tăng trưởng và
PCA của cell 5 (BETA47, PCA47), chèn cell 6c (src/_47_atten.py) và bỏ cell 7 trở đi (không cần cho ATTEN-01).
Rồi chạy `python kaggle/clean_nb/make_nb.py 47_`.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
s = (SRC / "43_morphctl.py").read_text(encoding="utf-8")
cell = (SRC / "_47_atten.py").read_text(encoding="utf-8")


def swap(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


swap('print("[boot] 43: MORPHCTL-01, hình dạng mặt và giọng sau khi bỏ nguồn và tuổi", flush=True)',
     'print("[boot] 47: ATTEN-01, độ tin cậy một lần quan sát và chuỗi dự đoán EER", flush=True)')
swap('OUT = WORK / "morphctl_out"', 'OUT = WORK / "atten_out"')
swap('TR, HE = table("hoc"), table("do")\n', 'BETA47, PCA47 = {}, {}\nTR, HE = table("hoc"), table("do")\n')
swap('    beta = np.linalg.lstsq(A, TR["shape"][mt], rcond=None)[0]\n',
     '    beta = np.linalg.lstsq(A, TR["shape"][mt], rcond=None)[0]\n    BETA47[g] = beta\n')
swap('    pca = PCA(n_components=min(k, len(TR[name]) - 1), random_state=0).fit(TR[name])\n',
     '    pca = PCA(n_components=min(k, len(TR[name]) - 1), random_state=0).fit(TR[name])\n    PCA47[name] = pca\n')
c7 = "# %% [markdown]\n# ## Cell 7."
assert s.count(c7) == 1
s = s[:s.index(c7)] + cell
(SRC / "47_atten.py").write_text(s, encoding="utf-8")
print("đã ghi", SRC / "47_atten.py", len(s.splitlines()), "dòng")
