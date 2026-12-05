r"""Dựng nguồn notebook 35 (SESSION-01) và 36 (MORPHPLS-01).

Phần đầu (cell 1–2: cấu hình, bảng mục, cặp thử, công cụ) chép nguyên từ src/34_atlas_kiem_mo.py để chia học / giữ ra
người phụ và PCA trùng notebook 34. Sau đó ghép cell nạp khối chung (src/_35_36_load.py) và phần riêng
(src/_35_tail.py, src/_36_tail.py). Rồi chạy `python kaggle/clean_nb/make_nb.py 35_` và `... 36_`.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
head = (SRC / "34_atlas_kiem_mo.py").read_text(encoding="utf-8")
start = head.index("# %% [markdown]\n# ## Cell 1.")
stop = head.index("# %% [markdown]\n# ## Cell 3.")
body = head[start:stop]
load = (SRC / "_35_36_load.py").read_text(encoding="utf-8")
for num, name, title, boot, out in (
        ("35", "35_session", "_35_tail.py", "35: SESSION-01, khớp mặt–giọng là người hay phiên", "session_out"),
        ("36", "36_morphpls", "_36_tail.py", "36: MORPHPLS-01, hình dạng mặt (landmark) và giọng", "morph_out")):
    tail = (SRC / title).read_text(encoding="utf-8")
    intro, tail = tail.split("# %% [markdown]\n# ## Cell 4.", 1)
    b = body.replace('print("[boot] 34: FEATATLAS-02, kiểm các câu hỏi còn mở của bản đồ encoder", flush=True)',
                     f'print("[boot] {boot}", flush=True)')
    b = b.replace('OUT = WORK / "atlas2_out"', f'OUT = WORK / "{out}"')
    assert f"[boot] {num}" in b and out in b
    ld = load if num == "35" else load.replace("LOAD_FACE, LOAD_VOICE = LPCA_FACE, LPCA_VOICE",
                                                  'LOAD_FACE, LOAD_VOICE = ["clip"], ["sam", "ecapa_btc"]      # notebook 36 chỉ cần ba khối')
    assert num == "35" or '["clip"]' in ld
    text = intro + b + ld + "# %% [markdown]\n# ## Cell 4." + tail
    (SRC / f"{name}.py").write_text(text, encoding="utf-8")
    print("đã ghi", SRC / f"{name}.py", len(text.splitlines()), "dòng")
