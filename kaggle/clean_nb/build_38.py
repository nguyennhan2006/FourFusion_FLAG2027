r"""Dựng nguồn notebook 38 (chấm CLOOB-01 ở mức hệ) từ notebook 32 (chấm ANINFO-01).

Cell 1–2 giữ nguyên; cell 3 đổi nhánh (C10, C11, C12 so với L00; bản lặp C1x-r nếu có, so với L01) và luật kết luận
theo `Experiment/CLOOB-01/README.md` §4; cell 4 đổi tên file. Rồi chạy `python kaggle/clean_nb/make_nb.py 38_`.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
s = (SRC / "32_aninfo.py").read_text(encoding="utf-8")


def sub(old, new):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new)


head_end = s.index("# %% [markdown]", 10)
s = '''# %% [markdown]
# # 38. CLOOB-01: InfoLOOB và truy xuất Hopfield trong LPCA, chấm ở mức hệ
#
# Notebook này chấm các nhánh của CLOOB-01 (`Experiment/CLOOB-01/README.md`, luật ghi trước 28/11 16:10). Mỗi nhánh là một lượt chạy lại notebook 20 với `LOSS` = `infoloob` (C10), `cloob` (C11) hoặc `nce+cloob` (C12), seed 1, 2, 3. Đối chứng: L00 của ABL-01 (cùng seed); sàn seed lấy từ L01 − L00.
#
# Cell 1 và 2 chép nguyên từ notebook 31 / 32 (chuẩn bị, bộ trộn, học chéo theo fold, EER, bootstrap ghép cặp theo người mặt). Cell 3 chấm các nhánh theo luật đọc đã ghi. Cell 4 lưu kết quả.
#
# Cần gắn: `flag2027-1354-traindev-p`, relay `feats`, dataset `flag2027-r01-hindi-p`, relay `streams`, relay `abl` (L00, L01, I00, X00 của ABL-01) và output của các lượt `flag-2027-cloob01-c*`. CPU, khoảng 15–30 phút.

''' + s[head_end:]
sub('print("[boot] 32: ANINFO-01 ở mức hệ", flush=True)', 'print("[boot] 38: CLOOB-01 ở mức hệ", flush=True)')
sub('Path("out_32")', 'Path("out_38")')
i, j = s.index("# ## Cell 3. Các nhánh ANINFO-01 ở mức hệ"), s.index("# %%\nprint(\"[cell] 3.")
s = s[:i] + '''# ## Cell 3. Các nhánh CLOOB-01 ở mức hệ
#
# Nhánh C10, C11, C12 so với đối chứng L00 (cùng seed 1, 2, 3); bản lặp C1xR (nếu có) so với L01 (seed 4, 5, 6). Hiệu Δ = EER(nhánh) − EER(đối chứng): âm nghĩa là nhánh tốt hơn. Sàn seed s = |OOF4 H7(L01) − OOF4 H7(L00)|.
#
# Nhãn (luật ghi trước): "có lợi" khi CI 95 % nằm trọn dưới 0 và |Δ| > 2s; "có hại" khi CI nằm trọn trên 0 và |Δ| > 2s; "không khác" khi CI nằm trong ±0.3; còn lại "chưa kết luận". ĐẠT khi một nhánh "có lợi" và bản lặp của nó − L01 ≤ −s.

''' + s[j:]
sub('print("[cell] 3. các nhánh ANINFO-01 ở mức hệ", flush=True)', 'print("[cell] 3. các nhánh CLOOB-01 ở mức hệ", flush=True)')
sub('CONTROL_OF = {"A10": "L00", "A11": "L00", "A12": "L01"}',
    'CONTROL_OF = {"C10": "L00", "C11": "L00", "C12": "L00", "C10R": "L01", "C11R": "L01", "C12R": "L01"}')
sub('present = [t for t in ("A10", "A11", "A12") if head_folder("rfx", t) is not None]',
    'present = [t for t in CONTROL_OF if head_folder("rfx", t) is not None]')
sub('''    o3, d3 = tables_for(tag, swap_cos=True)
    cos7 = system(o3, d3, ALL_STREAMS)["H7"]
    r["D2_cos_minus_learned"] = paired(cos7[0], built[tag]["H7"][0], cos7[1], built[tag]["H7"][1])''',
    '''    r["D2_cos_minus_learned"] = None              # CLOOB chấm bằng cos của hai lớp chiếu: không có tương đồng học riêng''')
sub('''f" | ΔVAL4 H7 {r['H7']['VAL4']['delta']:+.3f} | D2 {r['D2_cos_minus_learned']['OOF4']['delta']:+.3f}"
          f" | λ số chiều hiệu dụng {[round(x['eff_dim'], 1) for x in (r['D1_lambda'] or [])]}", flush=True)''',
    '''f" | ΔVAL4 H7 {r['H7']['VAL4']['delta']:+.3f}", flush=True)''')
i, j = s.index('a10, a12 = results["arms"].get("A10")'), s.index('print("KẾT LUẬN theo luật ghi trước:"')
s = s[:i] + '''good = [t for t in ("C10", "C11", "C12") if results["arms"].get(t, {}).get("label_H7_OOF4") == "có lợi"]
best = min(good, key=lambda t: results["arms"][t]["H7"]["OOF4"]["delta"]) if good else None
rep = results["arms"].get(f"{best}R") if best else None
if best is None:
    results["verdict"] = "KHÔNG ĐẠT" if all(t in results["arms"] for t in ("C10", "C11", "C12")) else "thiếu nhánh"
elif rep is None:
    results["verdict"] = f"{best} có lợi: cần bản lặp {best}R (seed 4, 5, 6) trước khi kết luận"
else:
    results["verdict"] = "ĐẠT" if rep["H7"]["OOF4"]["delta"] <= -floor else "KHÔNG ĐẠT"
''' + s[j:]
sub('print("KẾT LUẬN theo luật ghi trước:", results["verdict"], results.get("note_A11", ""), flush=True)',
    'print("KẾT LUẬN theo luật ghi trước:", results["verdict"], flush=True)')
sub('OUT / "aninfo_summary.csv"', 'OUT / "cloob_summary.csv"')
s = s.replace('OUT / "results_aninfo.json"', 'OUT / "results_cloob.json"')
assert "A10" not in s.split("# ## Cell 3", 1)[1], "còn A10 trong cell 3"
(SRC / "38_cloob_score.py").write_text(s, encoding="utf-8")
print("đã ghi", SRC / "38_cloob_score.py", len(s.splitlines()), "dòng")
