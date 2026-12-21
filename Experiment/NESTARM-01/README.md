# NESTARM-01: lồng hoàn toàn cho các so sánh công thức then chốt (Q1–Q4, Q4′ và bốn nhánh còn mức mất sau BH)

Ghi trước khi chạy, 08/12/2026. Kế hoạch chung: docs/PLAN_REVIEW_P2_2026-12-08.md.

## 1. Câu hỏi

Hiệu hệ của mỗi nhánh công thức Δ_sys(a) = M(s^a) − M(s) dùng bộ trộn học chéo: bộ trộn của fold k học trên điểm OOF mà mô hình
nền đã học trên người fold k. NESTSTACK-01 mới lồng hệ đối chứng. Bản review: các kết luận chính về công thức (Q1–Q4) và các nhánh
mang câu "chỉ dữ liệu còn giữ mức mất sau BH" chưa được kiểm dưới lồng hoàn toàn. Câu hỏi: lồng hoàn toàn thì nhãn của các so sánh
này có đổi không?

## 2. Nhánh lồng

Mỗi nhánh gốc chạy lại với khoá `NEST_OUTER = k`, k = 1..5 (cấu hình nhánh gốc giữ nguyên, chỉ thêm khoá), như NESTSTACK-01:
người có nhãn của fold k không vào phần học nào; bốn fold còn lại làm fold trong, mỗi fold trong được chấm bằng mô hình học trên ba
fold kia; không học mô hình cuối.

| Nhánh gốc | Notebook | Vai trò | Đối chứng lồng |
|---|---|---|---|
| IF0 | 21 (ISPA) | đối chứng Q1, Q2, Q4, Q4′ | (lồng mới) |
| IF2 | 21 | Q1: tỉ trọng người có nhãn thấp | IF0 |
| IF1 | 21 | Q2: ISPA trên khối encoder của LPCA | IF0 |
| IF4a | 21 | Q4: đổi giọng Anh sang Urdu, chấm Hindi | IF0 |
| IF4b | 21 | Q4′: đổi giọng Anh sang Hindi, chấm Hindi | IF0 |
| L0x | 20 (LPCA) | đối chứng Q3 | (lồng mới) |
| IF3 | 20 | Q3: LPCA có lô người có nhãn | L0x |
| L30 | 20 | quét: LPCA không kho phụ (mất sau BH, M_OOF4) | L00 lồng = NL1–5 (đã có) |
| L32 | 20 | quét: LPCA chỉ VoxBlink (mất sau BH, M_OOF4) | NL1–5 |
| I20 | 21 | quét: ISPA trọng số kho phụ 0 (mất sau BH, M_MAV) | I00 lồng = NI1–5 (đã có) |
| I33 | 21 | quét: ISPA bỏ khối ResNet293 / ECAPA-1024 (mất sau BH, M_MAV) | NI1–5 |

11 nhánh × 5 = 55 lượt GPU (notebook 21 chạy 5 seed như nhánh gốc). Hai họ còn lại của mỗi hệ lấy bảng trong của NESTSTACK-01
(NL / NI / NX), đúng như phép chấm gốc giữ hai họ kia ở đối chứng I00 / L00 / X00.

## 3. Chấm (`run.py`, máy, sau khi tải output)

- Bộ trộn lồng của fold k: hai bộ trộn của H7s học trên ô tiếng Anh của bảng trong (họ của nhánh: lượt lồng của nhánh; hai họ kia:
  NL / NI / NX của fold k), chấm hàng fold k của bảng OOF gốc với điểm luồng của nhánh gốc. Gộp năm fold.
- Δ_sys lồng = M(s^a lồng) − M(s^ref lồng) trên thước đo của từng câu (Q1, Q2, Q3: M_MAV và M_OOF4; Q4, Q4′: M_HI; nhánh quét:
  M_OOF4 và M_MAV). Q3 thêm tỉ số hồi phục R lồng (cùng định nghĩa §5.7, trên hệ bỏ ISPA).
- Thống kê như bài: 1 000 lần rút theo người mặt (seed 0); dyadic (`TableDraws`, 1 000, seed 0) cho Q1–Q4′; nhãn δ = 0.3. Q1–Q4′
  đọc theo luật E / I của bảng Q (|Δ| ≥ 0.3, CI95 theo người mặt và dyadic đều không chứa 0, cùng dấu khi bỏ người bị cờ).
- Kiểm nối dây (dừng nếu trượt): Δ_sys học chéo dựng lại từ bảng OOF gốc của các nhánh trùng số của bài (EERPIN-01 / ISPA-FACTOR-01
  / `r01_dev`) tới 1e-9; mỗi bảng trong có đúng bốn fold trong (fold ngoài vắng mặt).
- Mô tả: tỉ số r_a lồng (Δ_str không đổi vì điểm luồng của fold k giữ nguyên).

## 4. Luật đọc

- **A1.** Mọi nhãn (Q1–Q4′ theo luật E / I; bốn nhánh quét theo nhãn mất / không) giống học chéo → §4.3 thêm: lồng hoàn toàn các
  câu Q1–Q4′ và bốn nhánh còn mức mất sau BH giữ nguyên nhãn; câu hạn chế về phạm vi lồng ghi phạm vi mới (hệ, mọi tập con,
  các nhánh này; còn lại 44 nhánh quét học chéo).
- **A2.** Có nhãn đổi → bảng Q thêm cột / chú thích lồng; câu ở §5.7 và tóm tắt dựa trên nhãn đổi được viết lại để đúng dưới cả
  hai; nếu nhánh quét mất nhãn mất dưới lồng thì câu "only data arms keep a loss after BH" nêu điều kiện học chéo.
- **A3.** Q3: R lồng ≥ 0.5 với tử số CI95 không chứa 0 → giữ câu "meets the prespecified criterion"; ngược lại nêu cả hai.
- Không đổi luật sau khi thấy kết quả.

## 5. Dự đoán

NESTSTACK-01: hệ lồng tốt hơn 0.11, phép bỏ nhóm giữ nhãn trừ tuổi. Bộ trộn chỉ 78 hệ số, lồng dịch hệ nhánh và đối chứng gần như
nhau, nên hiệu ghép cặp ít đổi. Dự đoán A1: Q1 vẫn E, Q2–Q4′ vẫn I, bốn nhánh quét vẫn mất; R của Q3 trên M_MAV dao động ±0.15.

## 6. Chạy

`arms.tsv` dựng bằng `make_arms.py`; đẩy bằng `kaggle/clean_nb/push_abl.py --arms Experiment/NESTARM-01/arms.tsv --slug-prefix
flag-2027-nestarm-`. Smoke Kaggle CPU trước (IF4a lồng fold 1 và IF3 lồng fold 1). 

- 08/12 11:33, sửa mã trước khi có kết quả: `run.py check` lệch 7e-7 ở IF2 vì `ISPA-FACTOR-01/score.py:arm_folder` (lấy
  `sorted()[-1]`) chọn lượt chạy lại của EXTSF-01 (`<account>__flag-2027-r01-sf-if2-r2`, 05/12) thay cho output gốc
  (`<account>__flag-2027-ifac-if2`). `run.py` dùng hàm `arm_folder` riêng bỏ các thư mục `-r01-sf-`; kiểm học chéo đạt
  (lệch 0 cho cả 11 nhánh).
- Hàng chờ T4 của Kaggle nghẽn (11:35: 36 QUEUED): các lượt QUEUED quá mốc được xoá và đẩy
  lại slug `-r2` bằng P100 (`--accelerator NvidiaTeslaP100`). Khác loại GPU chỉ thêm dao động cỡ chạy lại
  (cùng mã, cùng seed); luật đọc giữ nguyên.
- Hàng chờ GPU vẫn kẹt sau `-r3` (T4) và `-r4` (T4 / P100): 8 lượt cuối đẩy lại `-r5` trên Kaggle CPU (18:59). CPU so với GPU
  cũng chỉ thêm dao động cỡ chạy lại; luật đọc giữ nguyên.
- 09/12: 5 nhánh notebook 21 trên CPU chạm hạn 12 h (cell 5 học 5 seed mỗi fold trong; > 25 h trên CPU), không output →
  đẩy lại `-r6` trên GPU T4 (07:36). Ba nhánh notebook 20 chạy CPU đã xong.

## 7. Kết quả

09/12 12:51, `run.py score` trên 55 output (`E:/FLAG2027_r01_outputs/*nestarm*`; log `score.log`).

- Kiểm nối dây: L00 lồng dựng lại trùng NESTSTACK-01 (0.0); Δ học chéo trùng số của bài; không trượt.
- Câu Q (thước đo chính, nhãn E / I): Q1 M_MAV E → E (+1.03 → +1.00); Q2 M_MAV I → I (−0.10 → −0.17); Q3 M_MAV I → I
  (−0.50 → −0.59); Q4 M_HI I → I (−0.16 → −0.25); Q4′ M_HI I → I (−0.28 → −0.33, CI theo người [−0.56, −0.10], dyadic
  [−0.73, +0.07]).
- `run.py` báo "A1 False, Q đổi IF4b-IF0": mã so cả lý do phụ trong nhãn I (Q4′ lồng có |Δ| ≥ 0.3 nhưng dyadic chứa 0, chuyển
  từ "chưa kết luận" sang "chưa kết luận, nhạy với cách rút"). Theo luật E / I của §4 nhãn vẫn là I ở cả hai. Bài viết để đúng
  dưới cả hai cách đọc: câu A1 ở §4 nêu số Q4′ lồng, và chú thích Bảng Q thêm dòng lồng như A2 đòi hỏi.
- Thước đo phụ: Q2 M_OOF4 chuyển "chưa kết luận" → "tương đương" (không thuộc luật).
- Nhánh quét (thước đo chính): L30 M_OOF4 +1.74 → +1.62, L32 M_OOF4 +0.45 → +0.51, I20 M_MAV +0.62 → +0.65, I33 M_MAV
  +0.43 → +0.43; cả bốn vẫn mất.
- **A3:** R của Q3 trên M_MAV lồng 1.28 (học chéo 1.21), tử số [+0.75, +1.83] → giữ câu "meets the prespecified criterion".
  M_OOF4: R 0.73 (0.74), tử số chứa 0.
- Dự đoán §5 đúng: Q1 E, Q2–Q4′ I, bốn nhánh vẫn mất; R M_MAV dịch +0.07.
- Áp vào bài: §4 (đoạn lồng hoàn toàn) thêm câu A1 về Q1–Q4′ và bốn nhánh quét; chú thích Bảng Q thêm
  dòng lồng; câu hạn chế "Resolution" ghi phạm vi mới (thành phần, Q1–Q4′, bốn nhánh quét; còn 44 nhánh quét và phép bỏ của
  bộ trộn dùng học chéo).
- Lượt: `-r2` (P100), `-r3` (T4), `-r4` (T4 / P100) vì hàng chờ GPU kẹt; ba nhánh notebook 20 xong trên CPU (`-r5`); năm
  nhánh notebook 21 chạm hạn 12 h CPU rồi xong trên T4 (`-r6`). Danh sách cuối: `current_runs.txt`.
