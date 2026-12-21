# NESTSTACK-01: lồng hoàn toàn bộ trộn của H7s

Ghi trước khi chạy, 01/12/2026 đêm. Mục G2 của docs/PLAN_PHANBIEN_P2_2026-12-01.md. Người dùng duyệt chạy (D3 = có) và chọn đủ 5 fold ngoài thay vì 1 (01/12 đêm).

## 1. Câu hỏi

Hiện nay bộ trộn của fold k học trên điểm OOF của bốn fold kia. Các điểm đó đến từ mô hình đã học trên người của fold k, nên chuỗi chỉ được học chéo (cross-fitted), chưa lồng. Câu hỏi: lồng hoàn toàn thì EER của H7s đổi bao nhiêu, và các kết luận bỏ nhóm có giữ không?

## 2. Cách làm

- Với mỗi fold ngoài k = 1..5, học lại ba notebook gốc (20 LPCA, 21 ISPA, 22 XALL + T3) với `NEST_OUTER = k`. Người có nhãn của fold k không vào phần học nào; bốn fold còn lại làm fold trong, mỗi fold trong được chấm bằng mô hình học trên ba fold kia. Mô hình cuối không học. Mười lăm lượt GPU (`arms.tsv`: NL1–5, NI1–5, NX1–5; cấu hình như L00 / I00 / X00).
- Điểm luồng của fold k giữ nguyên từ lượt gốc (mô hình học trên bốn fold kia, không thấy fold k).
- Bộ trộn lồng của fold k: hai bộ trộn của H7s (họ danh tính, LPCA theo giao thức) học trên ô tiếng Anh của các fold trong, dùng điểm OOF trong; rồi chấm fold k. Gộp năm fold → H7s lồng trên toàn bộ cặp OOF.
- Code: khoá `NEST_OUTER` trong `kaggle/clean_nb/src/{20,21,22}_*.py` (mặc định 0 = tắt, đường cũ không đổi). Chấm: `run.py` (viết sau khi có output, theo đúng mục 3).

## 3. Cách chấm

- Δ_nest = EER(H7s lồng) − EER(H7s học chéo hiện hành) trên M_OOF và M_MAV; ước lượng chính thức, bootstrap ghép cặp theo người mặt 1 000 lần (như `paper/p2_analysis/compute.py`).
- Kiểm nối dây trước: H7s học chéo dựng lại bằng `run.py` phải trùng cột `S1111111` của SUBSET-01.
- Phụ: bảy phép bỏ một nhóm dựng lại với bộ trộn lồng (bỏ luồng của nhóm rồi học lại bộ trộn lồng); so nhãn trên M_OOF với nhãn hiện hành.

## 4. Luật đọc (ghi trước)

- **E.** CI90 của Δ_nest nằm trong ±0.3 ở cả M_OOF và M_MAV → bài viết "fully nested fusers change M_OOF by Δ [CI], within the equivalence margin" và bỏ câu "cross-fitted, not nested" khỏi hạn chế (thay bằng kết quả này).
- **O.** Δ_nest ≥ +0.3 với CI95 không chứa 0 ở một thước đo → có lạc quan phát hiện được: bài báo số lồng làm số chính cho hệ gốc và nói rõ mức lạc quan.
- **I.** Còn lại → báo Δ_nest và CI, giữ câu hạn chế.
- Phụ: báo số phép bỏ nhóm đổi nhãn (trên 7). Không dùng kết quả phụ để đổi luật chính.
- Không đổi luật sau khi thấy kết quả.

## 5. Dự đoán

Bộ trộn là hồi quy logistic ít tham số, học trên hàng chục nghìn cặp; điểm OOF trong và điểm OOF hiện hành khác nhau chủ yếu vì mô hình nền học trên ba thay vì bốn fold. Dự đoán |Δ_nest| < 0.2 trên cả hai thước đo (luật E), và không phép bỏ nhóm nào đổi nhãn.

## 6. Kết quả (01/12 20:19; `run.py score`, `out/report.txt`, `out/score.json`, điểm `out/nested_oof.parquet`)

- Lượt dùng: NL1-r2t, NI1-r2t, NX1-r2; NL2, NI2-r2, NX2; NL3, NI3, NX3-r2t; NL4, NI4, NX4; NL5-r2, NI5-r2, NX5. Mỗi bảng trong có đúng bốn fold trong (kiểm trong `run.py`).
- Kiểm nối dây (`run.py check`): H7s học chéo và 7 phép bỏ nhóm dựng lại trùng SUBSET-01 tới 0.

| Thước đo | Học chéo | Lồng | Δ_nest | CI95 | CI90 | Nhãn |
|---|---|---|---|---|---|---|
| M_OOF4 | 21.15 | 21.04 | −0.113 | [−0.313, +0.119] | [−0.272, +0.092] | tương đương |
| M_MAV | 24.79 | 24.72 | −0.073 | [−0.279, +0.123] | [−0.235, +0.097] | tương đương |
| OOF ng | 17.37 | 17.21 | −0.160 | [−0.393, +0.170] | [−0.323, +0.136] | không kết luận |
| OOF g | 24.93 | 24.87 | −0.067 | [−0.417, +0.190] | [−0.367, +0.147] | không kết luận |

- **Luật chính: E** (CI90 trong ±0.3 ở cả M_OOF4 và M_MAV). Lồng hoàn toàn không làm hệ tệ đi; điểm lồng còn thấp hơn chút ít. Dự đoán (|Δ| < 0.2, luật E) đúng.
- Phụ, bảy phép bỏ nhóm trên M_OOF4 (học chéo → lồng): LPCA +1.15 → +1.20 (mất ở cả hai); ISPA +0.60 → +0.73 (mất ở cả hai, cận dưới 0.001 → 0.086); LPCA-độ dài, XALL, CCA tương đương ở cả hai; T3 không kết luận ở cả hai; **tuổi tương đương → không kết luận** (+0.13 → +0.04, CI95 [−0.12, +0.36]). Đổi nhãn 1/7; dự đoán "không phép nào đổi nhãn" sai một phép.
- Hệ quả cho bài: câu "cross-fitted, not nested" trong phần hạn chế được thay bằng kết quả này (luật E); kết luận về hai họ nhúng giữ nguyên dưới bộ trộn lồng.
