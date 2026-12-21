# NESTSUB-01: trò chơi tập con (trò chơi C) và che đông cứng dưới bộ trộn lồng hoàn toàn

Ghi trước khi chạy, 08/12/2026. Kế hoạch chung: docs/PLAN_REVIEW_P2_2026-12-08.md.

## 1. Câu hỏi

Bài chỉ lồng hoàn toàn hệ đầy đủ và bảy phép bỏ một nhóm (NESTSTACK-01). Bản review hỏi: các kết quả của 128 tập con
(giữ riêng K1–K4, Shapley, ba cách nhìn) và che đông cứng có giữ khi bộ trộn được học trên điểm OOF trong (mô hình nền
không thấy fold ngoài) không? Hiệu ứng của việc học chéo không nhất thiết giống nhau giữa các tập con.

## 2. Cách làm

- Bảng học của bộ trộn fold k: bảng OOF trong ghép từ ba lượt NL{k} (LPCA), NI{k} (ISPA), NX{k} (XALL + T3) của NESTSTACK-01
  (`merged()` của notebook 32), chỉ ô tiếng Anh. Fold k được chấm trên điểm luồng gốc (mô hình học trên bốn fold kia), như
  NESTSTACK-01.
- Mọi 128 tập con của bảy nhóm, trò chơi C (như CONDBASE-01): logit không còn luồng nào giữ biến điều kiện (ℓ_I → hồi quy
  logistic trên c_I; ℓ_P → hồi quy trên c_P ở NG, 0 ở G), học trên cùng bảng trong. Mỗi fold: 32 cấu hình ℓ_I và 8 cấu hình
  ℓ_P, tổng 200 lần học.
- Che đông cứng lồng: bộ trộn đầy đủ học trên bảng trong của fold k; đặt luồng chuẩn hoá của nhóm và các tích với biến điều
  kiện về 0 (như FROZEN-01).
- Thống kê như CONDBASE-01: K1–K4 với 1 000 lần rút theo người mặt (seed 0); Shapley, ba cách nhìn, LOO với 200 lần rút đầu.
  Chỉ M_OOF4 và M_MAV (VAL4 dùng bộ trộn học trên toàn bộ OOF, lồng không áp dụng).
- So với học chéo (CONDBASE-01 / FROZEN-01): hiệu lồng − học chéo cho từng Δ (ghép cặp trên cùng lần rút), nhãn hai bên,
  Kendall τ của thứ hạng Shapley, chênh Shapley lớn nhất, hai tỉ số tổng.

## 3. Kiểm nối dây (dừng nếu trượt)

- (a) Hệ đầy đủ và bảy phép bỏ một nhóm lồng (không phép nào làm rỗng một logit) trùng `NESTSTACK-01/out/nested_oof.parquet`
  tới 1e-9.
- (b) Bộ trộn chỉ điều kiện học trên bảng trong: báo chênh lớn nhất so với bản học chéo (biến điều kiện không phụ thuộc mô
  hình nền; chênh chỉ do tập hàng của bảng trong khác, nếu có).
- (c) Tổng Shapley lồng = M(s_∅) − M(s) lồng tới 1e-9.

## 4. Luật đọc

- **N1.** Mọi nhãn K1–K4 trên M_OOF4 và M_MAV giống học chéo, và nhãn che đông cứng của bảy nhóm trên M_OOF4 giống FROZEN-01 →
  §4.3 thêm: lồng hoàn toàn giữ mọi nhãn giữ riêng và che đông cứng, Shapley lệch tối đa X điểm (τ); câu hạn chế "full nesting
  covers only the full system and the group removals" thu hẹp lại (phần công thức để NESTARM-01 quyết).
- **N2.** Có nhãn đổi → §4.3 nêu từng nhãn đổi với hai giá trị; câu nào ở §5.3–5.4, tóm tắt, thảo luận dựa trên nhãn đó được
  viết lại để đúng dưới cả hai cách học bộ trộn.
- **N3.** Hai nhóm đứng đầu Shapley (LPCA, ISPA) đổi dưới lồng → câu nêu tên nhóm đứng đầu ở §5.4 / thảo luận nêu cả hai.
- **N4.** Tỉ số tổng giữ riêng / tổng LOO (hiện 33.34 / 2.17 ≈ 15 trên M_OOF4) dưới lồng không còn > 10 → bỏ cụm "more than an
  order of magnitude" ở tóm tắt, đóng góp, kết luận, thay bằng giá trị yếu hơn trong hai cách học.
- Không đổi luật sau khi thấy kết quả.

## 5. Dự đoán

NESTSTACK-01: lồng làm hệ tốt hơn 0.11 (M_OOF4), bỏ một nhóm đổi một nhãn (tuổi). Dự đoán: nhãn K1–K4 không đổi (khoảng cách
giữ riêng đều > 1 điểm, trừ K3 vốn chưa kết luận); Shapley lệch ≤ 0.3, τ ≥ 0.9; tỉ số giữ riêng / Shapley và LOO / Shapley lệch
dưới 15 %; che đông cứng không đổi nhãn.

## 6. Kết quả

Chạy 08/12 11:01–11:13 ở máy (`run.py`, 12 phút); số đầy đủ ở `report.txt`, `out/report.json`.

- Kiểm: (a) hệ đủ + bảy phép bỏ nhóm lồng trùng NESTSTACK-01 (lệch 0); che rỗng = hệ lồng (lệch 0); (c) tổng Shapley 3.6e-15.
  (b) logit chỉ điều kiện lồng khác học chéo tới 0.07 (ℓ_I) và 0.45 (ℓ_P, logit): cột biến điều kiện đọc từ output của các
  lượt học lại (NL / NI / NX), không phải hằng số; ghi nhận, không phải lỗi nối dây.
- Hệ đủ lồng: M_OOF4 21.04 (học chéo 21.15), M_MAV 24.72 (24.79).
- **K1–K4: không nhãn nào đổi** (M_OOF4, M_MAV). Lồng − học chéo lớn nhất: K4 cặp − ISPA +0.32 (M_OOF4), K1 XALL +0.23,
  K1 ISPA −0.20; còn lại ≤ 0.18.
- **Shapley:** thứ hạng giữ (τ 1.00 cả hai thước đo), lệch lớn nhất 0.13 (ISPA, M_OOF4: 3.68 so với 3.55); hai nhóm đầu giữ
  (M_OOF4 LPCA, ISPA; M_MAV ISPA, LPCA). Tổng giữ riêng / LOO: M_OOF4 15.6 (học chéo 15.4), M_MAV 19.2 (19.6); giữ riêng /
  Shapley 2.84 / 2.99; LOO / Shapley 0.182 / 0.156.
- **Che đông cứng, nhãn M_OOF4: 2 / 7 đổi.** ISPA +0.59 chưa kết luận → +0.66 [0.02, 1.21] tệ hơn; LPCA log-norms +0.46 tệ
  hơn → +0.11 chưa kết luận. Phép đọc bù (che − học lại): LPCA log-norms "bộ trộn bù" → chưa kết luận (M_OOF4) / ít dùng
  (M_MAV, che −0.05 tương đương); ISPA M_MAV "bộ trộn bù" → chưa kết luận (+0.34, CI chứa 0); T3 M_OOF4 chưa kết luận → "bộ
  trộn bù" (+0.88); tuổi M_MAV chưa kết luận → "bộ trộn bù" (+0.40). T3 M_MAV và tuổi M_OOF4 giữ "bộ trộn bù".

**Đọc theo luật: N2** (nhãn che đông cứng đổi; K1–K4 không đổi). N3: hai nhóm đầu không đổi. N4: tỉ số > 10 ở cả hai cách
học → giữ cụm "more than an order of magnitude". Bài: §4.3 thêm kết quả lồng cho 128 tập con và che
đông cứng, nêu hai nhãn đổi; §5.4 viết lại: bù bền với cả hai cách học chỉ ở T3 và tuổi; thảo luận (vi) và câu hạn chế về
phạm vi lồng sửa theo. Dự đoán (nhãn K không đổi, Shapley lệch ≤ 0.3, τ ≥ 0.9) đúng; dự đoán "che đông cứng không đổi nhãn"
sai.
