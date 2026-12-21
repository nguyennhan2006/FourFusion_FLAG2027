# SUBC-01: tham số điều chuẩn của bộ trộn trong trò chơi tập con

Ghi trước khi chạy, 08/12/2026. Kế hoạch chung: docs/PLAN_REVIEW_P2_2026-12-08.md.

## 1. Câu hỏi

Mọi tập con học lại bộ trộn với cùng công thức của H7s (C = 1, trọng số logit 1 : 1). Phần hạn chế của bài nói điều này
"could narrow some keep-only gaps": một tập con ít luồng có thể cần điều chuẩn khác. Bản review hỏi độ nhạy của kết quả tập
con với C. Ngoài ra: phép kiểm "C ∈ {0.1, 10}" đang có trong bài (FUSERABL-01) chỉ đổi C của ℓ_I, vì `rfx_fit` của notebook
32 không nhận C; thí nghiệm này đổi C ở cả hai logit.

## 2. Nhánh

| Nhánh | C của ℓ_I, ℓ_P (cả logit chỉ điều kiện) |
|---|---|
| C1 (đối chứng) | 1 (bằng bài; kiểm nối dây) |
| Clo | 0.1 |
| Chi | 10 |
| Ctu | dò theo từng tập con: lưới {0.01, 0.1, 1, 10, 100}, một C chung cho hai logit của tập con |

- Ctu, phần OOF: với fold ngoài k, chọn C bằng CV 4 fold trên bốn fold còn lại (mỗi fold trong lần lượt giữ ra, học trên ba
  fold kia, chỉ ô tiếng Anh); tiêu chí = trung bình EER (ước lượng chính thức, không trọng số) của bốn ô tiếng Anh của
  M_OOF4 trên các fold trong giữ ra; hoà thì lấy C gần 1 nhất (theo |log10 C|). Học lại với C đã chọn trên bốn fold, chấm fold k.
- Ctu, phần VAL4: chọn C bằng CV 5 fold trên toàn bộ ô tiếng Anh của OOF (cùng tiêu chí), rồi học trên toàn bộ, chấm dev.
- Mọi nhánh: trò chơi C như CONDBASE-01 (logit không còn luồng giữ biến điều kiện), dạng bộ trộn như notebook 32; chỉ thêm
  tham số C cho `rfx_fit` (mặc định 1: đường cũ không đổi).

## 3. Thống kê và đại lượng

- K1–K4 (Bảng 3) với 1 000 lần rút theo người mặt (seed 0) trên M_OOF4, M_MAV, VAL4; so với chính hệ đầy đủ của nhánh đó
  (Δ_keep = M(s_S) − M(s) cùng C).
- Shapley trò chơi C, ba cách nhìn, hai tỉ số tổng (200 lần rút đầu), như CONDBASE-01.
- Thêm: Δ_keep(nhánh) − Δ_keep(C1) cho K1–K3 (ghép cặp), số tập con Ctu chọn C ≠ 1 (theo fold), hệ đầy đủ của từng nhánh so
  với H7s (Δ, nhãn).
- Kiểm nối dây: nhánh C1 trùng cột SUBSET-01 / CONDBASE-01 tới 1e-9 (cả OOF và dev); dừng nếu trượt.
- **Ghi thêm 08/12 11:30, trước khi có kết quả.** Hai smoke trên Kaggle CPU dừng ở kiểm nối dây, chưa in số nào của nhánh:
  lệch logit lớn nhất 0.168 (phiên bản mặc định của Kaggle), rồi 0.020 sau khi ghim sklearn 1.7.2 / scipy 1.16.3 / numpy 2.3.5
  như máy dựng số của bài. lbfgs dừng ở điểm khác nhau theo máy / BLAS trong dung sai `tol`, nên khớp 1e-9 giữa hai máy không
  đạt được. Kiểm nối dây đổi thành: C1 học lại trên Kaggle cho **cùng nhãn K1–K4** (M_OOF4, M_MAV, VAL4) với cột trò chơi C
  của gói (= số của bài, chấm cùng bộ rút) và |ΔK| ≤ 0.05; dừng nếu trượt. Lệch logit vẫn được báo. Mọi nhánh (Clo, Chi, Ctu)
  so với **C1 học lại tại chỗ** (cùng máy), không với cột của gói; "hệ đầy đủ − H7s" so với cột của gói. Luật đọc §4 giữ nguyên.

## 4. Luật đọc

- **S1.** Không nhãn K1–K4 nào đổi ở cả Clo, Chi, Ctu (M_OOF4, M_MAV) → câu hạn chế về tham số dùng chung thay bằng kết quả:
  học lại mọi tập con ở C = 0.1, 10 hoặc dò C theo từng tập con bằng CV lồng không đổi nhãn giữ riêng nào; nêu mức thu hẹp
  lớn nhất của khoảng giữ riêng.
- **S2.** Có nhãn đổi ở Ctu → bài báo khoảng giữ riêng của Ctu cạnh khoảng gốc ở §5.3 (văn bản hoặc chú thích Bảng 3) và viết
  lại các câu dựa trên nhãn đổi để đúng dưới cả hai. Nhãn đổi chỉ ở Clo / Chi (không ở Ctu) → nêu trong phần hạn chế, không đổi
  câu chính (Ctu là bản dò đúng cách).
- **S3.** Bất kể kết quả: sửa câu ở §4.6 "regularisation C ∈ {0.1, 10}" thành "regularisation of ℓ_I" cho đúng với FUSERABL-01.
- **S4.** Shapley / tỉ số: mô tả; nếu tỉ số giữ riêng / LOO của bất kỳ nhánh nào ≤ 10 thì cụm "more than an order of magnitude"
  phải nêu điều kiện (C = 1).
- Không đổi luật sau khi thấy kết quả.

## 5. Dự đoán

48 nghìn cặp học cho tối đa 49 hệ số: điều chuẩn gần như không ràng buộc ở C ≥ 0.1. Dự đoán: Ctu chọn C = 1 hoặc lớn hơn cho
đa số tập con, khoảng giữ riêng đổi dưới 0.1, không nhãn nào đổi (S1).

## 6. Chạy

Kaggle CPU (notebook dựng bằng `Experiment/SUBC-01/build_nb.py`, dữ liệu `flag2027-p2review-p`); mã chấm
`Experiment/SUBC-01/run.py`. Lượt ghi ở docs/RUNS.md.

## 7. Kết quả

08/12, lượt `flag-2027-p2r-subc-r2` (Kaggle CPU, 5 020 s); output `out/report.txt`, `out/subc.json`.

- Kiểm nối dây (mức nhãn, §3): C1 học lại trên Kaggle cho cùng nhãn K1–K4 với cột trò chơi C của gói, |ΔK| lớn nhất 0.003;
  lệch logit (chỉ báo) 0.15. Đạt.
- Hệ đầy đủ − H7s: tương đương ở cả bốn nhánh và ba thước đo (|Δ| ≤ 0.09).
- **Luật S1: không nhãn K1–K4 nào đổi ở Clo, Chi, Ctu** (M_OOF4, M_MAV; VAL4 cũng không đổi). Độ dịch khoảng giữ riêng so
  với C1 trên M_OOF4 / M_MAV: lớn nhất 0.11 (Clo), 0.08 (Chi), 0.15 (Ctu). Thu hẹp lớn nhất 0.15: Ctu, giữ riêng CCA, M_OOF4
  (M_MAV 0.13). Trên VAL4 (17 người) Ctu thu hẹp giữ riêng CCA 0.84, nhãn vẫn mất.
- Shapley: τ so với C1 = 1.00 ở mọi nhánh. Tỉ số giữ riêng / LOO 13.3–22.6 (M_OOF4, M_MAV) > 10 → S4 không cần điều kiện.
- Dự đoán §5 đúng phần nhãn, sai phần C: Ctu chọn C ≠ 1 cho 103–114 / 128 tập con mỗi fold, trải khắp lưới (lần học cuối:
  30 tập con ở 0.01, 45 ở 0.1, 16 ở 1, 19 ở 10, 18 ở 100), tức tiêu chí CV gần như phẳng theo C.
- Áp vào bài: câu hạn chế "Ablation design" thay bằng kết quả (C = 0.1, 10 và C dò lồng không đổi nhãn
  giữ riêng nào; thu hẹp lớn nhất 0.15, CCA giữ riêng trên M_OOF4; C chọn trải khắp lưới). S3 đã áp trước (`600b449`).
