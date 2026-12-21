# BOOT10K-01: 10 000 lần rút bootstrap, seed mới, cho mọi đại lượng có nhãn trong bài

Ghi trước khi chạy, 08/12/2026. Kế hoạch chung: docs/PLAN_REVIEW_P2_2026-12-08.md.

## 1. Câu hỏi

Mọi khoảng tin cậy của bài dùng 1 000 lần rút theo người mặt (seed 0); Shapley dùng 200 lần rút đầu. Bản review: nhiều kết quả
nằm sát 0 hoặc sát biên 0.3, nên cần kiểm độ ổn định Monte Carlo của đầu mút với 5 000–10 000 lần rút. Câu hỏi: với 10 000 lần
rút từ một seed khác, nhãn nào trong bài đổi, và đầu mút dịch bao nhiêu?

## 2. Cách làm

- Cột điểm: dựng ở máy (`pack.py`) đúng các cột mà bài chấm, ghép vào một bảng (khoá cặp, nhãn, ô, giao thức, người mặt, người
  giọng + mỗi cột điểm một cột), OOF và dev riêng:
  - H7s và bảy phép bỏ một nhóm (SUBSET-01) → Bảng 2.
  - K1–K4 của trò chơi C (cột dựng như CONDBASE-01) → Bảng 3; cả 128 tập con cho Shapley.
  - Bảy biến thể bộ trộn F1–F7 (FUSERABL-01) → Bảng 4.
  - Hệ của các nhánh ISPA-FACTOR-01 (IF0, IF1, IF2, IF3, L0x, IF4a, IF4b, IF4cU, IF4cH và đối chứng) → bảng Q1–Q4.
  - 48 nhánh quét và các đối chứng (`docs/he_thong/r01_dev/oof_scores.parquet`, `dev_scores.parquet`) → Hình 4, đếm BH / max-T,
    câu "Of N main effects …" (danh sách của ACTORBOOT-01).
  - H7s lồng và bảy phép bỏ nhóm lồng (NESTSTACK-01) → §4.3.
  - Bảy phép che đông cứng (FROZEN-01) → §5.4.
  - Kiểm nối dây trước khi đóng gói: mỗi cột dựng lại trùng nguồn của nó tới 1e-9, và nhãn 1 000 lần rút (seed 0) tính lại từ
    gói trùng nhãn trong bài.
- Rút (Kaggle CPU): theo người mặt, cùng cách của lớp `Boot` notebook 32, **10 000 lần, seed 1**, một bộ cho bảng OOF và một
  cho bảng dev; dyadic và theo người (lớp `TableDraws` của `estim.py`, 10 000 lần, seed 1) cho Q1–Q4′ và cho danh sách hiệu
  chính của ACTORBOOT-01. Shapley: 1 000 lần rút (thay 200). Chạy theo khối 1 000 lần rút để giữ bộ nhớ.
- Ước lượng chính thức (`estim.py`), cùng luật nhãn (δ = 0.3). Đếm BH / max-T của 48 nhánh tính lại với p từ 10 000 lần rút.

## 3. Luật đọc

- **T1.** Báo cho mỗi đại lượng: nhãn 1 000 (seed 0) và 10 000 (seed 1), độ dịch đầu mút CI95 / CI90, sai số Monte Carlo ước
  của đầu mút (từ 10 khối 1 000 lần).
- **T2.** Không nhãn nào đổi → §4.5 thêm một câu: với 10 000 lần rút và seed mới, mọi nhãn của bài giữ nguyên, đầu mút dịch tối
  đa X điểm.
- **T3.** Có nhãn đổi → 10 000 lần rút là ước lượng chính xác hơn của cùng phân phối bootstrap, nên nhãn 10 000 lần được báo
  làm nhãn chính cho đúng các đại lượng đó (đánh dấu trong bảng, nêu ở §4.5); câu nào dựa trên nhãn đổi được viết lại. Các đại
  lượng khác giữ khoảng 1 000 lần như cũ.
- **T4.** Đếm BH / max-T hoặc câu "Of N main effects, M exclude zero under all schemes" đổi → sửa số ở §5.7 theo 10 000 lần.
- Không đổi luật sau khi thấy kết quả.

## 4. Dự đoán

Đầu mút phân vị 2.5 % của 1 000 lần rút có sai số Monte Carlo khoảng 0.03–0.06 điểm ở các hiệu cỡ 1 điểm. Dự đoán: vài đại
lượng sát biên có thể đổi nhãn (ứng viên: bỏ ISPA trên M_OOF4, cận dưới 0.001; bỏ tuổi; K2 họ danh tính trên M_MAV, CI chạm 0);
mọi đại lượng còn lại giữ nhãn; đầu mút dịch ≤ 0.1.

## 5. Chạy

Gói `flag2027-p2review-p` (riêng tư; chỉ bảng điểm, không ảnh / giọng), notebook Kaggle CPU dựng bằng
`Experiment/BOOT10K-01/build_nb.py`, mã `Experiment/BOOT10K-01/run.py`. Lượt ghi ở docs/RUNS.md.

## 6. Kết quả

Chạy 08/12 11:22–13:05 trên Kaggle CPU (`flag-2027-p2r-boot10k`, 6 067 s; smoke `…-smoke` 2 000 lần rút);
số đầy đủ ở `out/report.txt`, `out/boot10k.json`. Kiểm nối dây: nhãn 1 000 lần (seed 0) trùng số của bài ở mọi phép so (trượt 0),
p của BH / max-T trùng.

- Đầu mút CI95 dịch tối đa 0.257, trung vị 0.011; sai số Monte Carlo của đầu mút (10 000 lần) tối đa 0.052.
- **5 nhãn đổi**, cả năm có một cận cách ngưỡng ≤ 0.01 ở 1 000 lần:
  - bỏ ISPA, M_OOF4: +0.60 [0.001, 1.202] mất phát hiện được → [−0.009, 1.218] chưa kết luận (lồng hoàn toàn vẫn mất:
    +0.73 [0.10, 1.36]);
  - F3, M_MAV: +0.16 chưa kết luận (CI90 [0.013, 0.301]) → tương đương (CI90 [0.009, 0.291]);
  - nhánh quét L23 (bỏ khối Whisper của LPCA, encoder), M_OOF4: +0.33 [0.008, 0.566] mất → [−0.01, 0.566] chưa kết luận;
  - L01 (đối chứng), M_OOF4: chưa kết luận → tương đương; L42 (batching), M_OOF4: chưa kết luận → tương đương.
- Đọc che đông cứng, bảng Q (ISPA-FACTOR-01), danh sách "bền dưới mọi cách rút" (5 / 8): không đổi.
- BH trên M_OOF4: thêm hai nhánh mục tiêu InfoLOOB (C10) và CLOOB (C11) giữ mất (p hiệu chỉnh 0.096 / 0.064 → 0.043 / 0.043);
  max-T không đổi (1 nhánh dữ liệu). M_MAV: không đổi. Nhánh có cận dưới > 0.3: vẫn chỉ L30.
- Shapley (200 → 1 000 lần rút đầu): điểm không đổi, khoảng gần như trùng.

**Đọc theo luật: T3 + T4.** Bài: §4.5 thêm câu về 10 000 lần rút và năm nhãn đổi; Bảng 2 ô bỏ ISPA trên
M_OOF4 và Bảng 4 ô F3 trên M_MAV dùng khoảng / nhãn 10 000 lần (chú thích ‡ / §); §5.2 viết lại câu bỏ ISPA trên M_OOF4 (sát
biên, lồng vẫn mất); §5.5 F3 tương đương cả hai thước đo; §5.7 đếm nhánh encoder mất 1 → 0, câu BH thêm InfoLOOB / CLOOB, câu
Whisper nêu nhãn 10 000 lần; đoạn VALDUP ghi rõ nhãn ở 1 000 lần. Dự đoán (vài đại lượng sát biên đổi, ứng viên bỏ ISPA trên
M_OOF4; đầu mút dịch ≤ 0.1 trừ vài chỗ) đúng ở hướng; độ dịch lớn nhất 0.26 lớn hơn dự đoán 0.1.
