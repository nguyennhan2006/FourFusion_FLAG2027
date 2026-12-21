# VALDUP-01: bỏ khỏi đánh giá những người bị kiểm trùng VGG-Face gắn cờ

Ghi trước khi chạy, 08/12/2026. Kế hoạch chung: docs/PLAN_REVIEW_P2_2026-12-08.md.

## 1. Câu hỏi

Kiểm trùng VGG-Face (ISPA-FACTOR-01 §3b, `out/aux_overlap.csv`, ngưỡng cos ≥ 0.698) gắn cờ 74 người phụ ứng với 51 người
có nhãn, trong đó **1 người thuộc tập giữ ra** (28 người). Nếu một người phụ là bản trùng, mô hình đã thấy người đó qua kho
phụ. Câu hỏi: bỏ những người bị cờ khỏi phần đánh giá thì nhãn trong các bảng của bài có đổi không?

## 2. Cách làm

Không học lại gì; chỉ thu hẹp tập cặp chấm, giữ nguyên điểm.

- **(a) VAL4-dup:** bỏ khỏi bảng dev mọi cặp có người mặt hoặc người giọng là người giữ ra bị cờ.
- **(b) OOF-clean:** bỏ khỏi bảng OOF mọi cặp có người mặt hoặc người giọng thuộc 51 người có nhãn bị cờ (đo M_OOF4,
  M_MAV).
- Bootstrap: dựng lại bộ rút theo người mặt trên bảng đã thu hẹp (cùng lớp `Boot` của notebook 32, 1 000 lần, seed 0),
  ước lượng chính thức (`estim.py`).
- Đại lượng (trùng các bảng của bài):
  - H7s: mức EER (Bảng 1 / §5.1).
  - Bảng 2: bảy phép bỏ một nhóm (Δ_LOO), cột SUBSET-01.
  - Bảng 3: K1–K4 của trò chơi C (cột dựng như CONDBASE-01: logit không còn luồng giữ biến điều kiện).
  - Bảng 4: bảy biến thể bộ trộn F1–F7 (dựng như FUSERABL-01).
  - hình `fig_devoof` / §5.8 (chỉ VAL4-dup): 59 lượt công thức, ρ giữa ΔVAL4 và ΔM_OOF4, số lượt có CI95 VAL4 không chứa 0.
  - Mô tả (chỉ OOF-clean, ước lượng điểm): tổng giữ riêng / Shapley / LOO và hai tỉ số của trò chơi C.
- Kiểm nối dây: trên bảng đầy đủ (không thu hẹp), mọi Δ và nhãn dựng lại phải trùng số của bài (CONDBASE-01 / SUBSET-01 /
  FUSERABL-01 / `r01_dev`), điểm trùng tới 1e-9.

## 3. Luật đọc

- **V1.** Không nhãn nào của Bảng 2, 3, 4 (trên mọi thước đo có trong bảng) đổi ở (a) và (b) → bài thêm một câu ở §4.1 sau
  câu kiểm trùng: bỏ những người bị cờ khỏi đánh giá không đổi nhãn nào; nêu thay đổi lớn nhất của VAL4 / M_OOF4.
- **V2.** Có nhãn đổi → bài nêu từng nhãn đổi (giá trị đầy đủ và thu hẹp) trong đoạn kiểm trùng; câu nào của bài dựa trên
  nhãn đó được viết lại để đúng ở cả hai tập.
- **V3.** Phần `fig_devoof` / §5.8 và các tổng / tỉ số chỉ là mô tả: báo số; nếu ρ đổi dấu hoặc số lượt có CI loại 0 đổi thì
  câu tương ứng ở §5.8 nêu cả hai.
- Không đổi luật sau khi thấy kết quả.

## 4. Dự đoán

Một người giữ ra chiếm khoảng 1/28 số cặp VAL4; 51 người cờ chiếm khoảng một phần tư người có nhãn nhưng độ nhạy của
ISPA-FACTOR-01 (`leak_sens.py`) không thấy cặp chạm người cờ dễ hơn. Dự đoán V1: không nhãn nào đổi, thay đổi VAL4 / M_OOF4
của H7s dưới 0.5 điểm.

## 5. Kết quả

Chạy 08/12 ở máy (`run.py`, 25 phút, lâu hơn ước lượng 6 phút vì bảng OOF được rút lại cho từng phần); số đầy đủ ở
`report.txt`, `out/report.json`. Kiểm nối dây: 63 so sánh trên bảng đầy đủ trùng CONDBASE-01 / EERPIN-01 / FUSERABL-01
(lệch 0).

- Người bị cờ: 51 người có nhãn, 1 thuộc tập giữ ra (`mav_v1|<id>`), **50 thuộc bảng OOF**. Cặp: dev 3 351 → 3 100;
  OOF 108 095 → 64 596 (bỏ 40 % cặp: 50 người cờ đều là người MAV, mỗi người chạm nhiều cặp).
- H7s: VAL4 20.08 → 20.98; M_OOF4 21.15 → 20.65; M_MAV 24.79 → 24.28.
- **(a) VAL4-dup: không nhãn nào đổi.** Lượt công thức: ρ(ΔVAL4, ΔM_OOF4) 0.696 → 0.714; lượt có CI95 VAL4 không chứa 0
  vẫn chỉ L30; độ rộng trung vị 1.21 → 1.32.
- **(b) OOF-clean: 5 nhãn đổi, đều là hiệu nhỏ (|Δ| ≤ 0.31):**
  - bỏ tuổi, M_MAV: −0.04 tương đương → −0.11 chưa kết luận;
  - F1 (ℓ_I không tích luồng × điều kiện), M_MAV: +0.05 tương đương → −0.14 chưa kết luận;
  - F3 (ℓ_P không điều kiện / tích), M_OOF4: +0.09 tương đương → +0.21 chưa kết luận; M_MAV: +0.16 chưa kết luận → +0.21
    tương đương;
  - F7 (ℓ_I không biến tuổi), M_MAV: −0.17 chưa kết luận → −0.31 tốt hơn (vừa qua ngưỡng 0.3).
  - Mọi nhãn của Bảng 2 (trừ tuổi ở M_MAV), K1–K4 của Bảng 3 và các nhãn khác của Bảng 4 giữ nguyên.
- Mô tả (trò chơi C, ước lượng điểm): M_OOF4 tổng giữ riêng / lợi 2.85 → 2.90, tổng LOO / lợi 0.185 → 0.196; M_MAV 3.01 →
  3.00, 0.153 → 0.185.

**Đọc theo luật: V2.** Bài nêu năm nhãn đổi trong đoạn kiểm trùng (§4.1); câu nào dựa trên các nhãn đó (bộ trộn: các thành
phần còn lại "tương đương / chưa kết luận"; tuổi tương đương trên M_MAV) viết lại để đúng ở cả hai tập. V3: ρ không đổi dấu,
số lượt CI loại 0 không đổi. Dự đoán V1 sai ở năm hiệu nhỏ sát biên; mọi kết luận lớn (LPCA, ISPA, K1–K4) giữ.
