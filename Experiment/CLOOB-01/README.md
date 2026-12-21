# CLOOB-01: mạng Hopfield hiện đại + InfoLOOB trong bộ chiếu cặp LPCA

Ghi luật 28/11 16:10, **trước khi chạy**. Người dùng duyệt 28/11 ("ta nên làm hết đi"). Nguồn: docs/IDEAS_BREAKTHROUGH_2026-11-28.md L1. Chỉ phục vụ bài; hệ đã nộp không đổi.

## 1. Câu hỏi

CLOOB (Fürst và cs., NeurIPS 2022) cho rằng InfoNCE bão hoà và mắc lỗi "explaining away": mô hình bám vài đặc trưng mạnh (ở đây là giới, tuổi) và bỏ phần còn lại. Thay InfoNCE bằng InfoLOOB, có hoặc không có phép truy xuất Hopfield, trong LPCA có làm hệ H7 tốt hơn không?

Theo luật đọc của IDEAS_BREAKTHROUGH §3: FEATATLAS-01 / 02 cho thấy còn tín hiệu chung sau giới và tuổi nhưng bộ khớp trên đặc trưng thô thua xa hệ (kết cục gần nhất là c, "LPCA đã khai thác hết"), nên dự đoán là không có lợi. Người dùng cho chạy đủ ba nhánh.

## 2. Thay đổi trong notebook 20 (`kaggle/clean_nb/src/20_rfx_lpca.py`)

- `LOSS = "infoloob"`: InfoLOOB đối xứng trên f̂, v̂ (mẫu số bỏ cặp dương; đạo hàm theo logit dương không tắt dần).
- `LOSS = "cloob"`: truy xuất Hopfield R(q, M) = M softmax(β Mᵀ q) chuẩn hoá, từ bộ nhớ mặt và bộ nhớ giọng của chính lô; loss = InfoLOOB(U_f, U_v) + InfoLOOB(V_v, V_f), β = 8, τ = 0.05, nhân τ như mã gốc.
- `LOSS = "nce+cloob"`: InfoNCE + 1.0 × CLOOB (giữ mục tiêu trên embedding thô dùng lúc chấm).
- Số hạng cùng giới bản 4 dùng cùng hàm mất mát. Lúc chấm vẫn là cos của hai lớp chiếu, không có bộ nhớ: bộ nhớ chỉ là lô train, không dùng người train lúc chấm (FAQ cấm cohort lúc test).
- Không đặt `LOSS` thì đường mặc định không đổi (`pair_loss` gọi đúng `symmetric_infonce`). Kiểm bằng số trên máy: bốn loss tính được, có đạo hàm.

## 3. Nhánh

| ID | Thay đổi | Đối chứng |
|---|---|---|
| C10 | `infoloob`, seed 1, 2, 3 | L00 của ABL-01 |
| C11 | `cloob`, seed 1, 2, 3 | L00 |
| C12 | `nce+cloob`, seed 1, 2, 3 | L00 |
| C1x-r | nhánh "có lợi" tốt nhất, seed 4, 5, 6 (bản lặp; chỉ chạy nếu có nhánh "có lợi") | L01 |

Bảng nhánh: [arms.tsv](arms.tsv). Mỗi nhánh một lượt GPU khoảng 0.5 GPU-h, đẩy bằng `push_abl.py --arms Experiment/CLOOB-01/arms.tsv --slug-prefix flag-2027-cloob01-`. Chấm trên máy bằng `score.py` (cell 1–2 của notebook 32: thay bảng luồng RFX của hệ gốc L00 / I00 / X00 bằng bảng của nhánh, dựng lại H6, H7).

## 4. Thước đo và luật đọc (ghi trước; như ANINFO-01)

- **Chính:** Δ = OOF4(H7, nhánh) − OOF4(H7, đối chứng), bootstrap ghép cặp 1 000 lần theo người mặt; âm là tốt hơn. Sàn seed s = |OOF4 H7(L01) − OOF4 H7(L00)|.
- **Nhãn:** "có lợi" khi CI 95 % nằm trọn dưới 0 và |Δ| > 2s; "có hại" khi CI nằm trọn trên 0 và |Δ| > 2s; "không khác" khi CI nằm trong ±0.3; còn lại "chưa kết luận".
- **ĐẠT** khi một nhánh "có lợi" và bản lặp của nó − L01 ≤ −s.
- **Phụ, mô tả:** H6, luồng `lpca` đứng riêng, hai ô g (v4_en, en_ext), ô Hindi, validation VAL4.

## 5. Dự đoán (ghi trước)

- P1: cả ba nhánh |Δ| < 0.3 ở H7 (KHÔNG ĐẠT).
- P2: C10 (InfoLOOB một mình) có luồng `lpca` đứng riêng kém L00 (bài gốc báo phương sai lớn).
- P3: C12 tốt nhất trong ba nhánh ở OOF4 của H7.

## 6. Kết quả

28/11: ba nhánh `flag-2027-cloob01-c10-r2`, `flag-2027-cloob01-c11-r4`, `flag-2027-cloob01-c12-r3` (GPU) → relay `flag2027-r01-cloob-p` → chấm bằng notebook 38 `flag-2027-r01-38-cloob` (CPU, COMPLETE, 440 s). Output: `E:/FLAG2027_r01_outputs/<account>__flag-2027-r01-38-cloob/`; bản chép `out/results_cloob.json`, `out/cloob_summary.csv`. Sàn seed s = 0.125 (2s = 0.25).

| Nhánh − L00 | OOF4 H7 của nhánh | Δ OOF4 H7 (CI 95 %) | Nhãn | Δ VAL4 H7 | Δ H6 | Δ `lpca` đứng riêng |
|---|---|---|---|---|---|---|
| C10 InfoLOOB | 21.860 | +0.830 [+0.278, +1.354] | **có hại** | +0.313 | +2.097 | +5.107 |
| C11 CLOOB | 21.863 | +0.833 [+0.291, +1.371] | **có hại** | +0.537 | +2.303 | +5.800 |
| C12 InfoNCE + CLOOB | 21.277 | +0.247 [−0.091, +0.541] | chưa kết luận | −0.022 | +0.553 | +2.148 |

Δ dương là tệ hơn. Cả bốn ô OOF4 đều tệ hơn ở cả ba nhánh (C10 / C11: +0.45 … +1.38; C12: +0.16 … +0.40).

**Luật §4:** không nhánh nào "có lợi" → **KHÔNG ĐẠT**. Thay InfoNCE bằng InfoLOOB / CLOOB (có Hopfield) làm luồng LPCA đứng riêng tệ đi 5–6 EER và hệ H7 tệ đi 0.8; trộn nửa InfoNCE (C12) giảm thiệt hại nhưng vẫn không có lợi.

**Dự đoán:** P1 sai (C10, C11 có |Δ| > 0.3, theo hướng có hại; chỉ C12 < 0.3), P2 đúng (C10 `lpca` +5.11), P3 đúng (C12 tốt nhất trong ba nhánh).

Câu cho bài: "Thay InfoNCE bằng InfoLOOB hoặc CLOOB trong bộ chiếu tương phản làm hệ tệ hơn (+0.83 OOF4, CI không chứa 0); InfoNCE giữ nguyên." Hệ không đổi.
