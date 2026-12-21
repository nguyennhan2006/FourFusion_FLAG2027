# ACTORBOOT-01: bootstrap theo người cho cả hai vai

Ghi 01/12/2026, **trước khi chạy**. Nguồn: docs/PLAN_PHANBIEN_P2_2026-12-01.md §3 A2 (chép nguyên ở §1–§4). Phân tích độ nhạy cho bài P2 (ý #3 của bản phản biện), không phải cổng chọn hệ.

## 1. Câu hỏi

Các hiệu chính còn đứng khi rút một người một lần cho cả vai mặt lẫn vai giọng không?

## 2. Cách làm

Trọng số cặp là `d[f]·d[v]`, với cùng một lần rút `d` trên tập hợp người của ô.

**Hiệu chính, ghi trước:** bỏ LPCA (OOF4), bỏ ISPA (M_MAV), LPCA không người phụ (OOF4), Q1 (M_MAV), CLOOB và InfoLOOB (OOF4), bỏ khối Whisper (OOF4), bỏ ResNet293 + ECAPA1024 khỏi ISPA (M_MAV).

## 3. Luật đọc

- Hiệu **bền với giả định phụ thuộc** khi CI95 không chứa 0 theo cả ba cách rút: theo người mặt, dyadic, theo người.
- Ngược lại, gắn nhãn "phụ thuộc cách rút".
- Bài báo cả ba khoảng trong một bảng phụ hoặc trong chữ.

## 4. Dự đoán

Bỏ LPCA, LPCA không người phụ và Q1 bền; CLOOB và bỏ Whisper không bền (khoảng dyadic của chúng đã chạm 0).

## 5. Ghi thêm, trước khi có kết quả

- **Ánh xạ hiệu → cột điểm:** bỏ LPCA = H7s bỏ nhóm `lpca` so với H7s; bỏ ISPA = bỏ nhóm `ca`; LPCA không người phụ = L30 − L00; Q1 = IF2 − IF0; InfoLOOB = C10 − L00; CLOOB = C11 − L00; bỏ Whisper = L23 − L00; bỏ ResNet293 + ECAPA1024 khỏi ISPA = I33 − I00. Mỗi hiệu đọc trên đúng thước đo ghi trong ngoặc ở §2; thước đo kia báo kèm.
- **Bộ rút ở mức bảng, chung cho mọi ô:** mỗi lần rút là một vectơ đếm trên toàn bộ người của bảng OOF (hợp người mặt và người giọng; mã người có tiền tố nguồn, như `v4|<id>`), dùng chung cho mọi ô của thước đo. Lý do: ô ng và ô g của cùng nguồn có cùng người, rút độc lập theo ô làm khoảng hẹp đi. Cách này khác `paper/p2_analysis/dyad.py` (rút theo từng ô); nếu khoảng dyadic mới khác bản cũ thì bản mới thay bản cũ trong bài.
  - theo người mặt: đếm của lớp `Boot` notebook 32 (trùng bộ rút của `compute.py`);
  - dyadic: hai vectơ đếm độc lập `d1`, `d2` trên hợp người, trọng số `d1[f]·d2[v]`;
  - theo người: một vectơ `d`, trọng số `d[f]·d[v]`.
- 1 000 lần rút, seed 0 cho dyadic / theo người. Ước lượng EER là ước lượng chính do EERPIN-01 quyết định.

## 6. Kết quả (01/12, `run.py` 315 s ở máy; `out/actorboot.json`)

Bảng OOF 108 095 cặp, 196 người (hợp mặt và giọng). Ước lượng chính thức (EERPIN-01).

| Hiệu (thước đo) | Δ | theo người mặt | dyadic | theo người | Nhãn |
|---|---|---|---|---|---|
| bỏ LPCA (OOF4) | +1.15 | [0.64, 1.76] | [0.25, 2.16] | [0.28, 2.15] | bền |
| bỏ ISPA (M_MAV) | +0.97 | [0.49, 1.49] | [0.06, 1.92] | [0.09, 1.86] | bền |
| LPCA không người phụ, L30 (OOF4) | +1.74 | [0.92, 2.57] | [0.46, 2.98] | [0.57, 3.00] | bền |
| Q1 tỉ trọng người có nhãn, IF2 (M_MAV) | +1.03 | [0.55, 1.52] | [0.09, 1.98] | [0.20, 1.81] | bền |
| CLOOB, C11 (OOF4) | +0.90 | [0.27, 1.52] | [−0.12, 1.92] | [−0.05, 1.93] | phụ thuộc cách rút |
| InfoLOOB, C10 (OOF4) | +0.86 | [0.25, 1.50] | [−0.09, 1.93] | [−0.02, 1.91] | phụ thuộc cách rút |
| bỏ Whisper, L23 (OOF4) | +0.33 | [0.01, 0.57] | [−0.23, 0.74] | [−0.19, 0.74] | phụ thuộc cách rút |
| bỏ ResNet293 + ECAPA1024 khỏi ISPA, I33 (M_MAV) | +0.43 | [0.24, 0.61] | [0.08, 0.81] | [0.12, 0.72] | bền |

- **5/8 bền.** Trung vị tỉ số độ lệch chuẩn bootstrap so với rút theo người mặt: dyadic 1.74, theo người 1.64.
- **Dự đoán: đúng** (bỏ LPCA, L30, Q1 bền; CLOOB, bỏ Whisper không bền). Ngoài dự đoán: bỏ ISPA và I33 cũng bền.
- Khoảng dyadic mức bảng thay bản rút theo ô cũ của `dyad.py` trong bài (luật §5); `dyad.py` nay chỉ đọc `actorboot.json` và ghi `\dy…` / `\ay…`.
