# ISREV-01: hai phân tích bổ sung cho bài P2 theo một lượt đọc phản biện (13/12/2026)

Ghi 13/12/2026, **trước khi tính** (riêng phần A có một khai báo ở §2.4). Nguồn: lượt đọc phản biện người dùng dán 13/12, vấn đề 1 (trùng danh tính) và vấn đề 2 (đa so sánh). Chỉ phân tích lại điểm đã có;
không học thêm mô hình nào, không đụng dev / Evaluation của cuộc thi.

## 1. Câu hỏi

- **A (đa so sánh).** Bảng bỏ một nhóm của bài có 7 phép so trên mỗi thước đo, nhãn chưa hiệu chỉnh. Hai cosine chính
  còn là "detectable loss" sau hiệu chỉnh trên 7 phép so không?
- **B (trùng danh tính).** Bài mới chỉ bỏ các cặp chấm có người bị cờ. Người chấm hỏi: nếu bỏ 74 người phụ bị cờ
  khỏi **tập học** rồi học lại đầu thì kết quả cốt lõi có đổi không? Hai đầu chính đã được học lại như vậy trong
  [ISPA-FACTOR-01](../ISPA-FACTOR-01/README.md) (nhánh IF0 cho ISPA, L0x cho LPCA, khoá `AUX_EXCLUDE`), nhưng bài chỉ
  báo mức đổi của cả hệ khi thay từng đầu một. Phần B thay **cả hai đầu cùng lúc** và tính lại phép bỏ nhóm, phép chỉ
  giữ và hai tỉ số.

## 2. Phần A: hiệu chỉnh đa so sánh cho 7 phép bỏ nhóm

1. **Đầu vào:** `Experiment/REVSTAT-01/out/revstat.json`, khoá `face["nest drop <nhóm>"][<thước đo>]["p2"]`: giá trị p
   hai phía từ 10 000 lần rút theo người mặt (seed 1), cùng bộ rút với Bảng 2 của bài (thủ tục lồng).
   p = 2 · min(P(Δ* ≤ 0), P(Δ* ≥ 0)); giá trị 0 thay bằng sàn 2 / (N + 1).
2. **Họ phép so:** 7 phép bỏ nhóm của một thước đo (hai họ: M_OOF4, M_MAV). Báo thêm họ gộp 14 phép so (mô tả).
3. **Cách hiệu chỉnh:** Holm (step-down) và Benjamini–Hochberg, mức 0.05. Hai cách này là đề xuất của người chấm
   ("Holm hoặc BH cho 7 removal comparisons"); báo cả hai, không thử cách thứ ba.
4. **Khai báo:** các giá trị p chưa hiệu chỉnh đã nằm sẵn trong `revstat.json`. Tôi đã đọc chúng và nhẩm kết quả Holm /
   BH **trước khi** viết mục này (LPCA trên M_OOF4 và ISPA trên M_MAV còn; ISPA trên M_OOF4 và LPCA trên M_MAV không
   còn). Vì vậy phần A không phải phân tích ghi trước; bài phải gọi nó là kiểm độ nhạy thêm sau khi đã biết nhãn chưa
   hiệu chỉnh.
5. **Luật đọc:** một phép bỏ nhóm "giữ nhãn loss sau hiệu chỉnh" khi nhãn chưa hiệu chỉnh là loss và p đã hiệu chỉnh
   < 0.05. Nhãn equivalent / inconclusive không đổi (hiệu chỉnh chỉ có thể gỡ nhãn loss).
6. **Luật đưa vào bài:** báo kết quả đúng như tính được, kể cả khi một cosine chính mất nhãn trên một thước đo. Phân
   tích chính (nhãn chưa hiệu chỉnh, biên δ = 0.3) giữ nguyên như thiết kế. Câu "Labels in Tables 2 and 3 are not
   adjusted" ở Limitations thay bằng kết quả cụ thể.
7. **Ngoài phạm vi:** Bảng bộ trộn (F1–F7) không có nhãn loss nào về EER nên hiệu chỉnh không đổi gì. Nhãn C_llr của
   F1 / F2 / F4 không có giá trị p lưu sẵn (`CALIB-01/out/calib.json` chỉ có khoảng); bài ghi rõ các nhãn đó chưa hiệu
   chỉnh. 48 nhánh và 21 tương tác đã có BH trong bài.

## 3. Phần B: kết quả cốt lõi khi hai đầu chính học lại không có người phụ bị cờ

1. **Hệ sạch H7s^x:** như H7s, nhưng ba luồng của LPCA (cosine, hai log-norm) lấy từ nhánh **L0x** và cosine của
   ISPA lấy từ nhánh **IF0**. Hai nhánh này học theo công thức tham chiếu, chỉ bỏ 74 người phụ bị cờ khỏi kho phụ.
   Các luồng XALL, T3, CCA và tuổi giữ nguyên (đầu XALL / T3 và adapter CLIP **không** học lại).
2. **Thủ tục:** học chéo (cross-fitted): bộ trộn của fold k học trên điểm ngoài fold của bốn fold còn lại. Không có
   bản lồng vì chưa có lượt học lại trên fold trong cho cặp nhánh này. Mốc so là trò chơi học chéo của hệ tham chiếu
   (`SUBSET-01` + `CONDBASE-01`), không phải bảng lồng của bài.
3. **Trò chơi:** như CONDBASE-01 (tập con làm rỗng một logit thì logit đó còn biến điều kiện). Chỉ cần 17 tập con cho
   mỗi hệ: đủ, 7 tập bỏ một nhóm, 7 tập một nhóm, cặp {LPCA, ISPA}, rỗng.
4. **Đại lượng** trên M_OOF4 và M_MAV, 10 000 lần rút theo người mặt (seed 1, lớp `Boot` của notebook 32), ước lượng
   EER `official`, nhãn với δ = 0.3:
   - B1: Δ_sys = M(H7s^x) − M(H7s).
   - B2: Δ_LOO^x(g) = M(H7s^x bỏ g) − M(H7s^x) cho 7 nhóm; cùng đại lượng của hệ tham chiếu trên cùng bộ rút.
   - B3: R_alone^x = Σ_g v^x({g}) / v^x(N) và R_rem^x = Σ_g Δ_LOO^x(g) / v^x(N), khoảng phân vị 95 %.
   - B4: Δ_keep^x({LPCA, ISPA}) = M(cặp^x) − M(H7s^x).
5. **Kiểm nối dây (dừng nếu trượt):** cột "đủ" và 7 cột bỏ một nhóm của hệ tham chiếu dựng lại trong script trùng
   `SUBSET-01/out/subsets_oof.parquet` tới 1e-9; thứ tự cặp của bảng sạch trùng bảng gốc; thư mục nhánh được chọn in ra.
6. **Luật đọc (ghi trước):**
   - "Phép bỏ cosine chính giữ nguyên": nhãn của Δ_LOO^x(LPCA) và Δ_LOO^x(ISPA) trùng nhãn học chéo của hệ tham chiếu
     trên cả hai thước đo.
   - "Hai tỉ số giữ nguyên chiều": khoảng 95 % của R_alone^x nằm trên 1 và của R_rem^x nằm dưới 1 trên cả hai thước đo.
   - "Cặp giữ nguyên": nhãn của Δ_keep^x(cặp) trùng nhãn học chéo của hệ tham chiếu trên cả hai thước đo.
   - Bài chỉ được viết "các phát hiện cốt lõi giữ nguyên khi học lại hai đầu chính không có người bị cờ" nếu cả ba
     điều trên đạt. Trượt điều nào thì bài nêu đúng điều đó đổi thế nào, không viết câu chung.
7. **Không khẳng định:** trùng danh tính ở các đầu XALL / T3, adapter CLIP và ở dữ liệu pretrain của encoder không gỡ
   trong phân tích này. Rà trùng chỉ dựa trên độ giống của tâm VGG-Face, nên "người bị cờ" là người **nghi** trùng.
8. **Đã thấy trước khi ghi luật:** mức đổi của hệ khi thay từng đầu một (IF0 − IF0f +0.03 / +0.07, L0x − L00
   −0.08 / −0.04 trên M_MAV / M_OOF4), bốn nhãn đổi khi bỏ cặp có người bị cờ. **Chưa thấy:** bất cứ đại lượng nào của
   hệ thay cả hai đầu.
9. **Dự đoán:** |Δ_sys| < 0.15 trên cả hai thước đo; nhãn bỏ LPCA / ISPA trùng hệ tham chiếu; R_alone^x trong
   khoảng 2.6–3.1 và R_rem^x trong khoảng 0.14–0.25.

## 4. Chạy

```bash
PYTHONIOENCODING=utf-8 python Experiment/ISREV-01/run.py A      # vài giây
PYTHONIOENCODING=utf-8 python Experiment/ISREV-01/run.py B      # máy; dự tính 10–15 phút, thực tế 39 phút (34 cột × 10 000 lần rút)
```

Cần `E:/FLAG2027_r01_outputs` và `E:/FLAG2027_r01_score_root` (như `ISPA-FACTOR-01/score.py`). Ra `out/isrev_A.json`,
`out/isrev_B.json`, `report.txt`.

## 5. Kết quả

### 5.1 Phần A (13/12/2026; `out/report_A.txt`, `out/isrev_A.json`)

p hai phía từ 10 000 lần rút theo người mặt, thủ tục lồng. Năm nhóm còn lại có p đã hiệu chỉnh ≥ 0.68 trên cả hai
thước đo.

| Thước đo | Nhóm | Δ | CI95 | Nhãn chưa hiệu chỉnh | p | Holm | BH | Còn là loss? |
|---|---|---|---|---|---|---|---|---|
| M_OOF4 | LPCA | +1.20 | [+0.68, +1.72] | loss | 0.0002 | 0.0014 | 0.0014 | có |
| M_OOF4 | ISPA | +0.73 | [+0.10, +1.36] | loss | 0.0204 | 0.12 | 0.07 | **không** |
| M_MAV | LPCA | +0.77 | [+0.12, +1.46] | loss | 0.0202 | 0.12 | 0.07 | **không** |
| M_MAV | ISPA | +0.97 | [+0.47, +1.53] | loss | 0.0002 | 0.0014 | 0.0014 | có |

- Gộp 14 phép so của hai thước đo cho cùng kết cục (Holm 0.0028 và 0.24; BH 0.0014 và 0.07).
- **Đọc theo luật:** sau Holm hay BH, mỗi cosine chính chỉ giữ nhãn loss trên một thước đo: LPCA trên M_OOF4, ISPA trên
  M_MAV. Hai nhãn bị gỡ (ISPA trên M_OOF4, LPCA trên M_MAV) cũng chính là hai nhãn có khoảng dyadic và per-person chứa
  0 trong bài, nên hai kiểm độc lập chỉ cùng một chỗ yếu.
- **Vào bài:** Bảng 2 đánh dấu ‡ hai ô đó; mục 6.1, câu trả lời RQ1, Limitations và Conclusion nêu đúng kết cục này.
  Bài ghi rõ phép hiệu chỉnh được thêm sau khi đã biết nhãn chưa hiệu chỉnh.

### 5.2 Phần B (13/12/2026; `out/report_B.txt`, `out/isrev_B.json`; máy, 2 320 s)

Thư mục nhánh: IF0 = `<account>__flag-2027-ifac-if0/abl_IF0`, L0x = `<account>__flag-2027-ifac-l0x/abl_L0x`.
Kiểm nối dây: lệch 0 so với `SUBSET-01` / `CONDBASE-01`; bộ rút trùng `REVSTAT-01` (Δ lệch 0, CI lệch 0.000). Mọi số
dưới đây là **học chéo**, 10 000 lần rút theo người mặt.

| Đại lượng | M_OOF4, tham chiếu | M_OOF4, hệ sạch | M_MAV, tham chiếu | M_MAV, hệ sạch |
|---|---|---|---|---|
| M (%) | 21.15 | 21.20 | 24.79 | 24.80 |
| B1 Δ_sys (sạch − tham chiếu) | | +0.05 [−0.13, +0.24] equivalent | | +0.01 [−0.21, +0.22] equivalent |
| B2 bỏ LPCA | +1.15 [+0.65, +1.75] loss | +1.20 [+0.69, +1.70] loss | +0.79 [+0.12, +1.54] loss | +0.91 [+0.23, +1.64] loss |
| B2 bỏ ISPA | +0.60 [−0.01, +1.22] **inconclusive** | +0.64 [+0.06, +1.27] **loss** | +0.97 [+0.45, +1.51] loss | +1.06 [+0.50, +1.53] loss |
| B3 R_alone | 2.85 [2.56, 3.12] | 2.85 [2.57, 3.14] | 3.01 [2.75, 3.23] | 3.00 [2.73, 3.22] |
| B3 R_rem | 0.19 [0.10, 0.26] | 0.20 [0.11, 0.28] | 0.15 [0.08, 0.24] | 0.18 [0.10, 0.26] |
| B4 cặp {LPCA, ISPA} − đủ | +0.12 [−0.28, +0.75] inconclusive | +0.25 [−0.23, +0.83] inconclusive | −0.10 [−0.47, +0.31] inconclusive | −0.05 [−0.41, +0.35] inconclusive |

Năm nhóm còn lại: nhãn giữ nguyên, trừ điểm tuổi trên M_OOF4 (equivalent → inconclusive, +0.13 → +0.20).

**Đọc theo luật §3.6.**
- "Hai tỉ số giữ nguyên chiều": **đạt** (mọi khoảng của R_alone^x trên 1, của R_rem^x dưới 1).
- "Cặp giữ nguyên": **đạt** (inconclusive ở cả hai hệ, cả hai thước đo).
- "Phép bỏ cosine chính giữ nguyên": **không đạt**. Một trong bốn nhãn đổi: bỏ ISPA trên M_OOF4 từ inconclusive
  thành loss (ước lượng +0.60 → +0.64; cận dưới khoảng từ −0.01 lên +0.06). Ba nhãn kia là loss ở cả hai hệ.
- Vì một điều không đạt, bài **không** viết câu chung "các phát hiện cốt lõi giữ nguyên". Bài nêu đúng: Δ_sys tương
  đương trên cả hai thước đo; hai tỉ số 2.85 và 0.20 trên M_OOF4; một nhãn đổi (bỏ ISPA trên M_OOF4 thành loss).

**So với dự đoán §3.9.** |Δ_sys| < 0.15: đúng (0.05, 0.01). Nhãn bỏ LPCA / ISPA trùng hệ tham chiếu: **sai** ở một ô
(ISPA trên M_OOF4; chiều đổi là về phía nhãn của phân tích chính bằng thủ tục lồng). R_alone^x trong 2.6–3.1: đúng.
R_rem^x trong 0.14–0.25: đúng.

**Giới hạn.** Chỉ có bản học chéo (không có lượt lồng cho cặp nhánh này). Đầu XALL / T3 và adapter CLIP không học lại.
Rà trùng chỉ dựa trên độ giống tâm VGG-Face. Không gỡ được trùng với dữ liệu pretrain của encoder.

**Vào bài.** bản ngắn mục 6.5 đoạn "Identity overlap"; bản dài mục "Robustness of the ablation findings" đoạn
"Identity overlap". Macro `\tkOx…` sinh bởi `paper/p2_analysis/make_strengthen.py: isrev()` (có assert cho đúng kết
cục này).
