# ABL-01: ablation mọi thành phần của ba hệ IC-Fusion trên split REPRO-01

Ngày ghi luật: 27/11/2026, **trước khi có bất kỳ kết quả nào** của dòng 6–8 REPRO-01 (đợt 3–5 chưa chạy). Trạng thái: **người dùng duyệt hết (27/11, mức A, B, D)**; notebook và lượt chạy ở mục 11 (ghi thêm, trước khi có kết quả).

Người yêu cầu (27/11): "chuẩn bị cho tôi kế hoạch ablation study cho mọi thành phần trong cả 3 hệ, hoặc làm sao đó giúp tôi đánh giá được đóng góp của từng phương pháp từng kỹ thuật đã sử dụng để tôi phát hiện ra điểm có thể khai thác … với ablation ta có thể viết 1 paper khi có kết quả."

## 1. Ba hệ và câu hỏi

"Ba hệ" hiểu là ba dòng đề xuất của bảng REPRO-01 (người dùng sửa nếu ý khác):

| Hệ | Dòng REPRO-01 | Notebook | Thành phần |
|---|---|---|---|
| H6 IC-Fusion (Lightweight) | 6 | 20 | LPCA (bộ chiếu RFX) + bộ trộn RFX |
| H7 IC-Fusion (Full) | 7 | 23 | F1s′ (CAIF trên 7 luồng XALL / T3 / CA) + logit RFX, 1 : 1 |
| H8 Ours tuned | 8 | 30 | như H7, C của bộ trộn và tỉ lệ RFX chọn trên OOF |

Ba hệ dùng chung linh kiện, nên ablation làm theo **linh kiện**, và mỗi nhánh báo số của cả ba hệ. Câu hỏi cho từng linh kiện: bỏ nó đi (hoặc thay bằng bản đơn giản hơn) thì EER đổi bao nhiêu, ở ô nào, và đóng góp đó là riêng hay trùng với linh kiện khác.

Cây linh kiện:

- **Tầng 0, encoder đông cứng.** Mặt: CLIP-L (`clip`), ImageBind (`imagebind`), FaRL ep16 (`farl16`), VGG-Face (`vggface`), tuổi mặt. Giọng: SimAM (`sam`), ResNet221 (`r221`), ECAPA của BTC (`ecapa_btc`), Whisper, ResNet293 (`rn293`), ECAPA1024, SimAM-ResNet100 hai bản (`sam100p`, `sam100f`), ImageBind audio, w2v2 tuổi / giới.
- **Tầng 1, adapter có học.** C5s (LoRA r16 trên CLIP-L, học trên người phụ → `clipc5s`), C1 (LoRA r8 trên ImageBind audio, khoá video đã sửa → `imagebind_c1`).
- **Tầng 2, đầu học.**
  - LPCA / RFX: mặt `[clip | imagebind | clipc5s]` 2 560 chiều, giọng `[sam | r221 | ecapa_btc | whisper | rn293 | ecapa1024]` 2 432 chiều → LayerNorm → dropout (0.8 / 0.5) → tuyến tính 512; InfoNCE τ 0.05, 512 người mỗi bước, 3 000 bước, gần 19 nghìn người phụ; số hạng cùng giới v4 (32 người, trọng số 0.5); 3 seed.
  - ISPA / CA: mặt `[farl16 | clipc5s]`, giọng `[sam100p | sam100f | rn293 | ecapa1024]`; nguyên mẫu danh tính chung hai phía, AAM (biên 0.1, hệ số 30); tương phản có giám sát chéo phía (`W_CON` 0.5); kéo trung bình mặt về trung bình giọng (`W_PROTO` 0.6); tương phản trong giới (`W_SAME_GENDER` 0.5); lô cân giới 32 + 32; lịch nhiệt độ 0.2 → 0.1 từ 40 %; dropout 0.55 / 0.45; nguồn phụ có nguyên mẫu riêng (`AUX_IDS` 128, `AUX_WEIGHT` 1.0); `MAV_CAP` 150; 10 seed; z-score theo hằng số v4.
  - XALL: VGG-Face (PCA 256) + ECAPA-BTC, MLP 512 → 128, InfoNCE nhiều dương P32 × K8, 5 seed; CCA 4 chiều.
  - T3: `[farl16 | clip]` × `[sam100p | sam100f]`, P512 × K2, có VoxCeleb2, 3 seed; CCA.
- **Tầng 3, luồng điểm.** RFX: `lpca` (cos), `rfx_nf`, `rfx_nv` (log độ dài vector), `rfx_ib` (ImageBind mặt với ImageBind audio + C1), `rfx_age`. F1: `xall_deep`, `xall_cca`, `xall_ib` (ImageBind thô), `xall_age`, `t3_deep`, `t3_cca`, `ca`.
- **Tầng 4, trộn.** Bộ trộn RFX: logistic theo protocol, ô ng có tích luồng × điều kiện (4 điều kiện giới). CAIF của F1s′: logistic 55 cột (7 luồng, 6 điều kiện giới / tuổi, 42 tích), C = 1. Tổng logit F1s′ + RFX 1 : 1. H8 chỉnh C ∈ {0.01, 0.1, 1, 10} × tỉ lệ RFX ∈ {0.3 … 0.7} trên OOF4.
- **Dữ liệu học.** 196 người có nhãn (v4 56, MAV v1 56, MAV v2 84) + người phụ VoxCeleb2, VoxBlink (dataset `flag2027-1354-traindev-p`).

## 2. Thước đo và thống kê

- **Thước đo chính: OOF4** = trung bình EER của 4 ô OOF (v4_en, en_ext × ng, g) trên người train, fold của notebook 09. Mọi kết luận lấy từ OOF.
- **Thước đo phụ: dev REPRO** (14 người v4, 14 người MAV v1 nói cả English và Urdu): 4 cột ng/En, g/En, ng/Ur, g/Ur và VAL4. Câu hỏi về ngôn ngữ chưa nghe **chỉ** đo được ở dev, vì train không có Urdu; với 14 người, mọi kết luận ở cột Urdu chỉ là mô tả.
- Δ = EER(nhánh) − EER(đối chứng). Δ dương nghĩa là linh kiện có ích (bỏ đi thì tệ hơn).
- CI 95 % của Δ: bootstrap ghép cặp 1 000 lần theo người mặt, cùng mẫu cho mọi nhánh.
- **Sàn nhiễu seed**: chạy đối chứng hai lần với hai bộ seed khác nhau (L00 / L01, I00 / I01, mục 4). Tiền lệ: sàn seed thật của đầu CA là 0.142 (EDA-F1RISK).
- **Luật đọc (ghi trước):**
  - "có đóng góp": CI 95 % của Δ không chứa 0 **và** |Δ| > 2 × sàn seed;
  - "không đóng góp": CI 95 % nằm trọn trong ±0.3 EER;
  - còn lại: "chưa kết luận".
- **Đa so sánh:** khoảng 50 nhánh. Kết luận chính chỉ cho 9 giả thuyết H1–H9 (mục 6), hiệu chỉnh Holm trên 9 giả thuyết đó. Các nhánh khác chỉ mô tả, dùng để tìm hướng.
- **Không chọn gì trên dev.** H8 của mỗi nhánh chỉnh lại C và tỉ lệ RFX trên OOF của chính nhánh đó (so bản đã chỉnh với bản đã chỉnh, CLAUDE.md §4.7), rồi chấm dev một lần.

## 3. Mức A: phân tích trên điểm, không học lại (CPU)

Đọc bảng luồng của đợt 3 (`streams_rfx_*`, `streams_ca_*`, `streams_f1_*`). Notebook mới `31_ablation_diem` (Kaggle CPU, khoảng 30–60 phút). Chạy được ngay khi relay `streams` có, tối 27/11.

| ID | Phân tích | Cách làm | Trả lời |
|---|---|---|---|
| A1 | Bỏ một / thêm một theo nhóm luồng | 8 nhóm: ISPA (`ca`), LPCA (`lpca`), độ dài vector (`rfx_nf`, `rfx_nv`), XALL sâu, T3 sâu, CCA (`xall_cca`, `t3_cca`), ImageBind (`xall_ib`, `rfx_ib`), tuổi (`xall_age`, `rfx_age`); học lại bộ trộn cho mỗi tập, giữ đúng cấu trúc từng hệ | đóng góp riêng (bỏ một) và đóng góp đứng riêng (thêm một) |
| A2 | Shapley chính xác | 2⁸ = 256 tập con, mỗi tập dựng đúng cấu trúc H7 / H8 (F1s′ trên phần F1, bộ trộn RFX trên phần RFX, cộng logit); giá trị = −EER từng ô; CI bằng bootstrap phần chấm điểm (mô hình học một lần mỗi tập) | chia công bằng phần lợi khi các luồng trùng thông tin; chỉ số tương tác ISPA × LPCA |
| A3 | Điều kiện | không điều kiện / điều kiện là cột / CAIF, cho cả ba hệ; bỏ từng điều kiện trong 6; thay giới đoán bằng giới thật từ nhãn (chỉ để chẩn đoán, không dùng được ở test) | CAIF giúp ở đâu; trần của cổng giới |
| A4 | Bộ trộn | lưới C; tỉ lệ RFX; bộ trộn RFX chung hay theo protocol; bỏ tích ở bộ trộn RFX; `rfx_ib` (C1) thay bằng `xall_ib` (ImageBind thô) | độ nhạy của tầng trộn; LoRA C1 có đáng giữ ở mức hệ không |
| A5 | Bổ trợ | Spearman giữa mọi cặp luồng, tách cặp đúng / cặp sai; tỉ lệ cùng sai ở ngưỡng EER; oracle chọn luồng tốt nhất cho từng cặp (chỉ để chẩn đoán trần) | linh kiện nào thừa; tầng trộn còn dư địa không |
| A6 | Số seed | CA: 1 / 3 / 5 / 10 seed trên dev (cột `ca_s*` đã có); OOF và RFX cần bản vá lưu điểm từng seed (mục 4) | lợi của ensemble seed đã bão hoà chưa |
| A7 | Phân tầng lỗi | EER và tỉ lệ lỗi theo ô, giới, chênh tuổi đoán, độ dài clip nếu có | lỗi tập trung ở đâu |

Mức C (khung ISPA + LPCA + CAIF, notebook 30: 10 nhánh, kiểm bổ trợ, kiểm CAIF) đã nằm trong đợt 4 và được đưa nguyên vào báo cáo.

## 4. Mức B: học lại có bật / tắt linh kiện (GPU)

### 4.1 Bản vá cần làm trước

- Notebook 20, 21, 22 nhận biến môi trường `ABL` (JSON) đè lên khối Cấu hình, và `ABL_TAG` cho tên file ra (`streams_rfx_<tag>_oof.csv` …). Không đặt `ABL` thì đường mặc định không đổi. Kiểm bằng smoke: bảng luồng có / không bản vá phải trùng nhau.
- Khoá mới: danh sách khối mặt / giọng; nguồn phụ và tỉ lệ người phụ (rút theo người, seed cố định); các trọng số loss, có thêm `W_AAM` cho CA; tắt lô cân giới; nhiệt độ cố định; bộ seed.
- Lưu điểm OOF và dev **từng seed** cho RFX và CA (phục vụ A6).
- Mỗi nhánh chỉ đổi một đầu học; hai đầu còn lại lấy luồng đối chứng của đợt 3, nên H6 / H7 / H8 của nhánh tính lại được bằng CPU.

### 4.2 Nhánh LPCA (notebook 20; khoảng 0.5 GPU-h mỗi nhánh)

| ID | Thay đổi | Câu hỏi |
|---|---|---|
| L00 | đối chứng chạy lại, seed 1, 2, 3 | nhiễu GPU so với đợt 3 |
| L01 | đối chứng, seed 4, 5, 6 | sàn seed |
| L10–L12 | bỏ `clip` / `imagebind` / `clipc5s` | khối mặt nào gánh |
| L20–L25 | bỏ `sam` / `r221` / `ecapa_btc` / `whisper` / `rn293` / `ecapa1024` | khối giọng nào gánh |
| L26 | bỏ `rn293` + `ecapa1024` | phần thêm của FACTOR-01 phía giọng |
| L27 | bỏ `clipc5s`, `rn293`, `ecapa1024` (về công thức RFS) | RFS so với RFX |
| L30 | không người phụ (chỉ 196 người có nhãn) | quy mô danh tính |
| L31 / L32 | chỉ VoxCeleb2 / chỉ VoxBlink | nguồn phụ nào có giá trị |
| L33 / L34 | 10 % / 30 % người phụ | đường cong quy mô (cùng L00 = 100 %, L30 = 0 %) |
| L40 | bỏ số hạng cùng giới v4 | số hạng này có giúp ô g không |
| L41 | 128 người mỗi bước (thay 512) | số mẫu âm trong lô |
| L42 | dropout mặt 0.5 (thay 0.8) | điều chuẩn phía mặt |
| L43 | τ 0.1 (thay 0.05) | nhiệt độ |

22 nhánh, khoảng 11 GPU-h.

### 4.3 Nhánh ISPA (notebook 21; 5 seed mỗi nhánh, ước 0.7 GPU-h; thực tế ≈ 3.3 GPU-h, ghi thêm 27/11 22:45 trước khi có kết quả nhánh I)

Mọi nhánh CA chạy 5 seed để giảm chi phí; đối chứng cũng 5 seed. I00 + I01 gộp lại chính là bộ 10 seed gốc, dùng làm kiểm khớp với đợt 3.

| ID | Thay đổi | Câu hỏi |
|---|---|---|
| I00 / I01 | đối chứng seed 0–4 / 5–9 | sàn seed; khớp 10 seed |
| I10 | `W_CON` = 0 | tương phản chéo phía |
| I11 | `W_PROTO` = 0 | kéo trung bình mặt về giọng |
| I12 | `W_SAME_GENDER` = 0 | tương phản trong giới |
| I13 | lô ngẫu nhiên, không cân giới | lô cân giới |
| I14 | nhiệt độ cố định 0.1 (bỏ lịch T) | lịch nhiệt độ |
| I15 | biên AAM = 0 | biên góc |
| I16 | `W_AAM` = 0, `W_CON` = 1 (bỏ nguyên mẫu danh tính) | giám sát danh tính so với chỉ tương phản |
| I20 | `AUX_WEIGHT` = 0 (không người phụ) | người phụ trong CA |
| I21 / I22 | chỉ VoxCeleb2 / chỉ VoxBlink | nguồn phụ |
| I23 | `AUX_IDS` 32 (thay 128) | số danh tính phụ mỗi bước |
| I30 | bỏ `farl16` | khối mặt FaRL |
| I31 | `clipc5s` thay bằng `clip` gốc | adapter C5s |
| I32 | bỏ `sam100p` + `sam100f` | SimAM-ResNet100 |
| I33 | bỏ `rn293` + `ecapa1024` | ResNet293 ‖ ECAPA1024 |
| I40 | bỏ `MAV_CAP` | giới hạn hàng mỗi người MAV |
| I41 | dropout 0 | điều chuẩn |

19 nhánh, khoảng 14 GPU-h.

### 4.4 Nhánh XALL / T3 (notebook 22; khoảng 0.35 GPU-h)

| ID | Thay đổi | Câu hỏi |
|---|---|---|
| X00 | đối chứng chạy lại | nhiễu |
| X20 | T3 không VoxCeleb2 | người phụ trong T3 |
| X21 / X22 | T3 mặt chỉ FaRL / chỉ CLIP-L | khối mặt của T3 |
| X23 | T3 giọng chỉ `sam100p` | hai bản SimAM |

5 nhánh, khoảng 2 GPU-h. Câu "XALL / T3 có cần không" trả lời ở A1 / A2, không cần học lại.

### 4.5 Ngoài phạm vi (ghi để khỏi làm lại)

- Học lại adapter C5s / C1 với công thức khác: 04 mất khoảng 8.5 GPU-h mỗi lượt. Đóng góp của adapter đo bằng thay thế (I31, A4).
- Số chiều không gian chung: FUSEDIM-01 / 02 đã cho thấy không phải đòn bẩy (±0.2, tương quan ≥ 0.993).

## 5. Mức D (đã duyệt 27/11): ô ngôn ngữ chưa nghe trên OOF

Điểm yếu lớn nhất của kế hoạch là câu hỏi Urdu chỉ đo trên 14 người. Người MAV v2 trong train có giọng Hindi trong zip gốc nhưng đã bị bỏ khỏi thư mục train. Nếu trích đặc trưng các file Hindi đó và **chỉ dùng để chấm** fold giữ ra (đầu học vẫn chỉ thấy English), ta có một ô OOF "chưa nghe" khoảng 84 người. Chi phí: một phiên bản dataset mới và trích 02 / 03 cho các file đó (ước 2–4 GPU-h). Hindi không phải Bengali nên không chạm luật lọc giọng.

## 6. Giả thuyết và dự đoán (ghi trước)

Tiền lệ lấy từ dự án gốc, đo trên validation SAFE-04 với dữ liệu khác, nên chỉ dùng cho chiều và cỡ thô.

| # | Giả thuyết | Dự đoán | Tiền lệ |
|---|---|---|---|
| H1 | LPCA sống nhờ quy mô người phụ | L30 làm H6 tệ hơn ≥ 3 EER OOF4; I20 chỉ +0.2…+0.5 ở H7 | RFX học gần như toàn bộ trên người phụ; DABL-01: cả kho phụ của đầu CC ≈ 0.2 |
| H2 | ISPA và LPCA bổ trợ nhau | bỏ một trong hai làm H8 tệ hơn; tương tác Shapley dương; Spearman cặp sai < 0.7 | EDA-3FAM-01: ρ(RFS, CA) 0.61 |
| H3 | luồng cũ (XALL, T3, CCA) phần lớn thừa | bỏ từng nhóm làm H7 đổi < 0.3; Shapley lớn hơn bỏ-một rõ rệt | hồi cứu P2: bỏ một stream, chỉ đầu CC có đóng góp rõ; T3S ρ 0.94 |
| H4 | ImageBind là phần bù lớn nhất ngoài hai đầu chính | nhóm ImageBind có Shapley lớn thứ ba | CLEAR-01 |
| H5 | adapter C5s có ích, C1 thì không ở mức hệ | I31 tệ hơn ≥ 0.3 ở ô g; `rfx_ib` → `xall_ib` đổi < 0.3 | CLEANTUNE-01: C5 +0.66; FACTOR-01 +0.37; LORAFIX-01 |
| H6 | CAIF giúp ô ng, không giúp ô g | CAIF − không điều kiện > 0 ở ng, trong ±0.3 ở g | CELLFE-01: cổng giới gần hoàn hảo, ô g không còn manh mối giới |
| H7 | công thức CA: lịch nhiệt độ và người phụ có ích nhỏ | I14 ≈ +0.25, I23 / I20 ≈ +0.1…+0.2; I12 tệ hơn ở ô g | CLEANTUNE-01 vòng 1: T +0.25, AIp +0.14 |
| H8 | người phụ đa ngôn ngữ giúp Urdu nhiều hơn English | Δ(Urdu) > Δ(English) cho L30, L32 | LOLO-01: phạt ngôn ngữ chưa nghe +0.68 |
| H9 | ensemble seed đã bão hoà | CA 10 so với 5 seed < 0.15 | EDA-F1RISK: sàn seed 0.142 |

## 7. Từ kết quả tới điểm khai thác (ghi trước)

| Kết quả | Hướng tiếp |
|---|---|
| đường cong người phụ còn dốc (30 → 100 % lợi ≥ 0.5) | thêm danh tính phụ sạch luật là đòn bẩy; bão hoà thì thôi đầu tư dữ liệu |
| linh kiện có bỏ-một ≈ 0 nhưng Shapley lớn | bỏ được; dựng một hệ gọn hơn (bản Lightweight mới) |
| linh kiện có bỏ-một lớn | nút thắt; đầu tư cải tiến linh kiện đó (encoder, loss) |
| trần giới thật − giới đoán ≥ 1.0 ở ô ng | cải thiện bộ đoán giới; nhỏ hơn thì bỏ hướng |
| oracle chọn luồng hơn bộ trộn ≥ 3 EER | trộn theo từng cặp (cổng, mixture-of-experts) còn dư địa; nhỏ thì tầng trộn đã hết dư địa (khớp CELLFE-01) |
| Δ(Urdu) ≫ Δ(English) ở một linh kiện | hướng tổng quát hoá ngôn ngữ; xác nhận bằng mức D |
| ensemble seed chưa bão hoà | thêm seed, rẻ |

## 8. Chi phí và lịch dự kiến

| Việc | Máy | Chi phí | Khi nào |
|---|---|---|---|
| notebook 31 (mức A) | Kaggle CPU | 30–60 phút | dựng trong ngày 27/11, chạy ngay sau relay `streams` (≈ 22:00–23:00) |
| bản vá 20 / 21 / 22 + smoke | máy + Kaggle CPU | dưới 1 giờ | sáng 28/11 |
| 46 nhánh mức B | Kaggle GPU | ≈ 27 GPU-h, rải khoảng 8 notebook, mỗi notebook 3–4 nhánh nối tiếp | sau khi quota reset 28/11 07:00; xong khoảng chiều 28/11 |
| notebook 32 (gom nhánh, tính H6 / H7 / H8 mỗi nhánh, bảng + hình) | Kaggle CPU | 30 phút | tối 28/11 |
| mức D | GPU + dataset mới | 2–4 GPU-h | chỉ khi người dùng duyệt |

Đẩy theo luật hiện hành: smoke và GPU song song, smoke hỏng thì xoá lượt GPU; ghi mốc vào docs/RUNS.md; cập nhật docs/DATASETS.md khi có dataset mới.

## 9. Khung paper

Tên tạm: *What matters in face–voice association under language shift? Ablating identity prototypes, large-scale pair contrast and condition-aware fusion.* Khoảng 4 trang + tham khảo.

1. Mở đầu: xác minh mặt–giọng khi ngôn ngữ test chưa nghe (FLAG 2027); câu hỏi: linh kiện nào thật sự mang lợi.
2. Thiết lập: split cố định (196 người có nhãn + khoảng 19 nghìn người phụ; validation 14 + 14 người, Urdu thay Bangla), OOF4, bootstrap ghép cặp theo người, sàn seed.
3. Hệ: ISPA, LPCA, CAIF; các baseline dòng 1–5.
4. Bảng chính REPRO-01 (dòng 1–8).
5. Ablation: tầng trộn (Shapley, bỏ-một; hình cột theo ô); encoder (bảng nhiệt linh kiện × ô); adapter; quy mô người phụ (đường cong); loss; điều kiện; seed.
6. Phân tích: heard so với unheard, ng so với g, bổ trợ (ma trận tương quan), trần oracle.
7. Kết luận và giới hạn: 14 người validation, Urdu chỉ là đại diện cho Bangla, một split.

## 10. Kết quả

Bản 28/11 06:40: [report.md](report.md), đủ 46 / 46 nhánh, mức A, mức B ở mức hệ và H1–H9 (notebook 31, `nammo0/flag-2027-r01-31-ablation`). Bảng mức hệ: [system_level.csv](system_level.csv); bảng mức đầu học (phụ): [head_level.csv](head_level.csv).

- **Tái lập:** notebook 31 dựng lại dòng 3, 6, 7, 8 từ bảng luồng, lệch tối đa 1.1 × 10⁻⁶ so với file điểm chính thức, VAL4 trùng; L00, X00, I00 + I01 trùng đợt 3 (Spearman 1.0000). Sàn seed ở mức hệ H7: RFX 0.125, đầu nguyên mẫu 0.065.
- **Mức B, đọc chính thức trên H7** (41 nhánh): 6 có ích, 13 không đóng góp, 22 chưa kết luận, không nhánh nào có hại; 20 nhánh đổi nhãn so với mức đầu học. Có ích: L30 không người phụ +1.38 (CI 0.72–2.06; H6 +3.58), L32 bỏ VoxCeleb2 khỏi LPCA +0.54, I20 đầu nguyên mẫu không người phụ +0.43, L27 +0.29, I22 bỏ VoxCeleb2 khỏi đầu nguyên mẫu +0.26, I10 bỏ tương phản +0.22. Đổi nhãn lớn: X20 +10.01 ở luồng T3 đứng riêng → −0.08 ở mức hệ; I12, I16 (có hại khi đứng riêng) → chưa kết luận; I21, I23, I11, X23 → không đóng góp.
- **Mức A:** Shapley OOF4 LPCA 6.18 > ISPA 5.42 > T3 sâu 4.59 > ImageBind 3.47 > CCA 3.06 > XALL sâu 2.90 > Tuổi 2.56 > LPCA-độ dài 0.79. Bỏ-một chỉ rõ ở LPCA (H7 +1.33, H8 +0.68). Tương tác âm ISPA × LPCA −0.70, ISPA × T3 sâu −0.68. Trần giới thật ở ô ng 0.32–0.59 (< 1.0). Lưới bộ trộn phẳng (chênh 0.03). Seed bão hoà.
- **H1–H9 (Holm):** ủng hộ H1 (+3.58) và H9 (−0.04, p tương đương 0.018); bác H2 (tương tác −0.70, hai đầu chồng nhau) và H4 (ImageBind hạng 4); H3 đúng chiều nhưng chưa chứng minh tương đương; H5, H6, H7, H8 không ủng hộ.
- **Điểm khai thác:** LPCA là nút thắt; người phụ VoxCeleb2 là đòn bẩy, số lượng đã bão hoà ở mức hệ; có thể dựng hệ gọn quanh LPCA + ISPA (cần ghi luật trước); bỏ hướng bộ đoán giới, chỉnh bộ trộn, thêm seed.

## 11. Ghi thêm 27/11 trưa (trước khi có bất kỳ kết quả nào của dòng 6–8 và của các nhánh)

**Người dùng (27/11):** "Duyệt hết, yêu cầu cuối cùng của tôi là có bản trình bày gồm mục tiêu, phương pháp, kỳ vọng, kết quả, nguyên nhân có kết quả đó (đưa ra nhiều nguyên nhân nhất có thể nghĩ tới hoặc đánh giá được) của từng phương pháp, kiểm chứng được tái lập." Sản phẩm cuối: một bản trình bày (artifact dạng slide) và `report.md` trong thư mục này. Mỗi phương pháp (dòng 1–8 của bảng và mỗi linh kiện của ablation) có đủ sáu mục: mục tiêu, phương pháp, kỳ vọng (dự đoán ở mục 6 hoặc tiền lệ), kết quả (OOF và dev, CI), nguyên nhân (chia hai loại: đã kiểm bằng số của notebook 31, và giả thuyết chưa kiểm), kiểm chứng tái lập (slug và phiên bản notebook, phiên bản dataset, seed, kết quả dựng lại từ bảng luồng).

**Mức D, cách làm:** `make_hindi.py` → dataset `ngnnguynchn/flag2027-r01-hindi-p` (riêng tư, chia nhóm; 8 124 file giọng Hindi của 84 người MAV v2 thuộc tập train, áp lọc F1 như train; 30 000 cặp thử ô `hi_ext`, fold của notebook 09, công thức cặp như 09, seed 2030). Đặc trưng: notebook 02 / 03 với `MANIFEST_NAME=MANIFEST_hi.csv` (split `hindi`, cắt mặt như MAV train), notebook 05 với `LORA_FROM=1` (nạp LoRA C1 đã học ở đợt 2, **không học lại**, chỉ trích `imagebind_c1`). Ba output gom vào relay `flag2027-r01-hindifeats-p`. Không đầu học và không bộ trộn nào học trên ô Hindi: 20 / 21 / 22 chỉ lấy hàng `split == "train"` để học; bộ trộn của 20 chỉ học trên `FUSER_CELLS = [v4_en, en_ext]`; 23 / 30 / 31 lọc OOF về hai ô đó trước khi học. Ô so khớp: `en_v2` = các cặp `en_ext` có giọng của người MAV v2; khoảng cách ngôn ngữ chưa nghe trên OOF = EER(hi_ext) − EER(en_v2) (cùng tập người, khác ngôn ngữ giọng).

**Mức B, gốc so sánh:** mọi nhánh so với đối chứng học lại cùng đợt có ô Hindi (L00, I00, X00), không so với đợt 3; đợt 3 so với các đối chứng là phép kiểm tái lập (cùng công thức, lượt GPU khác). I00 + I01 (seed 0–4 và 5–9) phải dựng lại bộ 10 seed của đợt 3. Sàn seed = |ΔOOF4 H7| của L01 − L00 và I01 − I00; thiếu thì dùng 0,142. Mỗi nhánh chỉ thay bảng luồng của đúng đầu học đó, hai đầu kia giữ đối chứng; H8 của nhánh chọn lại C và tỉ lệ RFX trên OOF của chính nhánh. Sổ nhánh: `arms.tsv` (46 nhánh, khoá `ABL` dạng JSON đè hằng số trong khối Cấu hình); đẩy bằng `kaggle/clean_nb/push_abl.py`; slug `flag-2027-r01-abl-<tag>`; output `abl_<TAG>/`, gom vào relay `flag2027-r01-abl-p`.

**Notebook 31 (`kaggle/clean_nb/src/31_ablation.py`, CPU):** dựng lại H6 / H7 / H8 từ bảng luồng bằng học chéo theo fold (bộ trộn của fold k học trên ô tiếng Anh của các fold khác); kiểm tái lập dòng 3, 6, 7, 8 so với file điểm chính thức (luôn trên bảng luồng của đợt 3); A1 / A2 trên 8 nhóm (bỏ một theo cả H7 và H8, thêm một, Shapley chính xác 256 tập theo cấu trúc H7, CI bootstrap 200 lần, tương tác từng cặp); A3 (không điều kiện / điều kiện là cột / CAIF, bỏ tích ở RFX, bỏ từng điều kiện, giới thật); A4 (lưới C × tỉ lệ RFX, RFX một bộ trộn chung, `rfx_ib` → `xall_ib`); A5 (Spearman cặp đúng / cặp sai; tỉ lệ cặp mọi luồng cùng sai và tỉ lệ cặp có luồng đúng mà H7 sai, ở ngưỡng EER từng luồng: đây là phép "oracle chọn luồng" của mục 3, đo bằng tỉ lệ lỗi thay cho EER); A6 (CA 1 … 10 seed, RFX 1 … 3 seed); A7 (chênh tuổi đoán; độ dài clip **bỏ** vì bảng luồng không có thời lượng); chẩn đoán từng dòng 1–8 (EER, AUC giới ở ô ng, g − ng, Urdu − English MAV, v4 − MAV, độ lệch seed); mức B với luật đọc mục 2; H1–H9 với p bootstrap hai phía (H3, H9: p tương đương) và hiệu chỉnh Holm trên các giả thuyết có dữ liệu. Smoke ở máy trên bảng luồng tổng hợp: chạy hết 12 cell.

**Phép kiểm chính của từng giả thuyết (cố định trước kết quả):** H1 ΔOOF4 H6 của L30; H2 tương tác ISPA × LPCA trên OOF4 (kèm bỏ một theo H8 và Spearman); H3 bỏ một từng nhóm XALL sâu / T3 sâu / CCA, tương đương ±0,3 (p = lớn nhất trong ba); H4 Shapley ImageBind > 0 và hạng 3; H5 Δ ô g (trung bình g/v4_en, g/en_ext) của I31; H6 Δ ô ng của "F1 không điều kiện"; H7 ΔOOF4 của I14; H8 (ΔUrdu − ΔEnglish) dev của L30; H9 CA 10 so với 5 seed, tương đương ±0,15.

**Smoke 27/11 12:10–12:25 (Kaggle CPU, đều COMPLETE):** 22 đường mặc định; 20 với `ABL={"FACE_BLOCKS": ["clip", "imagebind"]}`; 21 với `ABL={"FACE_BLOCKS": ["farl16", "clip"], "N_SEEDS": 2}`; 02-hi, 03-hi, 05-hi (`LORA_FROM`, nạp LoRA 1 200 bước / 5 527 người). Trước smoke, soát code bắt được một lỗi của bản vá 20 (biến vòng lặp từng seed đè lên dict hằng số), đã sửa; đợt 3 dùng bản đã sửa.
