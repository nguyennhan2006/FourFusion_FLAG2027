# ISPA-FACTOR-01: vì sao ISPA bù cho LPCA — dữ liệu, đầu vào hay ngôn ngữ

Ghi luật 29/11, **trước khi chạy**. Người dùng duyệt 29/11 ("duyệt, ghi luật cả 7 nhánh rồi làm tiếp, cho phép đẩy sau khi hoàn thiện"). Thay ISPA-LANG-01 (không chạy được: ISPA r01 chỉ học giọng tiếng Anh, LANGSRC-01 §2). Thí nghiệm cho nghiên cứu (KIEN_TRUC §5); không đổi hệ.

## 1. Câu hỏi

ISPA (`trCA`, notebook 21) và LPCA (`t3` / `nf` / `nv`, notebook 20) học trên cùng người có nhãn (chỉ clip tiếng Anh) và cùng kho người phụ (VoxCeleb2 + VoxBlink). Chúng khác nhau ở ba chỗ:

1. **Tỉ trọng người có nhãn trong lô.** LPCA rút 512 người đều trên khoảng 19 nghìn người, nên người có nhãn chỉ chiếm khoảng 0.8 % số hàng. ISPA có lô riêng 64 người có nhãn (128 hàng) bên cạnh 2 × 128 người phụ (512 hàng): 20 %.
2. **Khối encoder đầu vào.** ISPA dùng `[farl16, clipc5s] | [sam100p, sam100f, rn293, ecapa1024]`; LPCA dùng `[clip, imagebind, clipc5s] | [sam, r221, ecapa_btc, whisper, rn293, ecapa1024]`.
3. **Mục tiêu học.** ISPA dùng AAM + nguyên mẫu + tương phản có giám sát; LPCA dùng InfoNCE theo cặp.

Câu hỏi của người dùng: hai họ bù nhau vì **phân phối dữ liệu** khác (1) hay vì **thiên kiến quy nạp** khác (2, 3)? Thêm câu hỏi mở bằng bộ dữ liệu bonus: thấy giọng một ngôn ngữ khác tiếng Anh có giúp một ngôn ngữ **chưa nghe** khác không?

## 2. Bằng chứng có sẵn (ABL-01 mức B, đã biết trước khi ghi luật)

Nhánh của notebook 21 (5 seed), hiệu OOF4 của H7 so với hệ gốc (dương = thay đổi làm hệ tệ đi): bỏ người phụ (I20) +0.43; chỉ VoxBlink (I22) +0.26; bỏ tương phản có giám sát (I10) +0.22; bỏ mức cắt 150 hàng mỗi người MAV (I40, tức thêm khoảng 5 900 clip tiếng Anh và thêm số bước) −0.04, "không đóng góp". Sàn seed (I01 so với I00) 0.065. Chưa nhánh nào đổi tỉ trọng người có nhãn, đổi sang khối encoder của LPCA, hay thêm giọng ngôn ngữ khác.

## 3. Nhánh

**Bản 29/11 chiều (ghi thêm theo bản đánh giá thứ hai của người dùng, trước khi có kết quả; thay bảng 7 nhánh của bản sáng).** Ba thay đổi:

- Bỏ người phụ nghi trùng (§3b) khỏi mọi nhánh, nên cần nhánh kiểm nối dây riêng (IF0f, L0f) và tham chiếu mới (IF0, L0x).
- Nhánh dữ liệu ngôn ngữ đổi từ "thêm N hàng" sang **đổi giọng trong cùng người**. Lý do: không dựng được đối chứng tiếng Anh cùng danh tính cho bản "thêm hàng" (chỉ 9 / 56 người MAV v1 và 24 / 84 người MAV v2 có hàng tiếng Anh ngoài mức cắt 150), nên bản cũ lẫn lượng dữ liệu, danh tính và ngôn ngữ.
- Tách ba chế độ: chỉ tiếng Anh; tiếng Anh + Urdu, chấm tiếng Hindi chưa nghe; tiếng Anh + Hindi, chấm tiếng Hindi đã nghe (IF4b). IF4b không bao giờ dùng cho kết luận về ngôn ngữ chưa nghe.

Mọi nhánh notebook 21 chạy 5 seed (`N_SEEDS 5`, seed như I00), cùng fold, cùng bảng cặp thử, cùng số bước; notebook 20 chạy seed [1, 2, 3] như L00. Khoá mới (`AUX_EXCLUDE`, `MAIN_WEIGHT`, `SWAP_*`, `LAB_*`, `DIAG`) mặc định tắt; không đặt thì đường gốc không đổi, kể cả bộ sinh số. Bảng nhánh: `arms.tsv` (dựng bằng `make_arms.py` từ `out/aux_exclude.json`).

| Nhánh | Notebook | Khoá | Vai trò |
|---|---|---|---|
| **IF0f** | 21 | không | kiểm nối dây so với I00 |
| **IF0** | 21 | `AUX_EXCLUDE`, `DIAG` | tham chiếu của IF1, IF2, IF4\* |
| **IF1** | 21 | `AUX_EXCLUDE`; `FACE_BLOCKS`, `VOICE_BLOCKS` = khối của LPCA | yếu tố đầu vào |
| **IF2** | 21 | `AUX_EXCLUDE`, `DIAG`, `MAIN_WEIGHT 0.033` | yếu tố tỉ trọng người có nhãn |
| **IF4a** | 21 | `AUX_EXCLUDE`, `SWAP mavceleb_v1 / bonus` (giọng Urdu) | chế độ 2: thấy Urdu, chấm Hindi chưa nghe |
| **IF4cU** | 21 | `AUX_EXCLUDE`, `SWAP mavceleb_v1 / english_dup` | đối chứng tiếng Anh của IF4a |
| **IF4b** | 21 | `AUX_EXCLUDE`, `SWAP mavceleb_v2 / bonus` (giọng Hindi) | chế độ 3: đã nghe Hindi (mức trần) |
| **IF4cH** | 21 | `AUX_EXCLUDE`, `SWAP mavceleb_v2 / english_dup` | đối chứng tiếng Anh của IF4b |
| **L0f** | 20 | không | kiểm nối dây so với L00 |
| **L0x** | 20 | `AUX_EXCLUDE`, `DIAG` | tham chiếu của IF3 |
| **IF3** | 20 | `AUX_EXCLUDE`, `DIAG`, `LAB_PERSONS 128`, `LAB_WEIGHT 1.0` | chiều ngược của IF2 trên LPCA |

Chi tiết:

- **IF2, hệ số 0.033:** tỉ lệ odds của người có nhãn giữa LPCA và ISPA. LPCA: 157 / 19 082 = 0.82 % số hàng (157 người có nhãn mỗi fold học trên 157 + 18 925 người). ISPA: 128 / 640 = 20 %. (0.0082 / 0.9918) / (0.2 / 0.8) = 0.033. Đổi bằng trọng số loss thay vì cỡ lô để giữ nguyên số bước, cỡ lô, cân giới và số hàng đã thấy. Vì AdamW chuẩn hoá theo từng tham số, nguyên mẫu của người có nhãn vẫn học với tốc độ cũ; thứ bị đổi là phần của lô có nhãn trong gradient của **lớp chiếu dùng chung**. `DIAG` đo đúng phần đó (kiểm thao tác, §5).
- **IF3, 128 người:** đưa tỉ trọng người có nhãn của LPCA lên khoảng 20 % như ISPA (128 / (512 + 128)). Số hạng thêm dùng bộ sinh số riêng, nên lô chính giống hệt L0x; chỉ mặt nạ dropout đổi theo.
- **Đổi giọng (IF4):** với mỗi người p của nguồn (MAV v1 cho Urdu, MAV v2 cho Hindi), lấy s_p = min(số file bonus dùng được của p, số hàng giữ lại của p // 2). Chọn s_p hàng của p (seed 4001), giữ mặt, thay giọng:
  - `bonus`: bằng s_p file giọng Urdu (v1) hoặc Hindi (v2) khác nhau của chính p;
  - `english_dup`: bằng s_p giọng tiếng Anh khác nhau lấy từ các hàng còn lại của p.

  Hai chế độ rút cùng một chuỗi số nên đổi đúng cùng các hàng. Dự kiến: v1 khoảng 2 227 hàng của 56 người; v2 khoảng 3 059 hàng của 84 người (số thật ghi trong `swap_rows.csv` của từng nhánh). Hàng đổi giữ fold của người (assert trong notebook).

  | Cân bằng | IF0 | IF4a / IF4b | IF4cU / IF4cH |
  |---|---|---|---|
  | người, hàng, số bước, số hàng đã thấy | bằng nhau | bằng nhau | bằng nhau |
  | số file giọng khác nhau của nguồn | K | K | K − Σ s_p |
  | ngôn ngữ của s_p hàng | Anh | Urdu / Hindi | Anh (lặp) |
  | video giọng | gốc | thêm video Urdu / Hindi | ít hơn |
  | độ dài | ≈ 15 s | Urdu 15.4 s, Hindi 15.6 s | ≈ 15 s |

  Mọi giọng MAV cắt giữa 12 giây trước khi trích đặc trưng (như MAV train), nên độ dài vào mạng như nhau. Notebook in số video giọng trước / sau khi đổi.
- **Bộ dữ liệu bonus:**
  - Urdu: giọng tiếng Urdu của 56 người MAV v1 train trong zip MAV-Celeb v1 gốc, bỏ file có phiếu Bengali (`lid_drop`), tối đa 150 file mỗi người (seed 4100): 6 212 file. Dataset riêng tư `flag2027-r01-urdu-p` (`make_urdu.py`). Đặc trưng `sam100p, sam100f, rn293, ecapa1024` trích bằng notebook 03 (cắt 12 giây như giọng MAV train), relay `flag2027-r01-urdufeats-p`. Không người nào trong 14 người validation MAV v1 (assert).
  - Hindi: giọng tiếng Hindi của 84 người MAV v2 train (`flag2027-r01-hindi-p`, đặc trưng đã có ở `flag2027-r01-hindifeats-p`).
  - Sổ dữ liệu bonus `bonus_manifest.csv` (`make_bonus_manifest.py`): sample_id, person_id, identity_group, source, language, video_id, relpath, sha256, duration, fold, allowed_for_training, exclusion_reason; gồm cả file bị loại kèm lý do. Không sửa dataset r01 nào.
    - Ghi thêm 29/11 09:53 (dựng xong, trước mọi kết quả nhánh; `out/bonus_manifest_summary.txt`): Urdu 12 706 file / 70 người → dùng được 6 212 file / 56 người (25.98 h); loại 2 575 file của 14 người validation, 3 913 file vượt trần 150 (26 người), 6 file phiếu Bengali (5 người). Hindi 8 136 file / 84 người → dùng được 8 124 (33.08 h); loại 12 file phiếu Bengali. Phép kiểm khớp dataset (đủ relpath, sha256 trùng) đạt cả hai ngôn ngữ.
- **Không học trên ô chấm:** mô hình fold k chỉ học hàng của người các fold khác; ô hi_ext của fold k chấm người fold k. Bộ trộn của H7 không học trên hi_ext (như cũ).
- **Luật cuộc thi:** Urdu / Hindi / tiếng Anh của MAV-Celeb v1 / v2 là dữ liệu train chính thức; không giọng Bengali (lọc `lid_drop` + 58 file có phiếu Whisper); không dùng dev để học; dataset riêng tư. Thí nghiệm sau cuộc thi, tách khỏi hệ đã nộp; không dùng điểm Evaluation.

## 3b. Kiểm trước khi chạy (giai đoạn 0; ghi thêm 29/11 theo bản đánh giá thứ hai của người dùng, trước khi có kết quả)

- **Adapter (đọc code):** adapter mặt C5s (notebook 04) chỉ học trên người VoxCeleb2 / VoxBlink, nên sạch với OOF. **LoRA giọng C1 (notebook 05) học trên giọng VoxCeleb2 + MAV v1 / v2 của mọi fold, không theo fold**, nên luồng `ib` (nhóm ImageBind: `xall_ib`, `rfx_ib`) rò danh tính vào OOF ở các ô MAV (en_ext, en_v2, cả hi_ext vì LoRA đã học giọng tiếng Anh của chính người đó). Hệ quả: thước đo chính chuyển sang **H7s = H7 bỏ nhóm ImageBind** (không còn thành phần nào học trên người OOF); H7 đầy đủ chỉ để so với ABL-01. Phát hiện này cũng đặt lại câu "ImageBind có ích ở MAV, có hại ở v4" (KIEN_TRUC §2): có thể do rò.
- **Trùng danh tính người phụ – người có nhãn:** F3 của REPRO-01 chỉ gộp trùng bên trong v4 / MAV. Kiểm bằng `audit_overlap.py` (máy): tâm VGGFace của mỗi người (trung bình vector đã chuẩn hoá), cos giữa mỗi người có nhãn hoặc validation và mỗi người phụ; **nghi trùng khi cos ≥ 0.698** (đúng ngưỡng F3). Luật: không ai bị nghi → không đổi gì; có người bị nghi → người phụ đó bị bỏ khỏi kho học của **mọi** nhánh FACTOR (khoá `AUX_EXCLUDE`), kiểm nối dây IF0 − I00 vẫn dùng ngưỡng 0.3, và IF3 so với L00 ghi là giới hạn (L00 học với kho đầy đủ).
  - **Kết quả audit (29/11, `out/aux_overlap.csv`, `out/aux_exclude.json`):** 224 người có nhãn / validation, 21 287 người phụ. Cos lớn nhất của mỗi người có nhãn với người phụ: trung vị 0.63, p90 0.87, max 0.96. **77 cặp ≥ 0.698 (VoxCeleb2 72 cặp, VoxBlink 5): 74 người phụ, 51 người có nhãn** (cặp theo nguồn người có nhãn: MAV v2 45, v4 19, MAV v1 13; 1 / 28 người validation). Phân bố cos của cặp bị nghi có hai cụm: 41 cặp ở [0.698, 0.75) (nhiều khả năng là cực đại ngẫu nhiên trên 21 nghìn ứng viên) và 31 cặp ≥ 0.80 (nhiều khả năng cùng người). Theo luật trên: **74 người phụ vào `AUX_EXCLUDE` cho mọi nhánh FACTOR** (bỏ 0.4 % kho phụ). Số người bị nghi trong từng ô OOF r01: hi_ext 33 / 84, en_v2 40 / 140, en_ext 40 / 140, v4_en 10 / 56.
  - **Hệ quả cho số OOF cũ (ABL-01, TRANSPORT-01, LANGSRC-01, KIEN_TRUC):** mọi đầu học dùng kho phụ (ISPA, LPCA, và các luồng XALL / T3 / CCA học với VoxCeleb2) có thể đã thấy mặt / giọng của chính người fold chấm qua bản trùng trong kho phụ. Độ nhạy mô tả `leak_sens.py` (ghi trước khi chạy, không có cổng): G của ISPA / LPCA / ImageBind trên cặp chạm người bị nghi so với cặp sạch, ở hai ngưỡng 0.698 và 0.80; nếu G chạm − G sạch > 0 với CI loại 0 thì số cũ của thành phần đó được ghi là "có thể bị thổi lên".
  - **Kết quả độ nhạy (29/11, `out/leak_sens.txt`, `out/leak_sens.json`):** không ô nào, ở ngưỡng nào, có G chạm − G sạch với CI loại 0 (ISPA, LPCA, ImageBind × 8 ô × 2 ngưỡng). EER của H7 trên cặp chạm không thấp hơn đều đặn so với cặp sạch (ví dụ g/en_ext 28.47 so với 25.92 ở 0.698). Ở ngưỡng 0.80, G của ISPA lớn hơn trên cặp chạm ở cả 6 ô MAV (+0.20 … +1.09), của LPCA ở 4 / 6 ô, CI đều chứa 0. Đọc: không có bằng chứng số OOF cũ bị thổi lên; có hướng gợi ý ở ISPA, nên vẫn bỏ người trùng và đọc thêm tập sạch (§4). Ô v4_en ở ngưỡng 0.80 có quá ít cặp chạm để rút lại (CI không tính được).
  - **Sửa thiết kế vì `AUX_EXCLUDE` (ghi thêm, trước khi có kết quả):** IF0 dùng `AUX_EXCLUDE` nên IF0 − I00 lẫn cả hiệu của việc bỏ người trùng, không còn là phép kiểm nối dây sạch. Thêm **IF0f** (notebook 21, mã mới, không khoá nào; kiểm nối dây: |Δ_OOF4(IF0f − I00)| > 0.3 thì dừng) **L0f** (notebook 20, không khoá; kiểm nối dây so với L00) và **L0x** (notebook 20, `AUX_EXCLUDE`; tham chiếu của IF3 thay L00). IF0 − IF0f và L0x − L00 đo luôn ảnh hưởng của người trùng lên OOF (mô tả).
- **Purge theo fold:** notebook 21 / 20 học fold k chỉ trên người có nhãn của các fold khác (hàng bonus mang fold của người); hằng số z-chuẩn hoá lấy từ hàng v4 của phần học; bộ trộn H7 học chéo theo fold. Notebook 21 sẽ assert không hàng bonus nào thuộc fold đang chấm.

## 4. Cách chấm

Ở máy (`score.py`), dùng lại cell 1–2 của notebook 32 (bộ trộn H7 của ABL-01 / TRANSPORT-01): thay bảng luồng của đúng đầu học bằng bảng của nhánh (hai đầu kia giữ đối chứng I00 / L00 / X00), dựng lại hệ, tính EER từng ô và hiệu ghép cặp.

- **Hệ chính: H7s** = H7 bỏ nhóm ImageBind (LoRA C1 rò, §3b). H7 đầy đủ báo kèm để so với ABL-01.
- **Thước đo** (Δ = EER nhánh − EER tham chiếu; dương = nhánh tệ hơn):
  - **M_MAV** (chính cho Q1–Q3): trung bình Δ trên 4 ô ng / g × en_ext, hi_ext.
  - **M_HI** (chính cho Q4): trung bình Δ trên ng / g × hi_ext.
  - **M_OOF4**: ng / g × v4_en, en_ext (như ABL-01).
  - VAL4 (validation có nhãn 28 người) và luồng `ca` / `t3` đứng riêng: chỉ mô tả.
- **CI chính:** 95 %, 1 000 lần rút lại theo người mặt, cùng bộ mẫu cho mọi hệ (như notebook 31 / 32).
- **Độ nhạy theo cặp người (dyadic):** rút độc lập trọng số người cho vai mặt và vai giọng (đa thức trên người của ô), trọng số cặp = tích hai trọng số; 1 000 lần.
- **Tương đương (TOST):** CI 90 % (rút theo người mặt) của Δ.
- **Tập sạch:** cặp mà cả người mặt lẫn người giọng không thuộc 51 người bị nghi trùng (§3b, ngưỡng 0.698).
- **Sàn seed:** floor_X = |Δ_X(I01 − I00)| cho notebook 21, |Δ_X(L01 − L00)| cho notebook 20, tính trên H7s trong cùng `score.py`.
- **MDE:** 2.8 × SE, với SE là độ lệch chuẩn của Δ qua các lần rút (mức phát hiện 80 % ở α = 0.05 hai phía). Báo cho mọi phép so, để "không thấy" có cận.
- **Tham chiếu:** IF1, IF2, IF4\* so với **IF0**; IF3 so với **L0x**. IF0 − IF0f và L0x − L00 chỉ mô tả (ảnh hưởng của người trùng).
- **Tỉ lệ phục hồi cho IF3:** R = [E_bỏISPA(L0x) − E_bỏISPA(IF3)] / [E_bỏISPA(L0x) − E_H7s(L0x)] trên M_MAV và OOF4; E_bỏISPA là H7s không có luồng `ca`. R đo phần vai trò của ISPA mà LPCA có tỉ trọng người có nhãn gánh được.

## 5. Luật đọc

Cho mỗi hiệu với thước đo X:

- **Có tác động:** |Δ| ≥ max(0.3, 2 × floor_X), CI 95 % theo người mặt không chứa 0, CI 95 % dyadic không chứa 0, **và** Δ trên tập sạch cùng dấu. Đạt hai điều đầu nhưng trượt dyadic hoặc tập sạch → "chưa kết luận (nhạy với cách rút / người trùng)".
- **Không tác động (tương đương trong ±0.3):** CI 90 % theo người mặt nằm trọn trong ±0.3. CI 95 % chứa 0 không đủ để viết "không tác động".
- **Chưa kết luận:** còn lại; báo kèm MDE.

**Kiểm trước khi đọc (theo thứ tự; trượt thì không đọc nhánh liên quan):**

1. Nối dây: |Δ_OOF4 H7(IF0f − I00)| ≤ 0.3 (mọi nhánh 21); |Δ_OOF4 H7(L0f − L00)| ≤ 0.3 (mọi nhánh 20).
2. Thao tác IF2: trung vị `share_main` (chuẩn gradient của lô có nhãn / tổng với người phụ, trên lớp chiếu dùng chung) của IF2 ≤ 0.5 × của IF0.
3. Thao tác IF3: trung vị `share_lab` của IF3 ≥ 0.10.
4. Đổi giọng: IF4a và IF4cU đổi đúng cùng các hàng (cột `row` của `swap_rows.csv` trùng nhau), tương tự IF4b / IF4cH; không hàng đổi nào thuộc fold đang chấm (assert).

**Câu hỏi:**

- **Q1 dữ liệu (IF2 − IF0, M_MAV):** có tác động, Δ > 0 → tỉ trọng người có nhãn là một phần vai trò của ISPA.
- **Q2 đầu vào (IF1 − IF0, M_MAV):** có tác động → khối encoder là một phần vai trò của ISPA (dấu cho biết chiều).
- **Q3 LPCA thay được không (IF3):** R ≥ 0.5 **và** CI 95 % của tử số không chứa 0 → LPCA có tỉ trọng người có nhãn gánh được ít nhất nửa vai trò của ISPA. Kèm Δ của H7s (IF3 − L0x).
- **Q4 ngôn ngữ chưa nghe (chế độ 2; IF4a − IF0, M_HI):** có tác động với Δ < 0 → thay một phần giọng tiếng Anh bằng giọng Urdu cùng người, cùng số file, giúp tiếng Hindi chưa nghe. Câu viết được là "ngôn ngữ + phiên ghi" (giọng Urdu đến từ video khác). Phân rã: IF0 − IF4cU (giá trị của s_p file tiếng Anh khác nhau so với lặp lại) và IF4a − IF4cU (giá trị của s_p file Urdu so với lặp lại). Kèm M_OOF4 của IF4a − IF0 (giá phải trả ở tiếng Anh).
- **Q4' ngôn ngữ đã nghe (chế độ 3; IF4b − IF0 và IF4b − IF4cH, M_HI):** báo riêng; không dùng cho câu về ngôn ngữ chưa nghe.

Diễn giải cho kiến trúc (bảng ghi trước):

| Kết quả | Hướng tiếp |
|---|---|
| Q1 có (Δ > 0) và Q3 R ≥ 0.5 | Một đầu LPCA có tỉ trọng người có nhãn là đủ; ARCHJOINT-01 hai đầu không cần, thay bằng thí nghiệm một đầu |
| Q1 có, Q3 R < 0.5 | Tỉ trọng có phần, nhưng mục tiêu học của ISPA vẫn cần → hai đầu (ARCHJOINT-01) |
| Q2 có | Thống nhất khối encoder trước khi bàn kiến trúc |
| Q4 có | Thêm dữ liệu đa ngôn ngữ hợp lệ (mở LPCA-MULTI-01, luật mới) |
| Q1, Q2, Q4 đều không có tác động (TOST) | Phần bù đến từ mục tiêu học: đọc lại các nhánh mục tiêu của ABL-01 (I10 bỏ tương phản, I11 bỏ nguyên mẫu trung bình, I16 bỏ AAM, I20 bỏ người phụ) trên H7s trước; chỉ mở OBJMATCH-01 (cùng encoder, cùng bộ lấy mẫu, cùng kiến trúc, chỉ đổi mục tiêu) khi các nhánh đó cũng không giải thích |
| Q1, Q2 chưa kết luận | Ghi MDE; không dựa vào FACTOR để chọn kiến trúc |

ARCHJOINT-01 (khi mở) phải so trộn cộng có điều kiện (K2 của CONDGATE) với cổng động: K3 của CONDGATE (tương tác) không lợi, nên chưa có bằng chứng cho định tuyến động.

## 6. Dự đoán (ghi trước)

- P1: |Δ_OOF4 H7(IF0f − I00)| ≤ 0.1 và |Δ_OOF4 H7(L0f − L00)| ≤ 0.15.
- P2: IF2 có tác động, Δ_MAV > 0.
- P3: IF1 không làm M_MAV tệ hơn (không tác động hoặc Δ < 0).
- P4: IF3 R < 0.5.
- P5: IF0 − IF4cU trên M_MAV không tác động (giống I40: thêm file tiếng Anh không đóng góp).
- P6: IF4a − IF0 trên M_HI chưa kết luận hoặc không tác động.
- P7: IF4b − IF0 trên M_HI có tác động, Δ < 0.
- P8: |IF0 − IF0f| trên M_MAV < 0.3 (bỏ 74 người phụ trùng không đổi đáng kể). Ghi sau khi đã thấy `leak_sens.py` (§3b), nên chỉ là dự đoán mô tả.

## 7. Giới hạn đã biết

- Urdu và Hindi gần nhau khi nói, nên IF4a là "ngôn ngữ gần đã nghe, chưa nghe đúng ngôn ngữ chấm", không phải ngôn ngữ xa như Bengali.
- Đổi giọng làm hàng đổi thành cặp mặt–giọng khác video; đối chứng `english_dup` cũng vậy, nhưng có ít file khác nhau hơn. Không có đối chứng tiếng Anh cùng người, cùng số file, khác video (thiếu dữ liệu).
- Trùng danh tính ở mức encoder không gỡ được trong thí nghiệm này: adapter C5s và SimAM bản ft học trên VoxCeleb2 (có bản trùng người MAV), LoRA C1 học trên MAV. Các luồng XALL / T3 / CCA / tuổi của H7s lấy từ đối chứng ABL-01 (học với kho phụ đầy đủ). Tập sạch là phép kiểm độ nhạy cho phần này.
- Ô hi_ext chỉ 84 người: hiệu trên M_HI dưới khoảng 1 EER khó thấy (LANGSRC-01); MDE báo kèm.
- 5 seed thay vì 10 như hệ gốc.

## 8. Chạy

1. `make_urdu.py` → `E:/FLAG2027_r01_urdu/` → dataset `flag2027-r01-urdu-p` (riêng tư, nhóm `chonnhan-acc`).
2. Notebook 03 với `MANIFEST_NAME=MANIFEST_ur.csv`, `ENCODERS=sam100p,sam100f,rn293,ecapa1024` (smoke CPU rồi GPU) → relay `flag2027-r01-urdufeats-p`.
3. `make_arms.py` → `arms.tsv`; `make_bonus_manifest.py` → `bonus_manifest.csv`.
4. Mười một nhánh bằng `kaggle/clean_nb/push_abl.py --arms Experiment/ISPA-FACTOR-01/arms.tsv --slug-prefix flag-2027-ifac-` (smoke CPU từng nhánh trước; GPU T4; ước 3.5–4 h mỗi nhánh 21, khoảng 1 h mỗi nhánh 20).
5. Tải output về `E:/FLAG2027_r01_outputs/`, chạy `score.py`, ghi §9.

## 9. Kết quả

**Bản 1 (29/11 13:50): 12 / 15 phép so.** IF4a / IF4cU (`<account>`) còn chạy; Q4, P5, P6 chờ. Số: `out/score.json` (`score.py`, 829 s); trang `docs/html/ispa_factor01.html`. Lượt: nb20 (L0f, L0x, IF3) COMPLETE 10:27; nb21 (IF0f, IF0, IF1, IF2, IF4b, IF4cH) COMPLETE ≈ 13:20; output `E:/FLAG2027_r01_outputs/<tài khoản>__flag-2027-ifac-<nhánh>/`.

**Kiểm trước khi đọc (§5): cả bốn đạt.**

- Nối dây: H7 OOF4 IF0f − I00 = 0.000 và L0f − L00 = 0.000. Điểm `ca` thô của IF0f trùng I00 tới từng bit (chênh lớn nhất 0.0 trên 90 000 cặp; IF0 khác I00, tương quan 0.9988): tái lập tất định, không phải nạp nhầm file.
- Thao tác IF2: share_main IF0 0.377, IF2 0.033 (≤ 0.5 ×). Thao tác IF3: share_lab 0.520 (≥ 0.10).
- Đổi giọng IF4b / IF4cH: 3 059 / 3 059 hàng, trùng nhau.

**Phép so trên H7s** (thước đo chính in đậm; Δ dương = nhánh tệ hơn; sàn seed 21 = 0.013, 20 = 0.017; ô Hindi 0.047):

| Phép so | Thước đo | Δ | CI 95 % | CI cặp đôi | CI 90 % | Sạch | MDE | Đọc |
|---|---|---|---|---|---|---|---|---|
| IF0 − IF0f (mô tả) | **M_MAV** | +0.03 | [−0.05, +0.13] | [−0.09, +0.17] | [−0.04, +0.11] | +0.04 | 0.13 | không tác động (±0.3) |
| L0x − L00 (mô tả) | **M_MAV** | −0.08 | [−0.19, +0.11] | [−0.28, +0.21] | [−0.17, +0.09] | +0.03 | 0.21 | không tác động (±0.3) |
| **IF2 − IF0 (Q1)** | **M_MAV** | **+1.03** | [+0.65, +1.34] | [+0.39, +1.55] | [+0.71, +1.30] | +0.75 | 0.50 | **có tác động** |
| | M_HI | +1.19 | [+0.61, +1.63] | | | | | có tác động |
| | M_OOF4 | +0.50 | [+0.15, +0.94] | | | | | chưa kết luận (nhạy) |
| IF1 − IF0 (Q2) | **M_MAV** | −0.10 | [−0.35, +0.12] | [−0.50, +0.23] | [−0.31, +0.08] | −0.28 | 0.33 | chưa kết luận |
| | M_HI / M_OOF4 | +0.25 / −0.16 | [−0.20, +0.53] / [−0.38, +0.11] | | | | | chưa kết luận |
| IF3 − L0x (Q3, kèm) | **M_MAV** | −0.50 | [−1.01, −0.02] | [−1.40, +0.35] | [−0.94, −0.14] | −0.71 | 0.70 | chưa kết luận (nhạy) |
| | M_HI / M_OOF4 | −0.55 / +0.10 | [−1.31, +0.25] / [−0.46, +0.54] | | | | | chưa kết luận |
| IF4b − IF0 (Q4′) | **M_HI** | −0.28 | [−0.51, −0.10] | [−0.69, +0.01] | [−0.48, −0.14] | −0.37 | 0.29 | chưa kết luận |
| IF4b − IF4cH (Q4′) | **M_HI** | −0.32 | [−0.52, −0.14] | [−0.66, +0.01] | [−0.47, −0.16] | −0.33 | 0.27 | chưa kết luận (nhạy) |
| IF0 − IF4cH (Q4′ phân rã) | **M_MAV** | −0.04 | [−0.08, +0.07] | [−0.12, +0.11] | [−0.07, +0.05] | +0.00 | 0.11 | không tác động (±0.3) |

**R cho Q3:** M_MAV R = 1.21, tử số +1.39 [+0.73, +1.80], mẫu số +1.15 → **đạt luật Q3** (R ≥ 0.5, CI tử số loại 0). M_OOF4 R = 0.74, tử số +0.54 [−0.05, +1.19] (chứa 0).

**Trả lời theo luật §5:**

- **Q1 có tác động, Δ > 0:** tỉ trọng người có nhãn trong lô là một phần vai trò của ISPA (M_MAV +1.03; M_HI +1.19).
- **Q2 chưa kết luận:** đổi khối encoder không thấy tác động rõ (CI 90 % [−0.31, +0.08] vừa chạm biên; MDE 0.33).
- **Q3 đạt:** LPCA có lô người có nhãn gánh được ít nhất một nửa vai trò của ISPA trên M_MAV (R = 1.21). Không đạt trên M_OOF4 (tử số chứa 0).
- **Q4′ chưa kết luận:** thêm giọng Hindi cùng người giúp ô Hindi theo hướng −0.3, dưới ngưỡng, CI cặp đôi chạm 0. Nhiều file tiếng Anh khác nhau hay lặp lại: tương đương.
- **Q4 (chưa nghe), chấm 01/12 (bản 2, xem dưới):** IF4a − IF0 trên M_HI −0.16, CI95 [−0.41, −0.03], CI cặp đôi [−0.52, +0.07], CI90 [−0.38, −0.05] → **chưa kết luận** (cùng hướng với Q4′).

**Dự đoán:** P1 đúng (0.000 / 0.000), P2 đúng, P3 đúng (Δ < 0, chưa kết luận), **P4 sai** (R 1.21), **P7 sai** (chưa kết luận, hướng đúng), P8 đúng (+0.03); P5, P6 chờ.

**Hướng kiến trúc (bảng §5, dòng khớp):** "Q1 có (Δ > 0) và Q3 R ≥ 0.5 → một đầu LPCA có tỉ trọng người có nhãn là đủ; ARCHJOINT-01 hai đầu không cần, thay bằng thí nghiệm một đầu". Q2 không có tác động rõ nên không cần thống nhất khối encoder trước. Giới hạn khi viết: kết luận trên M_MAV; trên M_OOF4 chưa chứng minh; R > 1 là ước lượng điểm, chỉ viết "gánh được ít nhất một nửa". Thí nghiệm một đầu (LPCA kiểu IF3 so với hệ hai họ) cần ghi luật mới trước khi chạy; chờ người dùng duyệt.

**Bản 2 (01/12 22:20): đủ 15 / 15 phép so.** IF4a / IF4cU (`<account>`) đã COMPLETE từ 29/11 khoảng 15:00 nhưng chưa ai chấm (IF4cU còn nằm trên Kaggle); 01/12 tải IF4cU, chạy lại `score.py` (775 s; bản 1 lưu ở `out/score_ban1_2911.json`, `out/score_report_ban1_2911.txt`), rồi `Experiment/EERPIN-01/run.py ispa` chấm lại bằng ước lượng chính thức. 12 phép so cũ trùng tới từng số (cả bước lẫn chính thức); kiểm đổi giọng IF4a / IF4cU: 2 227 hàng, trùng nhau.

| Phép so | Thước đo | Δ | CI95 | CI cặp đôi | CI90 | Nhãn |
|---|---|---|---|---|---|---|
| IF4a − IF0 (Q4) | **M_HI** | −0.16 | [−0.41, −0.03] | [−0.52, +0.07] | [−0.38, −0.05] | chưa kết luận |
| IF4a − IF4cU (Q4 phân rã: Urdu so với lặp tiếng Anh) | **M_HI** | −0.20 | [−0.42, −0.05] | [−0.53, +0.06] | [−0.39, −0.08] | chưa kết luận |
| IF0 − IF4cU (Q4 phân rã: file tiếng Anh v1 khác nhau) | **M_MAV** | −0.02 | [−0.09, +0.04] | [−0.13, +0.07] | [−0.08, +0.03] | không tác động (±0.3) |

- Q4 trên M_MAV −0.03 và M_OOF4 +0.08: cả hai tương đương. Bộ phụ "sạch": −0.34.
- **Dự đoán:** P5 đúng (IF0 − IF4cU tương đương), P6 đúng (Q4 chưa kết luận).
- **Bảng diễn giải §5:** Q4 không "có tác động" → không mở LPCA-MULTI-01. Urdu gần Hindi, nên kể cả hướng âm cũng không nói gì về ngôn ngữ xa (§7).
- Bài P2: Bảng 3 thêm dòng Q4; câu "Q4 remains untested" thay bằng kết quả (nhật ký 521).
