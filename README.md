# H7s: xác minh mặt–giọng

*Code for H7s, the FourFusion research system for face–voice verification on MAV-Celeb: eight notebooks that extract features and train the heads, one script that fuses and scores. Documentation is in Vietnamese.*

Đầu vào là một ảnh mặt và một đoạn giọng, đầu ra là một điểm; điểm càng lớn thì hai bên càng có khả năng là cùng một người. Nhánh này chỉ chứa những gì H7s cần: tám notebook, một script ghép điểm, một phép thử chạy được không cần dữ liệu. Hệ đã nộp cho cuộc thi FLAG 2027 là hệ khác, nằm ở nhánh `main`.

## 1. Hệ thống

Mọi encoder đều đông cứng, trừ adapter LoRA của CLIP (notebook 04). Trên đặc trưng của chúng, bốn đầu nhỏ được học và cho ra 10 luồng điểm, chia thành bảy nhóm:

| Nhóm | Luồng | Notebook | Cách học |
|---|---|---|---|
| LPCA | `lpca` | 20 | hai lớp chiếu tuyến tính, InfoNCE trên lô 512 người, mỗi người một cặp khác video; 3 seed |
| Độ dài LPCA | `nf`, `nv` | 20 | log độ dài vector mặt / giọng của LPCA trước chuẩn hoá |
| ISPA | `ca` | 21 | hai lớp chiếu tuyến tính, mỗi danh tính một nguyên mẫu chung cho mặt và giọng (AAM), thêm tương phản có giám sát; 5 seed |
| XALL | `xall_deep` | 22 | MLP hai lớp mỗi phía trên VGG-Face và ECAPA; 5 seed |
| T3 | `t3_deep` | 22 | cùng kiểu mạng trên FaRL + CLIP và hai bản SimAM-ResNet100, thêm người VoxCeleb2; 3 seed |
| CCA | `xall_cca`, `t3_cca` | 22 | CCA tuyến tính 4 chiều trên đầu vào của XALL và T3 |
| Tuổi | `xall_age`, `age` | 22, 20 | −\|tuổi đoán từ mặt − tuổi đoán từ giọng\|, hai cách chuẩn hoá |

`h7s.py` ghép chúng bằng hồi quy logistic. Điểm cuối là tổng của hai logit:

- **Phía ISPA:** một bộ trộn cho mọi cặp, trên `xall_deep, xall_cca, xall_age, t3_deep, t3_cca, ca`, sáu điều kiện (xác suất nam và tuổi đoán từ mặt, từ giọng, và hiệu tuyệt đối của chúng) cùng mọi tích luồng × điều kiện.
- **Phía LPCA:** hai bộ trộn. Giao thức `g` (cặp sai luôn cùng giới) chỉ dùng `lpca, nf, nv`. Giao thức `ng` thêm `age`, bốn điều kiện về giới và các tích.

Điểm của một cặp chỉ phụ thuộc chính cặp đó, giao thức của file chứa nó và các hằng số học từ người train. Không có bước chuẩn hoá điểm theo tập test hay theo một nhóm người tham chiếu.

## 2. Kết quả mong đợi

EER (%), tính như script chấm chính thức của FLAG 2027. Trong ngoặc là khoảng tin cậy 95 % khi rút lại người mặt 1 000 lần.

| Thước đo | Trung bình của các ô | EER |
|---|---|---|
| **VAL4** | dev: ng/Anh, g/Anh, ng/Urdu, g/Urdu | **20.08** [17.47, 23.47] |
| OOF4 | người train, 5 fold: ng và g của MAV-Celeb v4 và v1 / v2, tiếng Anh | 21.15 [19.61, 22.62] |
| M_MAV | người train, 5 fold: ng và g của MAV-Celeb v1 / v2, tiếng Anh và tiếng Hindi | 24.79 [22.96, 26.64] |

Bốn ô của VAL4: 13.13 · 25.40 · 15.71 · 26.07. Người dev bị loại khỏi phần có nhãn của tập học, và nhãn dev chỉ dùng để tính EER. Họ có xuất hiện trong VoxCeleb2 hay VoxBlink hay không thì nhóm chưa kiểm. Tập học không có file giọng tiếng Urdu hay tiếng Hindi nào của MAV-Celeb.

Học lại từ đầu trên GPU sẽ không ra đúng từng chữ số này. Ghép lại từ các bảng luồng đã lưu thì ra đúng.

## 3. Bộ dữ liệu r01

Repo **không kèm dữ liệu**: MAV-Celeb v4 theo điều khoản của cuộc thi, VoxBlink theo giấy phép CC BY-NC-SA và không được phân phối lại. Các notebook chờ một thư mục (hoặc một dataset Kaggle riêng tư) có dạng:

```
MANIFEST.csv                                    split, source, kind, relpath, person, bytes, sha256
train/btc_v4/{faces,voices}/English/<người>/<đoạn>.{jpg,wav}
train/mavceleb_v1|v2/{faces,voices}/<người>/<ngôn ngữ>/<video>/<file>
train/voxceleb2|voxblink/{faces,voices}/<người>/<video>/<file>
train/split_tables/persons.csv                  person, src, spk, gender, group, split
train/split_tables/manifest.csv                 person, src, kind, lang, video, relpath
dev/btc_v4/…  dev/mavceleb_v1/…                 cùng dạng với train
dev/split_tables/trials.csv                     key, cell, protocol, label, face, voice, face_person, voice_person, same_gender, lang
```

- `MANIFEST.csv` ghi `relpath` tính từ gốc (`train/btc_v4/faces/…`), `source` là `btc_v4`, `mavceleb_v1`, `mavceleb_v2`, `voxceleb2` hoặc `voxblink`. Các bảng trong `split_tables` viết tắt nguồn là `v4`, `mav_v1`, `mav_v2` (`v4/faces/…`).
- `person` của người có nhãn có tiền tố nguồn, ví dụ `v4|id035`. `group` gộp các mã trỏ tới cùng một người.
- Ảnh là mặt đã cắt. Giọng VoxCeleb2 và VoxBlink là đoạn 3 giây, 16 kHz.
- Dev gồm 14 người MAV-Celeb v4 (tiếng Anh) và 14 người MAV-Celeb v1 (tiếng Anh và tiếng Urdu), không ai nằm trong phần train có nhãn.
- Luật cuộc thi cấm học trên giọng tiếng Bengali. Ở VoxCeleb2 và VoxBlink, người nào bị bộ nhận dạng ngôn ngữ nghi nói tiếng Bengali thì mọi file giọng của người đó bị bỏ, ảnh mặt thì giữ. Ở MAV-Celeb, 58 file giọng bị nghi đã bị bỏ.

`tests/test_toy.py` dựng một bộ giả đúng định dạng này, nên cũng dùng được làm mẫu.

## 4. Chạy từ đầu

Mỗi notebook có hai dạng cùng nội dung: `notebooks/*.ipynb` để chạy trên Kaggle, và `notebooks/src/*.py` là Python thường, chạy thẳng được. Thời gian dưới đây lấy từ log các lượt chạy trên GPU của Kaggle.

| # | Notebook | Cần output của | Ra | Thời gian |
|---|---|---|---|---|
| 01 | `01_dac_trung_mat` | dữ liệu | `face_{vggface,imagebind,clip,farl16,age}/`, `aux_person_gender.csv` | gần 5 h |
| 02 | `02_dac_trung_giong_a` | dữ liệu | `voice_{ecapa_btc,age_gender,whisper}/` | Whisper 9,5 h; hai encoder kia hơn 1 h mỗi cái |
| 03 | `03_dac_trung_giong_b` | dữ liệu | `voice_{sam,sam100p,sam100f,r221,rn293,ecapa1024}/` | khoảng 10 h |
| 04 | `04_adapter_mat_c5s` | 01, 03 | `face_clipc5s/`, `c5s_adapter.pt` | gần 11 h |
| 09 | `09_fold_va_cap_thu` | dữ liệu | `folds.csv`, `oof_trials.csv`, `dev_trials.csv`, `rows_*.csv` | vài phút, CPU |
| 20 | `20_rfx_lpca` | 01–04, 09 | `streams_rfx_{oof,dev}.csv`, `rfx_final.pt` | 10 phút |
| 21 | `21_ca_ispa` | 01, 03, 04, 09 | `streams_ca_{oof,dev}.csv`, `ca_final.pt` | 3,5 h |
| 22 | `22_xall_t3` | 01–03, 09 | `streams_f1_{oof,dev}.csv`, `f1_final.pt` | 15 phút |
| | `h7s.py` | 09, 20, 21, 22 | điểm từng cặp, bảng EER | dưới 1 phút, CPU |

Trong tên file, `rfx`, `ca` và `f1` là tên cũ của LPCA, ISPA và cụm XALL + T3.

**Trên Kaggle:** gắn bộ r01 và output của các notebook trước làm input, bật GPU và Internet (01–04 tải trọng số encoder), rồi chạy.

**Trên máy riêng:** cài `requirements.txt`, đứng ở thư mục làm việc và trỏ hai biến môi trường. Output của notebook NN nằm ở `out_NN/`.

```bash
export DATA_ROOT=/đường/dẫn/r01          # thư mục có MANIFEST.csv, train/, dev/
export FEATURE_ROOT=$PWD                 # nơi tìm output của các notebook trước
S=/đường/dẫn/repo/notebooks/src
for n in 01_dac_trung_mat 02_dac_trung_giong_a 03_dac_trung_giong_b 04_adapter_mat_c5s \
         09_fold_va_cap_thu 20_rfx_lpca 21_ca_ispa 22_xall_t3; do python $S/$n.py || break; done
python /đường/dẫn/repo/h7s.py --in out_09 out_20 out_21 out_22 --out out_h7s
```

Biến môi trường tuỳ chọn:

- `SMOKE=1`: chạy thử với rất ít dữ liệu và vài bước học, để kiểm đường đi trước khi tốn GPU.
- `ENCODERS=clip,age` (01–03): chỉ chạy các encoder được nêu.
- `SHARD=0 NSHARD=2` (01–03): chạy một phần danh sách file. Đổi tên output của từng phần (ví dụ `out_02_phan0`, `out_02_phan1`) và để chúng cạnh nhau, notebook 20–22 sẽ tự ghép. Các phần phải ở **cùng độ sâu thư mục**; phần nằm sâu hơn sẽ bị bỏ qua mà không có cảnh báo. Hai ngoại lệ phải chạy nguyên một phần: `imagebind` ở 01, và `sam100p`, `sam100f` nếu dùng cho notebook 04.

Trước khi tin kết quả, xem dòng "file đủ đặc trưng" trong log của notebook 20: hai tỉ lệ phải gần 1. Nếu thấp, có một encoder hoặc một phần chưa được gắn.

**Ô tiếng Hindi (không bắt buộc, chỉ để có M_MAV).** Sau notebook 09, dựng cặp thử từ file zip giọng MAV-Celeb v2 rồi trích đặc trưng giọng cho chúng. Làm việc này trước khi chạy 20–22, và khi chạy `h7s.py` thì thêm `$DATA_ROOT/hindi_set` vào `--in`.

```bash
python /đường/dẫn/repo/tools/make_hindi.py --mav-v2-zip mavceleb_v2.zip --manifest $DATA_ROOT/MANIFEST.csv \
       --folds out_09/folds.csv --out $DATA_ROOT/hindi_set
mkdir hi && cd hi
MANIFEST_NAME=MANIFEST_hi.csv python $S/02_dac_trung_giong_a.py
MANIFEST_NAME=MANIFEST_hi.csv python $S/03_dac_trung_giong_b.py
cd .. && mv hi/out_02 out_02_hi && mv hi/out_03 out_03_hi      # cùng độ sâu với out_02, out_03
```

Số M_MAV ở mục 2 tính trên cặp thử đã bỏ các file nghi có tiếng Bengali (`--drop`); danh sách đó không nằm trong repo, nên cặp thử dựng không có nó sẽ hơi khác.

## 5. Chỉ ghép và chấm

Có sẵn các bảng luồng thì không cần GPU hay dữ liệu gốc. `--in` nhận một hoặc nhiều thư mục, tìm cả thư mục con:

```bash
python h7s.py --in <thư mục có oof_trials.csv, dev_trials.csv và sáu bảng streams_*> --out out_h7s
```

Kết quả: `scores_h7s_oof.csv`, `scores_h7s_dev.csv` (điểm từng cặp) và `h7s.json` (EER, khoảng tin cậy, trọng số của ba bộ trộn).

## 6. Phép thử

```bash
python tests/test_toy.py
```

Phép thử dựng dữ liệu giả, chạy 09 → 20, 21, 22 → `h7s.py` trên CPU trong khoảng một phút, rồi kiểm EER, bộ trộn và trọng số đã lưu. Nó không chạy notebook 01–04, vì các notebook đó phải tải nhiều GB trọng số.

Sửa notebook thì sửa file trong `notebooks/src/`, rồi dựng lại bản `.ipynb` bằng `python notebooks/make_nb.py`.

## 7. Trọng số

Notebook 20, 21, 22 lưu mô hình cuối, tức mô hình học trên toàn bộ người train và chấm dev:

- `rfx_final.pt`: ba lớp chiếu LPCA, hai bộ đoán giới, đường thẳng khớp tuổi.
- `ca_final.pt`: năm mô hình ISPA và hằng số chuẩn hoá cos của từng mô hình.
- `f1_final.pt`: các mạng, phép chuẩn hoá và CCA của XALL, T3, cùng các hằng số điều kiện.

Cộng với `c5s_adapter.pt` (notebook 04) và phần `fuser` trong `h7s.json`, chúng đủ để chấm một cặp mới. Hàm `check_weights` trong `tests/test_toy.py` cho thấy cách tính lại các luồng của bốn đầu học từ trọng số và đặc trưng. Đọc bằng `torch.load(..., weights_only=False)`, vì trong file có đối tượng scikit-learn; chỉ mở file từ nguồn bạn tin.

## 8. Những gì chưa có

- **Trọng số thật.** Các lượt chạy ra kết quả ở mục 2 chỉ lưu bảng điểm. Phần lưu trọng số được thêm sau đó và mới chạy trên dữ liệu giả, nên muốn có file thật phải chạy lại 20–22.
- **Script dựng bộ r01** từ các bản tải gốc của MAV-Celeb, VoxCeleb2 và VoxBlink. Mục 3 chỉ mô tả kết quả cần đạt.
- **Script chấm một cặp mới** đi thẳng từ ảnh và file âm thanh tới điểm.

Giấy phép của code, dữ liệu và các mô hình học sẵn: [LICENSES.md](LICENSES.md).
