#!/usr/bin/env bash
# REPRO-01 real runs (26/11), by wave. Wave 1: one Kaggle notebook per encoder (ENCODERS / SHARD via --env), rows 13 / 14 per seed.
# Wave 2 reads the relay dataset `feats` (01-03 + 09), wave 3 adds `adapt` (04, 05), wave 4 (CPU) adds `streams`.
# Every account is in Kaggle group chonnhan-acc and can read the dataset. Run from the repo root after the smoke runs passed.
# usage: bash kaggle/clean_nb/push_waves.sh WAVE [name ...]   (no name: every run of the wave; e.g. 1 02-whisper-s0)
# SMOKE=1 bash kaggle/clean_nb/push_waves.sh WAVE ...: Kaggle CPU smoke of the same runs (kapi --smoke 'SMOKE=1', slug gets -smoke)
cd "$(dirname "$0")/../.." || exit 1
NB=kaggle/clean_nb
WAVE=$1; shift
DS=ngnnguynchn/flag2027-1354-traindev-p
REL=ngnnguynchn/flag2027-r01
case $WAVE in
1) DATASETS=$DS; GPU=--gpu; INTERNET=--internet; RUNS=(
  # name            | notebook                         | account            | env
  "01-vggface-all   |01_dac_trung_mat.ipynb            |thanhthaoph         |ENCODERS=vggface"   # 26/11 22:40: VGG-Face trên mọi nguồn (thay 01-vggface chỉ người có nhãn)
  "01-imagebind     |01_dac_trung_mat.ipynb            |thanhthaoph         |ENCODERS=imagebind"
  "01-clip          |01_dac_trung_mat.ipynb            |nguynlcnhtho        |ENCODERS=clip"
  "01-farl16        |01_dac_trung_mat.ipynb            |nguynlcnhtho        |ENCODERS=farl16"
  "01-age           |01_dac_trung_mat.ipynb            |nammo0              |ENCODERS=age"
  "02-ecapa         |02_dac_trung_giong_a.ipynb        |berryyusilee        |ENCODERS=ecapa_btc"
  "02-imagebind     |02_dac_trung_giong_a.ipynb        |berryyusilee        |ENCODERS=imagebind,imagebind_full"
  "02-agegender     |02_dac_trung_giong_a.ipynb        |nammo0              |ENCODERS=age_gender"
  "02-whisper-s0    |02_dac_trung_giong_a.ipynb        |trngsnam            |ENCODERS=whisper;NSHARD=2;SHARD=0"
  "02-whisper-s1    |02_dac_trung_giong_a.ipynb        |trngsnam            |ENCODERS=whisper;NSHARD=2;SHARD=1"
  "06-recog3        |06_dac_trung_nhan_dang.ipynb      |khanhnguyenm841     |RUN=1"   # 27/11 17:17: dòng 9 (ArcFace, AdaFace, ECAPA SpeechBrain; người có nhãn + dev)
  # 03: one encoder per T4 (fp16, fp32 re-run on non-finite output), heavy + light encoder per run, files split in two shards
  "03-sam-r221-s0   |03_dac_trung_giong_b.ipynb        |trngminhhieu        |ENCODERS=sam,r221;NSHARD=2;SHARD=0"
  "03-sam-r221-s1   |03_dac_trung_giong_b.ipynb        |trngminhhieu        |ENCODERS=sam,r221;NSHARD=2;SHARD=1"
  "03-s100p-rn293-s0|03_dac_trung_giong_b.ipynb        |nguynchnngn1        |ENCODERS=sam100p,rn293;NSHARD=2;SHARD=0"
  "03-s100p-rn293-s1|03_dac_trung_giong_b.ipynb        |nguynchnngn1        |ENCODERS=sam100p,rn293;NSHARD=2;SHARD=1"
  "03-s100f-ecapa-s0|03_dac_trung_giong_b.ipynb        |chnnhnnguyn         |ENCODERS=sam100f,ecapa1024;NSHARD=2;SHARD=0"
  "03-s100f-ecapa-s1|03_dac_trung_giong_b.ipynb        |chnnhnnguyn         |ENCODERS=sam100f,ecapa1024;NSHARD=2;SHARD=1"
  # 27/11: hieuhau/...-14-sota2-s1, -s2 và nguyenchonnhan/...-14-sota2-s3 chạy code CŨ (chỉ người có nhãn): giữ làm đối chứng phụ
  "14-sota2-all-s1  |14_sota2_imagebind_lora.ipynb     |locnguyentruongan   |SEED=1"
  "14-sota2-s2      |14_sota2_imagebind_lora.ipynb     |onnhqunhh           |SEED=2"     # code mới, đẩy 26/11 22:50
  "14-sota2-all-s3  |14_sota2_imagebind_lora.ipynb     |locnguyentruongan   |SEED=3"
);;
2) DATASETS=$DS,$REL-feats-p; GPU=--gpu; INTERNET=--internet; RUNS=(
  "04-c5s           |04_adapter_mat_c5s.ipynb          |hthlin              |RUN=1"
  "05-c1lora        |05_lora_giong_c1.ipynb            |ngnnguynchn         |RUN=1"
  # 10 / 11: one seed per notebook (train set with auxiliary persons ~7x the pairs; 3 seeds in one run could pass Kaggle's 12 h)
  "10-baseline-s1b  |10_baseline_btc.ipynb             |hthlin              |SEEDS=1"
  "10-baseline-s2b  |10_baseline_btc.ipynb             |berryyusilee        |SEEDS=2"
  "10-baseline-s3b  |10_baseline_btc.ipynb             |berryyusilee        |SEEDS=3"
  "11-fop-s1b       |11_fop.ipynb                      |ngnnguynchn         |SEEDS=1"
  "11-fop-s2b       |11_fop.ipynb                      |chnnhnnguyn         |SEEDS=2"
  "11-fop-s3b       |11_fop.ipynb                      |trngminhhieu        |SEEDS=3"
  "22-xall-t3       |22_xall_t3.ipynb                  |thanhthaoph         |RUN=1"
);;
2c) DATASETS=$DS,$REL-feats-p; GPU=; INTERNET=; RUNS=(
  "12-ib-zeroshot-b |12_imagebind_zeroshot.ipynb       |nammo0              |RUN=1"
);;
1x) DATASETS=$DS,nhattruongdev/musan-noise,bnarayanareddy/rir-noises-dataset; GPU=--gpu; INTERNET=; RUNS=(
  # 27/11 17:10: dòng 4 = XM-ALIGN (thay CAV-MAE đã bỏ), một seed mỗi notebook, không cần Internet
  "13-xmalign-s1    |13_sota1_xmalign.ipynb            |nguyenlethaonhi123  |SEED=1"
  "13-xmalign-s2    |13_sota1_xmalign.ipynb            |nguynthanhnhnn      |SEED=2"
  "13-xmalign-s3    |13_sota1_xmalign.ipynb            |phanvnhtrng         |SEED=3"
);;
1r) DATASETS=$DS,$REL-feats-p,$REL-recog-p; GPU=; INTERNET=; RUNS=(
  # 27/11 20:00: dòng 9 phần 1 (bộ chiếu nhận dạng, CPU); notebook 25 đẩy tay cùng tài khoản, gắn output 24 (--kernels) + relay streams
  "24-rec           |24_bo_chieu_nhan_dang.ipynb       |tranthuytien2511    |RUN=1"
);;
3) DATASETS=$DS,$REL-feats-p,$REL-adapt-p; GPU=--gpu; INTERNET=--internet; RUNS=(
  "20-rfx           |20_rfx_lpca.ipynb                 |nguynlcnhtho        |RUN=1"
  "21-ca            |21_ca_ispa.ipynb                  |berryyusilee        |RUN=1"
);;
4) DATASETS=$DS,$REL-streams-p; GPU=; INTERNET=; RUNS=(
  "23-icfusion      |23_icfusion_full.ipynb            |nammo0              |RUN=1"
  "30-khung         |30_khung_ispa_lpca_caif.ipynb     |nammo0              |RUN=1"
);;
5) DATASETS=$DS,$REL-streams-p,$REL-final-p; GPU=; INTERNET=; RUNS=(
  "40-bang          |40_bang_tong_hop.ipynb            |nammo0              |RUN=1"
);;
*) echo "wave 1|1x|1r|2|2c|3|4|5"; exit 1;;
esac
for line in "${RUNS[@]}"; do
  IFS='|' read -r name nb acc env <<< "$line"
  name=$(echo $name); nb=$(echo $nb); acc=$(echo $acc); env=$(echo $env)
  if [ $# -gt 0 ] && [[ ! " $* " =~ " $name " ]]; then continue; fi
  echo "== $name -> $acc/flag-2027-r01-$name ($env)"
  if [ "${SMOKE:-0}" = 1 ]; then MODE=(--smoke "SMOKE=1"); else MODE=($GPU); fi
  python kaggle/kapi.py push "$NB/$nb" --account "$acc" --slug "flag-2027-r01-$name" "${MODE[@]}" $INTERNET \
      --datasets "$DATASETS" --secret HF_TOKEN --env "$env" 2>&1 | grep -v "outdated" | tail -1
done
