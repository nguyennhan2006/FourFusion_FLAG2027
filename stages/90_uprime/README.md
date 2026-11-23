# 90_uprime: the second system U′ (CodaBench submission 1048977, Evaluation 18.50)

U′ is the system the team fixed **before** the Evaluation phase: the sum of two −logit scores, 1 : 1, pair by pair,

    score(pair) = (−logit F1s′) + (−logit RFS)

- **F1s′**: identity-classification family. It is the same zip (`f1s_eval.zip`, stage `e112f1sx`) that the 13.54 chain reads, so
  every F1s′ stage (`50_eval` and its upstream stages) is shared with the 13.54 chain.
- **RFS**: pair-contrastive family, the projector **without** the FACTOR-01 blocks `f_c5s` / `v_rl` that RFX adds. It uses the same
  bundle (`t163b`) and the same ORIGINAL LoRA C1 (`lora_C1.pt` sha256 `b97372e3…`, 210 MAV-Celeb v1 clips of 70 persons;
  `../40_R_family/C1_VARIANTS.md`, `docs/COMPLIANCE_NOTES.md` §6).

Submitted zip: `Experiment/EVALPATH-U/eval_out/submission_U_eval.zip` (team machine, 12/11/2026 01:03 UTC+7), sha256 `c07002f4cf0d9e78…`,
Evaluation 18.50 = 15.31 / 13.72 / 24.04 / 20.95 (no_gender English, no_gender Bangla, gender English, gender Bangla).
Member hashes: `configs/expected_sha256.json` key `uprime_1048977`.

## Stages of this group

| stage | original run | kind | role | machine, time of the run | reads |
|---|---|---|---|---|---|
| `t163p_rfs` | `ngnnguynchn/flag-2027-nb-163-rfs-p` (04/11 02:16) | train | RFS artifact → `datasets/ngnnguynchn/flag2027-rfs-art-p` | Kaggle T4 x2, 8 min | `t163b`, `l_lid_strict`, ORIGINAL C1 (saved only) |
| `e163i_rfs` | `ngnnguynchn/flag-2027-nb-163i-rfs-eval` (11/11 15:53) | infer | RFS scores of the four Evaluation lists → `rfs_eval.zip` | Kaggle T4, 35 min | `t163p_rfs`, `raw_evalphase` |
| `a_uprime` | `kaggle/evalrun_chain.sh` lane Z (12/11 01:03) | assemble | U′ zip = F1s′ + RFS | CPU, seconds | `e112f1sx`, `e163i_rfs` |

Exactness: `t163p_rfs` and `e163i_rfs` are `exact-pulled` (the notebooks pulled from Kaggle on 22/11/2026; Kaggle keeps one version of
each kernel, which is the run U′ used). `a_uprime` runs byte copies of the three scripts that ran on 12/11 (`local-script`).
What changed from the original runs: each stage's `CHANGES.md` (upload disabled, organisers' `gender.csv` redacted, smoke-only C1
guard in `t163p_rfs`; no code change in `e163i_rfs`; working copy, `XT_W` drop and Windows `bash` lookup in `a_uprime`).

## How to run

The default target of the runner is still the 13.54 zip (`final_verify`). U′ is selected with `FF_TARGET=a_uprime`.

    # (c) assemble, CPU, seconds: needs FF_DATA/05_scores/{f1s_eval.zip, rfs_eval.zip}
    python assembly/assemble_uprime.py --inputs <FF_DATA>/05_scores
    FF_DATA=<FF_DATA> FF_WORK=<work> FF_TARGET=a_uprime python runner/ffrun.py run --mode assemble

    # (b) infer: Evaluation media + saved checkpoints (03_checkpoints/rfs_art and the F1s′ checkpoints), GPU
    FF_DATA=<FF_DATA> FF_WORK=<work> FF_TARGET=a_uprime python runner/ffrun.py plan --mode infer
    FF_DATA=<FF_DATA> FF_WORK=<work> FF_TARGET=a_uprime python runner/ffrun.py run  --mode infer

    # (a) train: also re-learns the RFS projector (t163p_rfs) with the ORIGINAL C1
    FF_DATA=<FF_DATA> FF_WORK=<work> FF_TARGET=a_uprime python runner/ffrun.py run --mode train

`ffrun.py plan` prints a note that `configs/modes.json` lists the stages of the 13.54 target; with `FF_TARGET=a_uprime` the list
differs, and the note can be ignored. On Windows, `a_uprime` and `assemble_uprime.py` start Git Bash (set `FF_BASH` to choose
another bash); on Linux, Kaggle and Docker they run `bash`.

## Verification (22/11/2026)

| check | result |
|---|---|
| `python stages/90_uprime/_tools/check_uprime.py` | ALL OK: both notebooks rebuild `stage.ipy` byte for byte; SOURCE / DECODED hashes; no organisers' file; C1 guard; `[cell]` rule; tree = `a_factor` tree; configs |
| `python assembly/assemble_uprime.py` with the two saved inputs | OK: the four members equal submission 1048977 |
| `FF_TARGET=a_uprime python runner/ffrun.py run --mode assemble` | stage `a_uprime` done, `verify submission_U_eval.zip: 4 member hashes all match` |
| `rfs_eval.zip` of the Kaggle run vs the team machine copy | identical (sha256 `eee9be58…`) |
| `manifest_final.json` of `flag2027-rfs-art-p` vs `run_report.json` `artifact_manifest` of `e163i_rfs` | identical (`lora_C1.pt` = `b97372e3…`) |
| GPU re-runs of `t163p_rfs` / `e163i_rfs` | not done; not bit-identical by nature: compare per file (Spearman ≥ 0.9999) |

## Data (private)

`03_checkpoints/rfs_art` (six files of the Kaggle dataset `ngnnguynchn/flag2027-rfs-art-p`; VoxBlink-derived),
`04_run_outputs/flag-2027-nb-163i-rfs-eval/FLAG_RF_E2E/{submission.zip, run_report.json, embeddings.npz}`, `05_scores/rfs_eval.zip` and
`05_scores/submission_U_eval.zip` are shared with the organisers only, like the rest of `FF_DATA` (`docs/DATA.md`).
