# e163i_rfs: changes from the original run

**Code changes: none.** `stage.ipy` = the 5 code cells of `original/flag-2027-nb-163i-rfs-eval.ipynb`, verbatim (sha256
`6aed85cf82d26320852dd1f1d0067b39bd908b23b2281f29108a057ea1fffc2d`). The notebook was pulled from Kaggle on 22/11/2026
(`kaggle kernels pull ngnnguynchn/flag-2027-nb-163i-rfs-eval`, md5 `a31d15497b7e30f6f2e3d8ca697ff74c`); it is the only version of the
kernel and holds no embedded organisers' or dev data, so it is kept unredacted.

Original run: `ngnnguynchn/flag-2027-nb-163i-rfs-eval`, pushed 11/11/2026 15:53 (UTC+7) by `kaggle/rfs_eval_push.sh rfs` (kapi_runs
line 1444, pushed md5 `48856ed17c9feba457dee023929c705f`), GPU T4, start 08:54:01 UTC, about 35 min. Before the push the script ran
`python kaggle/patch_163i_eval.py <copy> --data-root /kaggle/input/datasets/ngnnguynchn/flag2027-evalphase-p` (DATA_ROOT and the pinned
ImageBind mirror); that patch is part of the original code. Neither `kaggle/patch_163i_factor.py` (FACTOR-01 blocks) nor
`kaggle/patch_163i_dataroot.py` (added 15/11) was applied, and neither is applied here.

Output used by U′: `FLAG_RF_E2E/submission.zip` (sha256 `eee9be58fd0321bc…`), copied on 11/11 16:38 to
`Experiment/EVALPATH-U/eval_out/rfs_eval.zip` on the team machine (same bytes; `configs/expected_sha256.json` key `rfs_eval`).

## Differences from stage `e163i` (the RFX run of the 13.54 chain)

| item | e163i (13.54) | e163i_rfs (U′) |
|---|---|---|
| projector artifact | `datasets/ngnnguynchn/flag2027-rfsfxc5rl-art-p` (RFS + FACTOR-01 blocks `f_c5s`, `v_rl`) | `datasets/ngnnguynchn/flag2027-rfs-art-p` (RFS, no extra blocks) |
| push patches | `patch_163i_eval.py` + `patch_163i_factor.py` | `patch_163i_eval.py` only |
| run | `thanhhuyen11/…-rfsfxc5rl-eval`, 13/11 | `ngnnguynchn/…-rfs-eval`, 11/11 |
| LoRA C1 | ORIGINAL (`b97372e3…`) | ORIGINAL (`b97372e3…`) |

## Decisions that are not code changes

| item | decision | effect on numbers |
|---|---|---|
| variant | the artifact input must hold the ORIGINAL `lora_C1.pt` (`b97372e3…`) and the `manifest_final.json` of the run (`5b99ea48…`), `variant.require_files` with `applies_to: [saved, attached]`; the C1-fix artifacts are in `variant.forbid_artifacts`. Evidence: the saved `run_report.json` `artifact_manifest` lists exactly these files. | this is what makes the stage the U′ one |
| `DATA_ROOT` mount | as `e163i`: the constant `/kaggle/input/datasets/ngnnguynchn/flag2027-evalphase-p`; that input must hold `eval_set.zip` extracted (top folder `evaluation_phase/`). | none |
| inputs | `chnnhnnguyn/external-data-mavceleb` and `ngnnguynchn/flag2027-raw-v4-p` stay attached as in the run. | none |
| runner rewrite inside `CORE_SOURCE` | as `e163i`: the runner's `/kaggle/input` rewrite also hits one docstring line of the `CORE_SOURCE` literal, so a re-run's `run_report.json` `code_sha256` is not `3cad7b8a…`. | none (docstring only) |
| re-runs | GPU / library re-runs are not bit-identical: compare the zip per file (Spearman ≥ 0.9999). Byte equality holds for the saved outputs (`verify`, `original/OUTPUTS.sha256`). | — |
