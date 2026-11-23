# a_uprime: changes from the original step

Original step: CPU, team machine, 12/11/2026 01:03 (UTC+7), `kaggle/evalrun_chain.sh` lane Z (line 63; log
`original/evalrun_chain_2026-11-12.log`). It built `Experiment/EVALPATH-U/eval_out/submission_U_eval.zip` (sha256 `c07002f4cf0d9e78…`),
submitted as CodaBench submission 1048977 (Evaluation 18.50 = 15.31 / 13.72 / 24.04 / 20.95). The exact commands are in
`original/SOURCE.json` (`commands_as_run`).

**Script code: no change.** The three files in `tree/` are byte copies (sha256 in `stage.json` `tree_sha256`) and are byte-identical
to the same files in `stages/50_eval/a_factor/tree/`:

| file in `tree/` | copied from | note |
|---|---|---|
| `Experiment/EVALPATH-U/make_eval_zip.sh` | same path | unchanged since 3/11; the file that ran |
| `Experiment/EVALPATH-U/check_eval_zip.py` | same path | unchanged since 3/11; the file that ran |
| `Experiment/XTEAM-03/run.py` | `release/fourfusion_flag2027/Experiment/XTEAM-03/run.py` (3/11) | **the version that ran on 12/11.** The repository file was edited on 15/11 (optional `XT_W`, unset = unchanged); today's file is kept as `original/XTEAM-03_run_current_2026-11-15.py`. |

## Changes in how the commands are run

| # | where | old (12/11) → new | why | effect on numbers | type |
|---|---|---|---|---|---|
| 1 | working directory (cell 2) | the repository root → a copy of the repository layout under `/kaggle/working/tree` holding the three scripts and the two inputs at the paths the run read (`Experiment/EVALPATH-U/eval_out/{f1s_eval.zip, rfs_eval.zip}`) | the step must not write into the repository | none (same scripts, same relative paths) | path |
| 2 | the two inputs (cell 1) | downloaded by the chain from the two kernels → read from the kernel outputs when attached, else from the flat names `f1s_eval.zip` / `rfs_eval.zip` (attached file, `FF_DATA/05_scores`, `FF_SCORES`, `assembly/inputs`; same order as `a_factor`); sha256 compared with the two files of 12/11 and asserted under `FF_MODE=assemble` / `FF_STRICT=1` | the runner gives the stage its inputs | none | path |
| 3 | environment of the subprocess (cell 2) | inherited → inherited minus `XT_W`; `PATH` prefixed with the folder of the running Python | `XT_W` did not exist on 12/11 (unset = 1 : 1); `make_eval_zip.sh` calls `python` | none | variant |
| 4 | `--counts` (cell 2), only when `FF_SMOKE=1` | `--counts "$CNT"` → no count check | smoke runs of the upstream stages hold fewer pairs | none in normal runs | wiring |
| 5 | how `bash` is started (cell 2) | `bash` from the shell → `FF_BASH` if set, else on Windows the Git Bash next to `git`, else `bash`; output written to `/kaggle/working/a_uprime_sh.log` and printed | on Windows the first `bash` is often the WSL launcher, and `make_eval_zip.sh` runs `tee /dev/stderr`, which Git Bash cannot open when stderr is a pipe. On Linux / Kaggle / Docker this is plain `bash` as before | none | path |
| 6 | cell 3 (new) | — → member sha256 of the zip compared with submission 1048977 (asserted under `FF_MODE=assemble` / `FF_STRICT=1`); optional Spearman per file against the submitted zip when it is found; copy to `/kaggle/working`, `a_uprime_report.json` | verification only; the zip of cell 2 is not modified | none | — |

The zip file itself is not byte-identical to `c07002f4…` (the zip entries hold the build time); its four members are. Verified on
22/11/2026: with the two saved inputs, all four members equal submission 1048977 (`assembly/assemble_uprime.py` and this stage).
