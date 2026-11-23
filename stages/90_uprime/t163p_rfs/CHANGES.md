# CHANGES: `t163p_rfs` (ngnnguynchn/flag-2027-nb-163-rfs-p)

Source of `stage.ipy`: `original/flag-2027-nb-163-rfs-p.redacted.ipynb`, a redacted copy of the notebook pulled from Kaggle on
22/11/2026 (`kaggle kernels pull ngnnguynchn/flag-2027-nb-163-rfs-p`; md5 `3f3ce842a2070c75247a15a8e06b324d`, sha256
`b6c3dc2807fe3bed…`; exactness `exact-pulled`). Kaggle keeps only the latest version of the kernel, which is the run used by U′
(kapi_runs line 1330, 04/11/2026 02:16 UTC+7, pushed md5 `90b8813022413783e37e6742ad547721`; the pulled file is re-serialised by
Kaggle, so its md5 differs from the pushed one). Run: GPU, start 2026-11-03 19:16:44 UTC, 470 s, log `selfcheck OK` and `P done [436s]`.

Rebuild rule (same as `stages/40_R_family`): every non-empty code cell, CRLF -> LF, the patches below in this order (each must match
exactly `count` times), cells joined by `\n# <<<FF-CELL>>>\n`; result sha256 `a64185d2c87d698fe7d6b58e6ebac213b3f77fa3c3d0eb168e7b65e28ff0f29a`
(6 cells). Checked by `python stages/90_uprime/_tools/check_uprime.py`.

This is the notebook family of `t163p_c5rl` (FLAG_163, `RFS_MODE=P`) **without** the FACTOR-01 extra blocks (no `RFS_CFG`): the RFS member
of U′ is the pair-contrastive projector without `f_c5s` / `v_rl`. The same bundle (`t163b`, rebuilt 04/11 02:10) and the same ORIGINAL
LoRA C1 are attached.

## A. Changes made when copying the pulled notebook into `original/` (redaction)

1. **notebook cell 2 (0-based, markdown counted), `("train/gender.csv", ...)` literal** - type `redaction` (organisers' data).
   - old: gzip + base64 literal, 228 characters (sha256 of the literal `5af7e8b8d87b0d1d…`), decoding to 560 bytes with sha256
     `fd7991a3353b9f90…` = the organisers' `meta_file_train_set.csv` (70 lines `idNNN,f|m`).
   - new: the placeholder string `FF-REDACTED:organisers-file:meta_file_train_set.csv:560-bytes:sha256=fd7991a3…`.
   - why: the repository must not carry organisers' data; every FLAG_163-family notebook embeds this file as `train/gender.csv`.
   - effect on numbers: none (in `RFS_MODE=P` no code reads the file; patch 4 below puts it back from the organisers' file in mode B only).

`original/decoded/` holds the other embedded files byte-exact (`train/rfs_train.py` sha256 `98aa07ae…`, `train/assemble.py`,
`ref/flag_final_core_092.py`); `train/gender.csv` is listed in `DECODED.json` as withheld.

## B. Patches (`stage.json` -> `patches`, applied in this order)

Patches 2-5 are the same text as patches 2-4 and 6 of `t163p_c5rl` (only the dataset name of patch 2 differs).

2. **notebook cell 0, line 4** - type `upload`.
   - old (1 hit): `os.environ['RFS_UPLOAD'] = 'ngnnguynchn/flag2027-rfs-art-p'`
   - new: `# FF: upload disabled, the output folder becomes a runner artifact (CHANGES.md). Original: os.environ['RFS_UPLOAD'] = 'ngnnguynchn/flag2027-rfs-art-p'`
   - why: the run uploaded its output folder to the Kaggle dataset `ngnnguynchn/flag2027-rfs-art-p` with kagglehub; here the runner keeps
     it as the artifact `datasets/ngnnguynchn/flag2027-rfs-art-p` (`FF_DATA/03_checkpoints/rfs_art`).
   - effect on numbers: none.

3. **notebook cell 2, line 7** - type `redaction`: the `("train/gender.csv", "FF-REDACTED:…"), ` entry is removed from the embedded-file
   loop. Effect on numbers: none.

4. **notebook cell 2, line 8** - type `redaction`: after the loop, `if MODE == "B":` copies `meta_file_train_set.csv` from the attached
   organisers' data to `train/gender.csv`, with the sha256 asserted equal to the embedded copy. Only `assemble.py` (mode B) reads the
   file; in mode P nothing is written. Effect on numbers: none.

5. **notebook cell 3, line 19** - type `variant`: with `FLAG_SMOKE=1` the original code writes a stand-in `lora_C1.pt`
   (`{"params": [zeros(2)]}`), which mode P copies into `rfs_art/`. The patch copies the mounted ORIGINAL C1 instead (always present:
   input `resolve: saved_only` + `variant.require_files`), so the runner's variant check (every `lora_C1.pt` = `b97372e3…`) does not stop
   smoke runs. Mode P only copies this file, never loads it. Effect on numbers: none (smoke path only).

No `RFS_XDIRS` patch (patch 5 of `t163p_c5rl`): the decoded `rfs_train.py` of this run (`98aa07ae…`, the file of `t163l_orig`) is older
than the c5rl version and has no `_xload` and no `/kaggle` path.

## C. Kept as in the original run (on purpose)

- Inputs: exactly the datasets the run attached (`flag2027-lid-strict-p`, `flag2027-rfs-bundle-p`, `onnhqunhh/flag2027-rfs-lora-p`).
- Every other line of every cell, the embedded code, the `[boot]` / `[cell]` lines that kapi inserted at push time, the pip calls.
- The ORIGINAL LoRA C1 (`lora_C1.pt` sha256 `b97372e3…`, trained on 210 MAV-Celeb v1 clips of 70 persons; see
  `docs/COMPLIANCE_NOTES.md` §6 and `stages/40_R_family/C1_VARIANTS.md`). The C1 fixes made later are not applied: U′ was built with this file.

## D. `stage.json` outside the code

- `inputs` -> `datasets/onnhqunhh/flag2027-rfs-lora-p`: `resolve: saved_only` and `variant.require_files` (`lora_C1.pt` = `b97372e3…`),
  as for every C1 consumer of `stages/40_R_family`.
- `verify`: `rfs_art/lora_C1.pt` exact (byte copy of the input); `projector_Q.pt`, `final_params.npz`, `split.json`, `fuse_report.json`,
  `manifest_final.json` as `info` (GPU training is not bit-identical; the saved files are the artifact U′ used, `OUTPUTS.sha256`).
- `skip_with`: `03_checkpoints/rfs_art` (the six files of the Kaggle dataset, downloaded 22/11/2026; the dataset was never versioned
  again after the run, and its `manifest_final.json` equals the `artifact_manifest` in the `run_report.json` of `e163i_rfs`).
- `compute.gpus` 2: the run had Kaggle T4 x2 (log `gpus 2`); the code uses one device.
