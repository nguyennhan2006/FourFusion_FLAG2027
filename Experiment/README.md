# Component analysis of the fused system H7s

What does each part of a fused face–voice verifier contribute once everything is fused, and how much of a gain on one
stream reaches the system? This folder holds the rules, code and aggregate results of the experiments that answer it.

H7s (branch [`h7s`](https://github.com/nguyennhan2006/FourFusion_FLAG2027/tree/h7s)) fuses ten streams in seven groups:
LPCA cosine, LPCA norms, ISPA cosine, XALL, T3, CCA and age. Its score is the sum of two logistic-regression logits.

- The README of each experiment is in Vietnamese. The rule and the prediction come first, the result after. An analysis
  that was specified after some results were known says so.
- **M_OOF4** is the mean EER of four out-of-fold cells (196 labelled people). **M_MAV** is the same over the MAV-Celeb
  v1 / v2 cells. **VAL4** is the held-out set (28 people). Δ is in EER points, and a positive Δ means the change is worse.
- Labels: *harm* / *help* when |Δ| ≥ 0.3 and the 95 % interval (faces resampled by person) excludes 0; *equivalent* when
  the 90 % interval lies inside ±0.3; otherwise *inconclusive*.

## Main results

H7s scores 21.15 on M_OOF4, 24.79 on M_MAV and 20.08 on VAL4.

1. **The three ways of crediting a group disagree.** Added up over the seven groups on M_OOF4, the gain is 33.3 when each
   group is used alone, 11.7 as Shapley values and 2.2 when each group is removed (M_MAV: 33.5, 11.2, 1.7).
   The LPCA and ISPA cosines rank first and second in every version of the game on these two measures. → `CONDBASE-01`, `NESTSUB-01`
2. **The fuser design matters little here.** None of the seven design changes gives a detectable gain or loss in EER. A joint logistic
   fuser and gradient boosting are inconclusive against H7s (+0.03 and +0.20). An untrained average is 3.5 points worse.
   → `FUSERABL-01`, `NESTFUSER-01`, `FUSERCTL-01`
3. **Gains on one stream shrink after fusion.** Among the 33 of 48 single-factor training changes that move their own stream by at
   least 0.3, the median ratio of system effect to stream effect is 0.13. → `ATTENFIX-01`
4. **The disagreement in point 1 recurs on two external corpora** (used-alone sum / Shapley sum: 2.66 on SpeakingFaces, 2.61 on MAV-Celeb v3,
   2.85 on M_OOF4). The Shapley ranking agrees less well with
   M_OOF4 on SpeakingFaces (Kendall τ 0.52) than on MAV-Celeb v3 (0.81). → `SFSUB-01`, `EXTV3-01`
5. **H7s is overconfident:** 0.08 to 0.14 bit of its Cllr is calibration loss, mostly from the LPCA logit. → `CALIB-01`

## Experiments

| Question | Folder | What it does |
|---|---|---|
| Groups | `SUBSET-01` | Refits the fuser on all 128 subsets of the seven groups (the source of most tables below) |
| | `KEEPONLY-01` | Keeps one group or a pair; first version of the game, whose empty system has no score |
| | `CONDBASE-01` | Main version of the game: the empty system still has the gender and age conditions |
| | `FROZEN-01` | Masks a group without refitting the fuser |
| | `NESTSTACK-01`, `NESTSUB-01` | Repeats removals, the game and masking with heads retrained inside each fold |
| Fuser | `FUSERABL-01`, `NESTFUSER-01` | Seven design changes, logit weight and regularisation; cross-fitted and nested |
| | `FUSERCTL-01` | Three other fuser families: joint logistic, gradient boosting, untrained average |
| | `SUBC-01` | Regularisation strength in the subset game |
| | `CALIB-01` | Calibration (Cllr) of H7s and its variants |
| Training recipe | `ABL-01` | 46 single-factor changes to the heads |
| | `ISPA-FACTOR-01` | Pre-registered questions Q1–Q4′: why LPCA and ISPA differ |
| | `CLOOB-01` | InfoLOOB and Hopfield retrieval in place of InfoNCE in LPCA |
| | `ATTENFIX-01` | Effect on the stream against effect on the system, 48 changes |
| | `NESTARM-01`, `SEEDREP-01` | Key changes repeated with nested heads and with other seeds |
| Uncertainty | `EERPIN-01` | Official EER estimator for every comparison |
| | `MULTI-01`, `ISREV-01` | Correction for multiple comparisons; retraining without the flagged auxiliary people |
| | `ACTORBOOT-01` | Resampling both faces and voices (dyadic) and by person |
| | `BOOT10K-01`, `REVSTAT-01`, `SENS10K-01` | The main results and the sensitivity checks with 10 000 resamples |
| | `VALDUP-01` | Leaves out people flagged as likely duplicates of auxiliary people |
| External corpora | `EXTSF-01`, `SFSUB-01` | SpeakingFaces (140 people): comparisons E1–E7 and the subset game |
| | `EXTV3-01` | MAV-Celeb v3 (32 people after the duplicate check, English and German): both analyses |

## What is not here

- Score tables per trial, features, audio and images. They come from the organisers' data, VoxCeleb2 and VoxBlink (no redistribution).
- The list of 74 auxiliary people excluded in some runs. `arms.tsv` shows `<list withheld>`; `ISPA-FACTOR-01/audit_overlap.py`
  rebuilds the list from the face features.
- Kaggle account names, replaced by `<owner>` or `<account>`. Put your own names there before running.
- Notes on internal planning files: `docs/PLAN_*.md` and `docs/RUNS.md` are mentioned in the READMEs but are not on this branch.
- The script that splits the raw downloads into the r01 set (`make_split`), which `ISPA-FACTOR-01/make_urdu.py` and
  `make_bonus_manifest.py` import. The builder of the Hindi trials is `tools/make_hindi.py` on branch `h7s`.
- The published methods trained for 500 epochs, because not all of those runs had finished.

## Running it again

The scripts need the stream tables of the heads, so train those first:

1. Build the notebooks with `kaggle/clean_nb/make_nb.py`; run 01–05 and 09 (features, folds), then 20, 21, 22 (heads).
   `kaggle/clean_nb/push_abl.py --arms <arms.tsv>` starts one run per row.
2. Put the outputs in `E:/FLAG2027_r01_outputs/<account>__<run>/`, or change `OUTPUTS` in `ISPA-FACTOR-01/score.py` and
   `scripts/r01/dev_all_arms.py`.
3. From the repository root, run `scripts/r01/dev_all_arms.py`, then `Experiment/SUBSET-01/run.py build`, then
   `Experiment/EERPIN-01/run.py`. The other analyses read their tables; the docstring of each script names its inputs.
   `BOOT10K-01/pack.py` writes `fuser_core.py`, the fuser module that the 10 000-resample scripts import.

`NLREG-01/score.py` and `SOLO-01/score.py` are helpers of the SpeakingFaces and MAV-Celeb v3 scoring; those two experiments are
not part of this analysis.

Notebook 21 computes the voice before the face in the auxiliary batches since 5 December (`UTT_W` option), so dropout draws
different masks than in the H7s runs of November. A rerun of an ISPA head therefore differs from them as another seed would.
