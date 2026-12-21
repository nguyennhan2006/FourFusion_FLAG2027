# Research branch `r01-clean`: the clean notebook chain on the r01 data

This branch is **not** the Evaluation submission (that is `main`, 13.54). It holds the code we use after the challenge to
re-measure ideas on one dataset and one protocol, for a follow-up analysis paper. Branches `repro/<id>` start from here; each one
adds a single idea, its pre-registered rule and its aggregate results.

## Layout

| Path | What |
|---|---|
| `kaggle/clean_nb/src/NN_*.py` | Notebook sources (percent format). Only edit these. |
| `kaggle/clean_nb/make_nb.py` | Builds `NN_*.ipynb` from `src/`; checks that every code cell compiles and starts with a `[cell]` print. |
| `kaggle/clean_nb/build_*.py` | Builds notebooks that reuse the cells of notebook 34 (or 32, 36). |
| `kaggle/clean_nb/push_abl.py` | Pushes one Kaggle run per arm of an `arms.tsv` (env `ABL`, `ABL_TAG`). |
| `kaggle/clean_nb/sync_outputs.py`, `relay.py` | Download run outputs; gather outputs into a private dataset for the next notebook. |
| `kaggle/kapi.py` | Kaggle API wrapper. Credentials are read from a file outside the repository. |
| `Experiment/ISPA-FACTOR-01/score.py`, `Experiment/SUBSET-01/run.py`, `paper/p2_analysis/estim.py` | Local scoring of the fused system H7s: cross-fitted fuser, official EER estimator, person-level bootstrap. |
| `Experiment/ABL-01/` | Arms and rule of the component ablation that every `repro/*` branch is compared with. |
| [`Experiment/README.md`](Experiment/README.md) | Component analysis of H7s after fusion: 28 experiments, their rules, code and aggregate results. |

The README of `kaggle/clean_nb/` describes each notebook (in Vietnamese).

## Data

r01 = organisers' training data + MAV-Celeb v1 / v2 + VoxCeleb2 + VoxBlink, with every speaker whose speech is Bengali removed
(per-person language identification), 196 labelled identities and 17 801 auxiliary identities. External check set: SpeakingFaces
(140 people, CC BY 4.0). The data and every derived feature live in **private** Kaggle datasets, because they contain the
organisers' data and VoxBlink material (CC BY-NC-SA, no redistribution). None of it is committed; result files here
and in the `repro/*` branches hold aggregate numbers only.

## Protocol shared by the `repro/*` branches

- Measures: M_OOF4 (four cells, five folds, labelled identities held out) and M_MAV are in the rule; VAL4 (development
  validation) and SpeakingFaces are reported.
- Each idea is measured twice: as a stand-alone score, and inside H7s (the stream is added or swapped; the fuser is refitted).
- Labels: harm / help when |Δ| ≥ 0.3 EER and the 95 % person bootstrap interval excludes 0; equivalent when the 90 % interval
  lies inside ±0.3; otherwise inconclusive.
- The rule of each idea is written in its README **before** the run and is not changed afterwards.
