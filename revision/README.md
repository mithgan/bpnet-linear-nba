# Revision analyses (October 2026)

This folder holds the code, corrected labels and results for *Interpretable Per-Body-Part Injury
Prediction in the NBA: How Close a Linear Model Comes*. `reference/v70_run.py` and
`data/injuries_derived.csv.gz` are the originally submitted versions, kept unchanged. The scripts
that fit models check these files before fitting anything; the helper, comparison and
data-preparation scripts do not.

## Where each number in the paper comes from

| In the paper | File |
|---|---|
| Section 2.2, the label correction and its 74.9% to 90.1% agreement | `d6/d6keep.json`, written by `d6_corrected_labels.py` |
| Section 2.5, the 21 graph variants | `graph_variants.md` |
| Table 4 | `results/feature_tiers_d6keep.json`, `results/feature_tiers_ep_d6keep.json`; regression rows from `results/glm_pregame_d6keep.json` |
| Table 5 | `results/no_same_game_d6keep.json`, `results/no_same_game_ep_d6keep.json` |
| Table 5, tuned rows | `results/baseline_regularisation_d6keep_pregame_cext.json` |
| Table 5, regression row | `results/glm_pregame_d6keep.json` |
| Table 5, intervals | `results/paired_intervals_d6keep.json` |
| Section 3.2, the five further variants | `../reference/v70_table2.json` (submitted inputs and labels) |
| Table 6 | `results/robustness_d6keep_pregame.json` |
| Table 7 and every regression coefficient | `results/glm_pregame_d6keep.json`, under `inference`, then the label, then `coefficients` |
| Table 8 | `results/recency_check_d6keep.json` |
| Section 3.3, partial pooling | `results/partial_pooling_d6keep.json` |
| Section 3.4, calibration, and Figure 3 | `results/calibration_d6keep.json`, `results/calibration_ep_d6keep.json`; drawn by `../figures/render_decision_curves.py` |
| Section 3.4, without the 1,392 unconfirmed labels | `results/no_same_game_d6.json`, `results/no_same_game_ep_d6.json`, `results/glm_pregame_d6.json` |

## What changed relative to the submitted analysis

| | Submitted | Revision |
|---|---|---|
| Inputs | all 145 columns, 110 of them from the target game | the 35 columns known before tip-off (`feature_timing.json`); all 145 kept as a comparison |
| Labels | `data/injuries_derived.csv.gz` (v1) | corrected body parts, `d6/injuries_derived_d6keep.csv.gz` (see below); v1 is unchanged |
| Outcome | y_next (7 days) and y_pre | the same two, plus an episode-aware version of each (`episode_label.py`) |
| Protocol | one run per number | every number from two independent runs that must agree (`compare_replicates.py`) |

### Corrected labels (`d6_corrected_labels.py`, `d6/`)

The v1 attribution step pooled all three injury sources for every season. It also gave records
with a missing or over-365-day return date an open end, so an old ProSports record could supply
the body part for every later absence of the same player. The code is
`scrapers/i5_derive_absences.py`, `attach_body_parts`: line 138 clears long returns, line 153
gives them an open end, and line 155 lets the first record read win ties.

The correction allows a record to supply a body part only if it began during the absence and has
a usable return date. It re-attributes 704 absences. Spans, ids and all other columns are identical
to v1.

- `injuries_derived_d6keep.csv.gz` (**primary**): the 704 re-attributions only. The 1,392
  absences with no admissible record keep their v1 body part.
- `injuries_derived_d6.csv.gz` (strict bound, sensitivity analysis): also sets those 1,392 to
  Unknown.
- `d6keep.json` and `d6.json`: agreement with the NBA's official injury reports, overall and by
  source. Whole-file agreement is 74.9% for v1, 90.1% for keep and 93.5% for strict. The 704
  changed labels agree 1% before and 95% after.

`d6_labels.apply(G, path)` rebuilds the harness's labels and history inputs from either file.
Controls C1-C3 first assert that the v1 file reproduces the published arrays bit for bit.

### Episode-aware label (`episode_label.py`)

Coded absences at the same (player, body part) are merged into one episode when an absence begins
within 30 days of the previous one's end. Only an episode's first absence produces positives.
Everything else is the harness's own rule: the 7-day horizon, the pre-injury game, and the history
inputs.

On the corrected labels:
- y_next positives go from 12,836 to 10,000;
- y_pre positives go from 5,123 to 3,716.

## Scripts

Each analysis script takes `--labels d6keep|d6` and, where it applies, `--label episode`. The
`*_d6keep.py`, `*_ep_d6keep.py` and similar files are thin wrappers that pass those flags, so each
run writes its own result file.

| Script | Answers |
|---|---|
| `no_same_game.py` | Table 5 on pre-game and all-145 inputs, all eleven models, plus a wrong-player-145 control for the target game's statistics |
| `glm_pregame.py` | The pooled logistic regression on pre-game inputs, fitted directly by maximum likelihood: clustered SEs, history contrasts, group tests |
| `glm_refit.py` | The all-145 GLM against BPNet-Linear, and the group test of the game columns (cluster-robust score test, sign-flip reference) |
| `recency_check.py` | The history effect in delay bands |
| `feature_tiers.py` | Table 4 tiers |
| `calibration.py` | Calibration, PR-AUC and decision curves |
| `robustness.py` | Table 6 for BPNet-Linear, BPNet-MLP and CB-long: healthy-only, player holdout, never-seen players, label permutation |
| `partial_pooling.py` | Site-specific deviations shrunk toward the shared coefficients |
| `baseline_regularisation.py` | Per-site logistic regression and XGBoost tuned on the held-out season (`_cext`: wider grid) |
| `paired_intervals_d6keep.py` | Player-and-seed bootstrap intervals for model differences, from stored predictions |
| `matcher_provenance.py`, `d6_compare.py` | The attribution replay, and v1 against corrected results |
| `pred_store.py`, `compare_replicates.py`, `stackdump.py`, `fresh_process.py`, `glm_core.py` | Prediction store, copy comparison and shared code; tests in `tests/` |

`run/queue_v3.sh` and `run/run.sh` are the queue that produced every result. Each item runs once,
then again with `REVISION_REPLICATE=B`, and the two are compared number by number and prediction by
prediction.

## Results (`results/`)

These are the result files, together with the comparisons of the two copies
(`replicate_compare_*.txt`) and the queue's verdict lines (`status_copy_verdicts.txt`).

On the corrected labels, the two copies are identical except for:
- BPNet-GAT, whose message passing uses a GPU `scatter_add` that is not deterministic. Its copies
  differ by up to 0.010 in a single season and about 0.002 in the four-season mean. The paper
  reports the first.
- Per-site logistic regression on all 145 inputs, which differs by at most 0.00003 (solver
  rounding).
- `glm_refit_d6keep.json`, where 4 of 5,397 numbers differ by at most 2e-12.

Three files are on the original labels and are kept for comparison: `no_same_game.json`,
`no_same_game_ep.json` and `glm_pregame.json`. Copies of the first two differ more widely, including
some CatBoost fits. No number in the paper's tables comes from them.

Headline numbers, on corrected labels and pre-game inputs, macro AUC 7-day / pre-injury:
- BPNet-Linear 0.697 / 0.710
- BPNet-MLP 0.702 / 0.725
- BPNet-PLR 0.702 / 0.727
- CB-long 0.702 / 0.726
- GLM 0.674 / 0.705

## Running

The scripts were run inside WSL with the paths fixed at the top of each file:
- `ROOT` is the Windows checkout as WSL sees it;
- `DATA` is `~/nba_data`, holding `game_level_stats_2015_2025.csv`, `injuries_derived.csv`,
  `freeze/features.json` and `v64b_outputs/v64b_results.json`. The two JSON files are in `inputs/`.
- `d6_corrected_labels.py` and `matcher_provenance.py` read an `injury_data/` folder: the three
  `injuries_*.csv` source files from `data/provenance/`, `injuries_derived.csv`, and
  `official_only/report_reasons.csv`, which is `data/provenance/official_report_reasons.csv.gz`.

To run elsewhere:
1. Edit those two paths.
2. Decompress the data and `d6/*.csv.gz`.
3. Install the versions in `../requirements.txt`. The runs used Python 3.10, numpy 2.2.6,
   pandas 2.3.3, scikit-learn 1.7.2, torch 2.5.1+cu121, catboost 1.2.10 and xgboost 3.2.0.
