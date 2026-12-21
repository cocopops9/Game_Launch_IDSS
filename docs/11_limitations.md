[Previous: Secondary models and validation](10_secondary_models_and_validation.md) · [Index](README.md) · **11 Limitations**

# 11. Limitations and implementation notes

> **Interactive:** [Lab step 10](https://cocopops9.github.io/Game_Launch_IDSS/#validation)

An honest decision support system states where its numbers stop being reliable. This chapter separates
**scientific limitations** (properties of the data and the method) from **implementation notes** (specific behaviors of the
current code, each verified by running it). Section 11.3 lists the defects that were found while writing this documentation
and have since been fixed, with their measured effect.

## 11.1 Scientific limitations

| # | Limitation | Evidence | Practical meaning |
|---|---|---|---|
| S1 | **Association, not causation.** The model learns which features co-occur with high owners. | Trading Cards are enabled by Valve after a sales threshold (since 2017); tags describe content, they do not create it. | Treat a what-if gain as "games like this ranked higher", not "this change will add owners". |
| S2 | **Optimistic validation.** The headline 0.725 uses a random split. | Same recipe on a temporal split: 0.432. Without age and year features: 0.670. | For an unreleased game, expect ordering skill closer to 0.43 than to 0.73. |
| S3 | **Exposure time is mixed with quality.** Owners are a 2019 snapshot; older games had more time to sell. | `game_age_days` is the 3rd most important feature. | Part of what the model "knows" is calendar time, which a developer cannot choose. |
| S4 | **Censored, tied target.** Owners are known only as 13 ranges; 68.7% of games share the lowest one. | Tie-free Spearman ceiling on the test set: 0.835. | Distinctions among small games are mostly invisible to the data. |
| S5 | **Coarse confidence labels.** Confidence compares *medians*, which saturate at the lowest owners range. | Four features get lift 0% and "Low" (chapter 8). | "Low" often means "undetectable with medians", not "harmful". |
| S6 | **No uncertainty per prediction.** The app shows one percentile, without an interval. | Absolute percentile error on the test split: median 13.5, 75th percentile 24.3 points. Two nearly identical training runs (with and without the loader's preprocessing) place the default game at 46.7 and 51.8. | Differences of a few points between two configurations are within the noise. |
| S7 | **One snapshot of Steam.** Data end in May 2019. | Release years 1997 to 2019. | Market changes since then (store algorithms, new genres, other platforms) are not represented. |

## 11.2 Open implementation notes (verified on the snapshot run of 2026-12-21)

### Inputs and feature mapping (affect the recommendations)

| # | Behavior | Where | Effect |
|---|---|---|---|
| I2 | Genres *Puzzle*, *Horror*; tags *Atmospheric*, *Retro*, *Fantasy*, *Sci-fi*, *Tower Defense*; features *Shared/Split Screen*, *Steam Leaderboards* map to columns the model does not have. | `new_game.py` options vs `_engineer_features` lists | These inputs never change the result. |
| I3 | 37 of 91 model columns cannot be set from the form, including the most important one, `tag_free_to_play`. | `_build_ranker_features` | The form explores only part of what the model learned. |
| I4 | Hidden defaults `release_year = 2024`, `game_age_days = 100`, `dev_game_count = 1`; publisher columns 0. | `_build_ranker_features` | 2024 and a publisher count of 0 lie outside the training range. |
| I6 | Binary flags use substring regular-expression matching. | `str.contains(..., case=False)` | `Multi-player` matches `Online Multi-Player`, `RPG` matches `JRPG`. |
| I7 | `game_age_days` is measured from 2017-05-01 although the data reach 2019-05-01. | `_engineer_features` | 55.6% of games have age clipped to 0. |
| I8 | `dev_game_count` and `pub_game_count` count games over the whole file, including later releases. | `_engineer_features` | Mild look-ahead: a studio's future output informs its earlier games. |

These are modelling choices rather than defects: changing them alters the trained model and every published number,
so they are documented here and left for a deliberate decision.

### Validation, display and environment

| # | Behavior | Where | Effect |
|---|---|---|---|
| V1 | `temporal_spearman` is a copy of the random-split value. | `_train_ensemble` | No temporal evaluation of the ranker exists in the app; 0.432 was measured for this documentation. |
| V2 | `tag_co_op` has 31 test games, fewer than the 50 the validation requires. | `_validate_improvements` | *Target co-op audience* is labelled Medium. |
| V3 | `effect_pct` divides a rank difference by the number of test games. | `_validate_improvements` | A tiny number with no direct meaning; not displayed. |
| D1 | The readiness score can reach at most 70. | `_analyze_success_factors` | "70%" is the best possible readiness. |
| E3 | Models are not saved to disk; each server start retrains (about 70 s) and each browser session retrains the ranker (about 2 s). | `train_models`, `new_game_page` | Results can differ slightly across XGBoost and pandas versions. |
| E4 | Every training run writes a new `training_report_*.md` into the working directory. | `train_models` | Reports accumulate in the repository folder. |

## 11.3 Issues fixed after the first version of this documentation

Each fix was checked by re-running the full pipeline; the ranker's trees and reference scores are byte-identical before and
after, so the headline Spearman (0.725) and the default percentile (46.7) are unchanged.

| # | Issue | Fix | Measured effect |
|---|---|---|---|
| I1 | The age rating was collected but never passed to the ranker. | `_build_ranker_features` now writes `required_age` and `is_mature`. | The *Premium single-player RPG* preset (18+) moves from 84.4 to 90.3; games rated *Everyone* are unchanged. |
| I5 | *Add Mac & Linux support* set only `platform_count = 3`, leaving `mac = linux = 0`; *Add achievements system* set `has_achievements = 1` with 0 achievements. | `IntelligentRanker._companion_changes` updates the derived columns too. | Default game: Mac & Linux predicted 55.5 (was 53.6), now equal to applying it through the form; achievements system +2.5 (was 0.0). |
| V2 | `platform_count` validation compared `== 1` with `== 0`; no game has 0 platforms, so it was never validated. | It now compares 3 platforms with 1. | 936 vs 3,681 test games, median lift 0%, label Low (was Medium). |
| V4 | "Typical Precision, 75% of predictions within" showed the 25th percentile of errors. | Replaced by the median percentile error, labelled as such, in the app and the training report. | Owners model: 20.7 points. |
| V5 | "Ranking Accuracy 72.5%" displayed `spearman * 100`. | Shown as "Spearman ρ 0.725". | |
| V6 | `analyze_game` described its ranking quality as "Based on cross-validation". | Now "Based on a held-out test split (random 80/20)". | |
| D2 | The *Similar Games* metric was always 0. | Replaced by *Historical Lift*. | |
| D3 | Confidence captions looked up lower-case keys, so they never appeared. | The lookup lower-cases the label. | Captions appear under each improvement. |
| E1 | With pandas 3, owners were not recognized as text and every game got 1,000 owners (Spearman NaN). Column-wise `fillna(inplace=True)` was also ignored under pandas 3. | Non-numeric owners are parsed as ranges; the fills use assignment. | The full pipeline runs under pandas 3.1.2 (Spearman 0.7258, default game 47.7). |
| E2 | Developer-history features were constant (`_range_to_midpoint` received numbers) and misaligned (rows sorted by date were assigned back by position; 44% correct). | Numbers are kept as they are; rows are returned in the caller's order. | 1,193 distinct values, 100% aligned; owners model R² 0.362 to 0.416, Spearman 0.429 to 0.440. |
| R1 | The training report stated an "80/20 split with random_state=42". | It now states the temporal split and its real proportions. | |

## 11.4 What would resolve the main uncertainties

| Question | Evidence that would answer it |
|---|---|
| How well does the ranker order *future* games? | Report the temporal-split Spearman (0.432 here) in the app, with a bootstrap interval |
| Are the what-if gains causal? | Natural experiments (for example games that added a feature after launch, compared with similar games that did not), or matching on observed covariates |
| How uncertain is one percentile? | Quantile regression or conformal prediction intervals on the rank score |
| Do confidence labels mean what they say? | Compare mean ranks or the share above 20k owners instead of medians, with a significance test |

---
[Previous: Secondary models and validation](10_secondary_models_and_validation.md) · [Index](README.md) · **11 Limitations**
