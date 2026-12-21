[Previous: The decision layer](09_decision_layer.md) · [Index](README.md) · **10 Secondary models and validation** · [Next: Limitations](11_limitations.md)

# 10. Secondary models and every reported metric

> **Interactive:** [Lab step 10](https://cocopops9.github.io/Game_Launch_IDSS/#validation): metric cards and held-out sample games.

`models.train_models` (cached with `st.cache_resource`) trains two more `XGBRegressor` models on the 134-feature set of
chapter 4. They feed the *Market Data* tab; they do **not** influence the percentile or the recommendations.

## 10.1 Validation design

| Element | Value |
|---|---|
| Split | temporal: release date before 2018-01-01 for training (16,702 games), from 2018-01-01 for testing (10,373 games) |
| Cross-validation | `cross_val_score(cv=3, scoring='r2')` on the training set only (three contiguous folds, no shuffling), owners model only |
| Missing values | filled with 0 |

The temporal split is the more realistic design for a pre-launch tool: the model only sees the past and is judged on the future.
It is also harsh, because 88.9% of the 2018 to 2019 test games are still in the lowest owners range (they had little time to sell).

## 10.2 Owners regression

```python
XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=6, min_child_weight=3,
             subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1, random_state=42)
```

Target: `log1p(owners)`; predictions are transformed back with `expm1`.

| Metric (snapshot run) | Value | Note |
|---|---:|---|
| 3-fold CV R² on the training years | 0.357 ± 0.099 (std) | large spread between periods |
| Test R² (log scale) | **0.416** | about two fifths of the variance of log owners |
| Test MAE | 22,776 owners | dominated by the many small games |
| Test RMSE | 271,867 owners | dominated by a few large games |
| Test Spearman | **0.440** | order of 2018 to 2019 games predicted from earlier ones |
| Median percentile error | 20.7 points | half of the test games are placed within this distance of their actual percentile |
| Top 10% / top 5% "classification accuracy" | 91.4% / 95.5% | share of games on the same side of the 90th / 95th percentile threshold |
| Top 20% "classification accuracy" | 20.0% | artifact: the 80th percentile of actual owners equals the lowest range, so every game counts as "actual top" |

## 10.3 Review-ratio regression

```python
XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, min_child_weight=5,
             subsample=0.8, colsample_bytree=0.8, reg_alpha=0.2, reg_lambda=1.5, random_state=42)
```

Target: `positive_ratings / (positive_ratings + negative_ratings)`.

| Metric | Value |
|---|---:|
| Test R² | **0.110** |
| Test MAE | 0.197 (on a 0 to 1 scale) |

Pre-launch features explain about 11% of the variance of the review ratio. This is expected: reviews measure quality and
execution, which no field of `steam.csv` describes before launch. The app says so in the *Market Data* tab.

## 10.4 The ranker, for comparison

| Metric | Value |
|---|---:|
| Spearman, random 80/20 split (shown in the app) | **0.725** |
| 95% bootstrap interval | 0.712 to 0.738 |
| Same recipe on the temporal split | 0.432 |
| Absolute percentile error, 25th / 50th / 75th percentile | 5.9 / 13.5 / 24.3 points |

The last row compares, for each test game, the percentile of its predicted score with the percentile of its actual owners.
Half of the test games are placed within 13.5 points of their actual position, and a quarter are more than 24 points away.

The owners-model figures above were measured after fixing the developer-history features (chapter 11). Before the fix,
the same model reached R² 0.362 and Spearman 0.429: the corrected features add real information about each studio's
earlier releases.

## 10.5 Reading the metrics shown in the app correctly

| Display in *Market Data* | What the code computes | Reading |
|---|---|---|
| "Spearman ρ (ranking)" 0.725 | the ranker's `spearmanr` on its random test split | a rank correlation, not a percentage of correctly ordered games |
| "Median Percentile Error ±20.7 pts" | median of absolute percentile errors, owners model, temporal split | half of the 2018 to 2019 games are within that distance |
| "Spearman Correlation" in the training report | owners model, temporal split | a different model and split from the ranker's 0.725 |

Earlier versions labelled the Spearman value "Ranking Accuracy 72.5%" and displayed the *25th percentile* of percentile errors
as a distance "75% of predictions are within"; only 25% were. Both labels were corrected (chapter 11).

## 10.6 The training report

Each call of `train_models` writes `training_report_YYYYMMDD_HHMMSS.md` (dataset statistics, feature groups, CV folds,
test metrics, residual analysis, feature importance, a comparison with a mean baseline). Some sections contain fixed text
that does not depend on the run, for example the list of "alternatives considered"; the numerical tables are computed.

---
[Previous: The decision layer](09_decision_layer.md) · [Index](README.md) · **10 Secondary models and validation** · [Next: Limitations](11_limitations.md)
