# 09 — Ranking Model Planning

> **Status:** Implemented and verified in Phase 12 (`trainer.py`, `predictor.py`, `train_ranker.py`). Trained strictly on `ranking_train.parquet` with early stopping on `ranking_validation.parquet`; `test_events.parquet` remains untouched.

## 1. Model Selection: LightGBM LambdaMART

We use **LightGBM** (`LGBMRanker` with `objective="lambdarank"`) as the second-stage learning-to-rank model because:
- It directly optimizes listwise ranking metrics (**NDCG@5** and **NDCG@10**) rather than pointwise classification accuracy.
- It handles heterogeneous tabular features (counts, ratios, prices, similarity scores, missing values) natively without heavy feature scaling.
- Histogram-based tree splitting trains fast on CPU and runs low-latency inference over 100–200 candidates per request.

## 2. Training Pair Construction & Labeling

To prevent data leakage, ranking training data is built using a **historical window -> future label window** split:
1. **Feature / Candidate Context Window:** Historical interactions (e.g., earlier portion of `train` or `train` itself).
2. **Label Window:** Subsequent future interactions (e.g., later portion of `train` for training, `val` for early stopping / validation).
3. **Positive Labels:**
   - Future `purchase` events -> highest relevance grade (e.g., `label = 2`).
   - Future `cart` events -> strong positive relevance grade (e.g., `label = 1`).
   - *(Note: `view`-only events are excluded from positive labels per specification; future `cart` and `purchase` define positives.)*
4. **Negative Sampling:**
   - For each user with at least one positive label, sample negatives (`label = 0`) from:
     - **Hard negatives:** Items retrieved by candidate generation that the user did *not* cart or purchase in the label window.
     - **Random catalog negatives:** Uniformly or popularity-sampled unseen items (seeded with `RANDOM_SEED=42`).
   - Control positive-to-negative ratio (e.g., 1:4 to 1:10) so each user query group is balanced and informative.

## 3. Grouping by User

LambdaMART requires rows to be sorted and grouped by query (`user_id`):
- `X_train`: Feature matrix of shape `(num_rows, num_features)` sorted by `user_id`.
- `y_train`: Integer relevance grades `{0, 1, 2}` aligned with `X_train`.
- `group_train`: 1D array of group sizes `[n_user_1, n_user_2, ...]` where `sum(group_train) == len(X_train)`.
- Same grouping applied to `val` for early stopping.

## 4. Planned Hyperparameters & Objective

- `objective`: `"lambdarank"`
- `metric`: `"ndcg"`
- `eval_at`: `[5, 10]`
- `boosting_type`: `"gbdt"`
- `learning_rate`: `0.05` (tunable)
- `num_leaves`: `31` (tunable)
- `min_child_samples`: `20`
- `n_estimators`: `300` with early stopping (e.g., `50` rounds on validation NDCG@10)
- `random_state`: `42` (from `RANDOM_SEED`)

## 6. Actual Phase 12 Implementation & Observed Results

- **Training Module:** `backend/src/recommender/ranking/trainer.py` (`LambdaMARTConfig`, `prepare_ranking_groups`, `train_lambdamart_ranker`, `extract_feature_importance`, `save_ranking_model_artifacts`).
- **Separate Inference Module:** `backend/src/recommender/ranking/predictor.py` (`load_ranking_model`, `predict_ranking_scores`) — stateless booster loader validating all 28 features against `feature_manifest.json`.
- **Observed Run (`seed=42`, `lightgbm==4.7.0`):**
  - Best iteration: `2 / 200` (early stopping patience `30` rounds).
  - Training (`7,600` rows, `380` query groups): `ndcg@5 = 0.599534`, `ndcg@10 = 0.658203`.
  - Validation (`6,960` rows, `348` query groups): `ndcg@5 = 0.521294`, `ndcg@10 = 0.569316`.
  - *Note:* LightGBM's built-in `ndcg` metric scores all-zero query groups as `1.0`; full ground-truth offline evaluation on the held-out test set will be computed in the Evaluation phase.
- **Saved Artifacts (`artifacts/models/`):** `lambdamart_model.txt` (`7,333` B), `lambdamart_metadata.json` (`3,340` B), `feature_manifest.json` (`2,067` B), `feature_importance.json` (`4,347` B).

- **Training Module (`recommender.ranking.trainer`):** Loads grouped datasets, fits `LGBMRanker`, logs feature importances and validation NDCG, and writes:
  - `artifacts/models/lambdamart_model.txt` (LightGBM native model file)
  - `artifacts/models/feature_manifest.json` (ordered feature list, version, training timestamp, seed, hyperparameters)
- **Inference Module (`recommender.ranking.predictor`):** Stateless loader and scorer. Validates that incoming candidate feature DataFrames match `feature_manifest.json` before calling `booster.predict()`. Contains zero training or data-splitting code.
