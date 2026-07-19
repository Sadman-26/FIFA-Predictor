"""
Train Poisson-style goal prediction models using XGBoost.

Upgrade over baseline Poisson Regression:
  - Trained on ALL competitive international matches 1998-2014 (~8k rows)
    instead of just World Cup finals (~320 rows).
  - Uses XGBRegressor (objective='count:poisson') which respects the
    integer-count nature of goals and outperforms linear Poisson on small data.
  - Separate home / away models trained independently.

Evaluation is always on WC 2018 + 2022 (out-of-sample).
Production models re-fit on ALL competitive data (1998-2022).

Input:
  data/processed/competitive_features.csv   (all competitive matches, for training)
  data/processed/matches_features.csv       (WC-only, for test set)
Output:
  models/home_goal_model.joblib
  models/away_goal_model.joblib
  models/goal_model_scaler.joblib
  models/goal_model_feature_cols.joblib
  models/goal_metrics.json

Usage:
    python -m src.models.train_goal_models
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.features.build_features import FEATURE_COLS

COMP_DATA_PATH = Path("data/processed/competitive_features.csv")
WC_DATA_PATH   = Path("data/processed/matches_features.csv")
MODELS_DIR     = Path("models")

# Goal models use the same full feature set
GOAL_FEATURE_COLS = FEATURE_COLS

TRAIN_MAX_YEAR = 2014


def _build_xgb_regressor() -> XGBRegressor:
    """XGBRegressor with Poisson count objective — ideal for goals."""
    return XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=1.0,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="count:poisson",   # Poisson loss for count data
        eval_metric="poisson-nloglik",
        random_state=42,
        n_jobs=-1,
    )


def evaluate_goal_model(model, scaler, X_test, y_test, label: str) -> dict:
    X_scaled = scaler.transform(X_test)
    preds = np.clip(model.predict(X_scaled), 0.05, 10.0)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"{label:15}  MAE: {mae:.3f}  RMSE: {rmse:.3f}  "
          f"Mean pred: {preds.mean():.2f}  Mean actual: {y_test.mean():.2f}")
    return {"mae": round(mae, 3), "rmse": round(rmse, 3)}


def main():
    comp_df = pd.read_csv(COMP_DATA_PATH)
    wc_df   = pd.read_csv(WC_DATA_PATH)

    comp_df = comp_df.dropna(subset=GOAL_FEATURE_COLS + ["home_score", "away_score"])
    wc_df   = wc_df.dropna(subset=GOAL_FEATURE_COLS + ["home_score", "away_score"])

    train = comp_df[comp_df["year"] <= TRAIN_MAX_YEAR]
    test  = wc_df[wc_df["year"] > TRAIN_MAX_YEAR]

    print(f"Train: competitive 1998-{TRAIN_MAX_YEAR}  ({len(train)} rows)")
    print(f"Test : WC 2018+2022  ({len(test)} rows)")

    X_train       = train[GOAL_FEATURE_COLS]
    y_home_train  = train["home_score"].astype(float)
    y_away_train  = train["away_score"].astype(float)

    X_test        = test[GOAL_FEATURE_COLS]
    y_home_test   = test["home_score"].astype(float)
    y_away_test   = test["away_score"].astype(float)

    # Fit shared scaler on training features only
    scaler = StandardScaler().fit(X_train)

    home_model = _build_xgb_regressor()
    home_model.fit(scaler.transform(X_train), y_home_train)

    away_model = _build_xgb_regressor()
    away_model.fit(scaler.transform(X_train), y_away_train)

    print("\n=== Goal Model Evaluation (held-out WC 2018 & 2022) ===")
    home_metrics = evaluate_goal_model(home_model, scaler, X_test, y_home_test, "Home Goals")
    away_metrics = evaluate_goal_model(away_model, scaler, X_test, y_away_test, "Away Goals")
    print("(Baseline Poisson: Home MAE=1.010, Away MAE=0.797)")

    # Refit production models on all competitive data (1998-2022)
    all_df     = comp_df
    X_all      = all_df[GOAL_FEATURE_COLS]
    scaler_prod = StandardScaler().fit(X_all)

    home_prod = _build_xgb_regressor()
    home_prod.fit(scaler_prod.transform(X_all), all_df["home_score"].astype(float))

    away_prod = _build_xgb_regressor()
    away_prod.fit(scaler_prod.transform(X_all), all_df["away_score"].astype(float))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(home_prod,          MODELS_DIR / "home_goal_model.joblib")
    joblib.dump(away_prod,          MODELS_DIR / "away_goal_model.joblib")
    joblib.dump(scaler_prod,        MODELS_DIR / "goal_model_scaler.joblib")
    joblib.dump(GOAL_FEATURE_COLS,  MODELS_DIR / "goal_model_feature_cols.joblib")

    metrics = {
        "home_goals": home_metrics,
        "away_goals": away_metrics,
        "train_set": f"competitive (non-Friendly) 1998-{TRAIN_MAX_YEAR}",
        "test_set": "FIFA World Cup 2018 + 2022",
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "model": "XGBoost count:poisson",
        "features": GOAL_FEATURE_COLS,
        "note": (
            "XGBoost count:poisson objective trained on all competitive "
            "international matches. Expected goals (lambda) are clipped to "
            "[0.05, 10.0] before Poisson PMF scoring."
        ),
    }
    with open(MODELS_DIR / "goal_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved goal model artifacts -> {MODELS_DIR}/")


if __name__ == "__main__":
    main()
