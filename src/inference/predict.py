"""
Inference wrapper for the World Cup match predictor.

Loads the trained model + scaler and exposes a simple predict_match()
function that takes two team names and returns outcome probabilities.

Also exposes predict_goals() that uses trained Poisson regression models
to return expected goals and full score distributions.

This is the only module the dashboard should import for predictions --
it keeps the dashboard "dumb" and the prediction logic in one place.

Usage:
    from src.inference.predict import predict_match, predict_goals
    predict_match("Brazil", "Argentina")
    -> {'Home Win': 0.42, 'Draw': 0.28, 'Away Win': 0.30}
    predict_goals("Brazil", "Argentina")
    -> {'lambda_home': 1.6, 'lambda_away': 0.9, 'score_grid': {...}}
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson

MODELS_DIR = Path("models")
RATINGS_PATH = Path("data/processed/team_ratings_current.csv")

_clf = None
_scaler = None
_feature_cols = None
_ratings = None
_label_encoder = None

# Goal model artifacts
_home_goal_model = None
_away_goal_model = None
_goal_scaler = None
_goal_feature_cols = None


MAP_2026_TO_HISTORICAL = {
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
    "USA": "United States",
    "Ivory Coast": "Côte d'Ivoire",
    "Congo DR": "DR Congo",
}

MAP_HISTORICAL_TO_2026 = {v: k for k, v in MAP_2026_TO_HISTORICAL.items()}


def _load():
    global _clf, _scaler, _feature_cols, _ratings, _label_encoder
    global _home_goal_model, _away_goal_model, _goal_scaler, _goal_feature_cols
    if _clf is None:
        _clf = joblib.load(MODELS_DIR / "match_predictor.joblib")
        _scaler = joblib.load(MODELS_DIR / "scaler.joblib")
        _feature_cols = joblib.load(MODELS_DIR / "feature_cols.joblib")
        _label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
        _ratings = pd.read_csv(RATINGS_PATH).set_index("team")

    # Load goal models lazily (separate so they can be reloaded independently)
    if _home_goal_model is None:
        try:
            _home_goal_model = joblib.load(MODELS_DIR / "home_goal_model.joblib")
            _away_goal_model = joblib.load(MODELS_DIR / "away_goal_model.joblib")
            _goal_scaler = joblib.load(MODELS_DIR / "goal_model_scaler.joblib")
            _goal_feature_cols = joblib.load(MODELS_DIR / "goal_model_feature_cols.joblib")
        except FileNotFoundError:
            pass  # Goal models optional; predict_goals() will raise if called without them


def list_teams() -> list[str]:
    _load()
    raw_list = _ratings.index.tolist()
    translated = [MAP_HISTORICAL_TO_2026.get(t, t) for t in raw_list]
    return sorted(list(set(translated)))


def predict_match(home_team: str, away_team: str, is_knockout: bool = False) -> dict:
    """
    Predict the outcome probabilities for a hypothetical match using each
    team's current (end-of-2022) Elo rating and recent form.

    Returns a dict like {'Home Win': 0.45, 'Draw': 0.27, 'Away Win': 0.28}.
    Raises KeyError if a team name isn't found -- use list_teams() to see
    valid options.
    """
    _load()

    home_mapped = MAP_2026_TO_HISTORICAL.get(home_team, home_team)
    away_mapped = MAP_2026_TO_HISTORICAL.get(away_team, away_team)

    home = _ratings.loc[home_mapped]
    away = _ratings.loc[away_mapped]

    elo_diff = home["elo"] - away["elo"]
    features = {
        "elo_diff":           elo_diff,
        "elo_diff_sq":        elo_diff ** 2,
        "home_elo_pre":       home["elo"],
        "away_elo_pre":       away["elo"],
        "form_winrate_diff":  home["form_winrate"] - away["form_winrate"],
        "form_gd_diff":       home["form_gd"] - away["form_gd"],
        "home_form_winrate":  home["form_winrate"],
        "away_form_winrate":  away["form_winrate"],
        "home_form_gd":       home["form_gd"],
        "away_form_gd":       away["form_gd"],
        "h2h_home_winrate":   0.5,   # neutral default for hypothetical matchups
        "is_knockout":        int(is_knockout),
    }
    X = pd.DataFrame([features])[_feature_cols]
    X_scaled = _scaler.transform(X)
    proba = _clf.predict_proba(X_scaled)[0]

    # CalibratedClassifierCV wraps XGBoost: classes_ are integer encoded
    # Use label encoder to recover string class names
    class_names = _label_encoder.classes_
    return dict(zip(class_names, proba.round(3)))


def predict_goals(
    home_team: str,
    away_team: str,
    is_knockout: bool = False,
    max_goals: int = 7,
) -> dict:
    """
    Predict expected goals (lambda) for each team using Poisson regression,
    and compute the full score-probability distribution.

    Returns a dict:
    {
        'lambda_home': float,       # expected goals for home team
        'lambda_away': float,       # expected goals for away team
        'most_likely_score': (int, int),
        'prob_over_2_5': float,     # probability total goals > 2.5
        'prob_btts': float,         # probability both teams to score
        'score_grid': {             # P(home=i, away=j) for i,j in 0..max_goals
            (i, j): float, ...
        },
    }
    """
    _load()
    if _home_goal_model is None:
        raise RuntimeError(
            "Goal models not found. Run: python -m src.models.train_goal_models"
        )

    home_mapped = MAP_2026_TO_HISTORICAL.get(home_team, home_team)
    away_mapped = MAP_2026_TO_HISTORICAL.get(away_team, away_team)

    home = _ratings.loc[home_mapped]
    away = _ratings.loc[away_mapped]

    elo_diff = home["elo"] - away["elo"]
    features = {
        "elo_diff":           elo_diff,
        "elo_diff_sq":        elo_diff ** 2,
        "home_elo_pre":       home["elo"],
        "away_elo_pre":       away["elo"],
        "home_form_winrate":  home["form_winrate"],
        "away_form_winrate":  away["form_winrate"],
        "form_winrate_diff":  home["form_winrate"] - away["form_winrate"],
        "home_form_gd":       home["form_gd"],
        "away_form_gd":       away["form_gd"],
        "form_gd_diff":       home["form_gd"] - away["form_gd"],
        "h2h_home_winrate":   0.5,  # neutral default for 2026 matchups
        "is_knockout":        int(is_knockout),
    }
    X = pd.DataFrame([features])[_goal_feature_cols]
    X_scaled = _goal_scaler.transform(X)

    lambda_home = float(np.clip(_home_goal_model.predict(X_scaled)[0], 0.05, 6.0))
    lambda_away = float(np.clip(_away_goal_model.predict(X_scaled)[0], 0.05, 6.0))

    # Build full score probability grid via independent Poisson
    scores = range(max_goals + 1)
    score_grid = {}
    for i in scores:
        for j in scores:
            score_grid[(i, j)] = round(
                float(poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)), 5
            )

    # Most likely score
    most_likely = max(score_grid, key=score_grid.get)

    # Over 2.5 goals probability
    prob_over_2_5 = sum(
        p for (i, j), p in score_grid.items() if (i + j) > 2.5
    )

    # Both teams to score probability
    prob_btts = sum(
        p for (i, j), p in score_grid.items() if i > 0 and j > 0
    )

    return {
        "lambda_home": round(lambda_home, 2),
        "lambda_away": round(lambda_away, 2),
        "most_likely_score": most_likely,
        "prob_over_2_5": round(prob_over_2_5, 3),
        "prob_btts": round(prob_btts, 3),
        "score_grid": score_grid,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python -m src.inference.predict <home_team> <away_team>")
        sys.exit(1)

    result = predict_match(sys.argv[1], sys.argv[2])
    print(result)
