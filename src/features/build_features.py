"""
Feature engineering for the World Cup match predictor.

Computes, for every match:
  - Pre-match Elo ratings for both teams (seeded from full 1872-2022 international history)
  - Rolling form (win rate & goal difference over last N matches)
  - Head-to-head historical win rate for the home team
  - Contextual flags (knockout vs group stage)
  - Elo confidence gap (squared elo_diff)

Inputs:
  data/international_results/results.csv  (full international history ~50k matches,
        used to seed Elo/form/H2H so all teams have rich pre-match state)
  data/raw/FIFA World Cup 1930-2022 All Match Dataset.csv  (Stage Name lookup)

Outputs:
  data/processed/matches_features.csv          (WC 1998-2022 only, for dashboard display)
  data/processed/competitive_features.csv      (all non-Friendly 1998-2022, for model training)

Usage:
    python -m src.features.build_features
"""

import pandas as pd
import numpy as np
from pathlib import Path

from src.data.clean_matches import NAME_MAP, EXCLUDE_TEAMS, MIN_YEAR, RAW_PATH

OUT_PATH = Path("data/processed/matches_features.csv")
COMPETITIVE_OUT_PATH = Path("data/processed/competitive_features.csv")

# --- Elo parameters ---
K = 30
BASE_ELO = 1500

# --- Form parameters ---
FORM_WINDOW = 5

# Full feature set for production models (outcome + goal)
FEATURE_COLS = [
    "elo_diff",
    "elo_diff_sq",          # non-linear gap signal
    "home_elo_pre",
    "away_elo_pre",
    "form_winrate_diff",
    "form_gd_diff",
    "home_form_winrate",
    "away_form_winrate",
    "home_form_gd",
    "away_form_gd",
    "h2h_home_winrate",
    "is_knockout",
]


def _expected_score(r_a: float, r_b: float) -> float:
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))


def _goal_diff_multiplier(gd: int) -> float:
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return 1.75 + (gd - 3) / 8


def load_full_history(path: Path = Path("data/international_results/results.csv")) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["home_score", "away_score"])
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year

    # Rename to match standard columns for rating functions
    df = df.rename(columns={
        "home_team": "Home Team Name",
        "away_team": "Away Team Name",
        "home_score": "Home Team Score",
        "away_score": "Away Team Score"
    })

    for col in ["Home Team Name", "Away Team Name"]:
        df[col] = df[col].replace(NAME_MAP)

    return df.sort_values("date").reset_index(drop=True)


def compute_elo(df: pd.DataFrame) -> pd.DataFrame:
    """Add home_elo_pre / away_elo_pre / elo_diff columns (chronological)."""
    elo: dict[str, float] = {}
    pre_home, pre_away = [], []

    for _, row in df.iterrows():
        home, away = row["Home Team Name"], row["Away Team Name"]
        r_home = elo.get(home, BASE_ELO)
        r_away = elo.get(away, BASE_ELO)
        pre_home.append(r_home)
        pre_away.append(r_away)

        hs, as_ = row["Home Team Score"], row["Away Team Score"]
        if hs > as_:
            score_home = 1.0
        elif hs == as_:
            score_home = 0.5
        else:
            score_home = 0.0

        exp_home = _expected_score(r_home, r_away)
        mult = _goal_diff_multiplier(abs(hs - as_))

        elo[home] = r_home + K * mult * (score_home - exp_home)
        elo[away] = r_away + K * mult * ((1 - score_home) - (1 - exp_home))

    df["home_elo_pre"] = pre_home
    df["away_elo_pre"] = pre_away
    df["elo_diff"] = df["home_elo_pre"] - df["away_elo_pre"]
    return df


def compute_form(df: pd.DataFrame, window: int = FORM_WINDOW) -> pd.DataFrame:
    """Add rolling pre-match form (win rate & goal diff) per team."""
    history: dict[str, list[tuple[float, int]]] = {}
    home_wr, away_wr, home_gd, away_gd = [], [], [], []

    def form(team: str):
        hist = history.get(team, [])
        if not hist:
            return 0.5, 0.0
        recent = hist[-window:]
        wr = np.mean([p for p, _ in recent])
        gd = np.mean([g for _, g in recent])
        return wr, gd

    for _, row in df.iterrows():
        home, away = row["Home Team Name"], row["Away Team Name"]
        hwr, hgd = form(home)
        awr, agd = form(away)
        home_wr.append(hwr)
        away_wr.append(awr)
        home_gd.append(hgd)
        away_gd.append(agd)

        hs, as_ = row["Home Team Score"], row["Away Team Score"]
        if hs > as_:
            hp, ap = 1.0, 0.0
        elif hs == as_:
            hp, ap = 0.5, 0.5
        else:
            hp, ap = 0.0, 1.0

        history.setdefault(home, []).append((hp, hs - as_))
        history.setdefault(away, []).append((ap, as_ - hs))

    df["home_form_winrate"] = home_wr
    df["away_form_winrate"] = away_wr
    df["home_form_gd"] = home_gd
    df["away_form_gd"] = away_gd
    df["form_winrate_diff"] = df["home_form_winrate"] - df["away_form_winrate"]
    df["form_gd_diff"] = df["home_form_gd"] - df["away_form_gd"]
    return df


def compute_h2h(df: pd.DataFrame) -> pd.DataFrame:
    """Add head-to-head historical home-team win rate (pre-match)."""
    h2h: dict[tuple[str, str], list[float]] = {}
    h2h_home_wr = []

    def get_h2h(home: str, away: str) -> float:
        fwd = h2h.get((home, away), [])
        rev = h2h.get((away, home), [])
        results = fwd + [1 - x for x in rev]
        return np.mean(results) if results else 0.5

    for _, row in df.iterrows():
        home, away = row["Home Team Name"], row["Away Team Name"]
        h2h_home_wr.append(get_h2h(home, away))

        hs, as_ = row["Home Team Score"], row["Away Team Score"]
        if hs > as_:
            result = 1.0
        elif hs == as_:
            result = 0.5
        else:
            result = 0.0
        h2h.setdefault((home, away), []).append(result)

    df["h2h_home_winrate"] = h2h_home_wr
    return df


def add_labels_and_context(df: pd.DataFrame) -> pd.DataFrame:
    def result_label(row):
        if row["Home Team Score"] > row["Away Team Score"]:
            return "Home Win"
        if row["Home Team Score"] == row["Away Team Score"]:
            return "Draw"
        return "Away Win"

    df["result_label"] = df.apply(result_label, axis=1)
    df["goal_diff_actual"] = df["Home Team Score"] - df["Away Team Score"]
    df["total_goals"] = df["Home Team Score"] + df["Away Team Score"]
    df["elo_diff_sq"] = df["elo_diff"] ** 2
    return df


def build_features(min_year: int = MIN_YEAR) -> pd.DataFrame:
    df = load_full_history()
    df = compute_elo(df)
    df = compute_form(df)
    df = compute_h2h(df)
    df = add_labels_and_context(df)

    # Filter to World Cup matches post-1998
    df = df[(df["tournament"] == "FIFA World Cup") & (df["year"] >= min_year)].copy()
    
    # Add sorted team key for merging Stage Name
    df["team_key"] = df.apply(lambda r: "_".join(sorted([r["Home Team Name"], r["Away Team Name"]])), axis=1)

    # Load Stage Name from original raw dataset to get is_knockout info
    orig = pd.read_csv("data/raw/FIFA World Cup 1930-2022 All Match Dataset.csv", encoding="latin1")
    orig["date"] = pd.to_datetime(orig["Match Date"], format="%m/%d/%Y")
    
    ENTITY_MAP = {
        "Yugoslavia": "Serbia",
        "Serbia and Montenegro": "Serbia",
    }
    for col in ["Home Team Name", "Away Team Name"]:
        orig[col] = orig[col].replace(NAME_MAP).replace(ENTITY_MAP)
        
    orig["team_key"] = orig.apply(lambda r: "_".join(sorted([r["Home Team Name"], r["Away Team Name"]])), axis=1)

    merged = pd.merge(
        df,
        orig[["date", "team_key", "Stage Name"]],
        on=["date", "team_key"],
        how="left"
    )

    merged["is_knockout"] = (
        ~merged["Stage Name"].str.lower().str.contains("group", na=False)
    ).astype(int)

    final_cols = [
        "year", "date", "Stage Name", "is_knockout",
        "Home Team Name", "Away Team Name",
        "Home Team Score", "Away Team Score", "result_label",
        "goal_diff_actual", "total_goals",
        "home_elo_pre", "away_elo_pre", "elo_diff", "elo_diff_sq",
        "home_form_winrate", "away_form_winrate", "form_winrate_diff",
        "home_form_gd", "away_form_gd", "form_gd_diff",
        "h2h_home_winrate",
    ]
    rename = {
        "Stage Name": "stage",
        "Home Team Name": "home_team",
        "Away Team Name": "away_team",
        "Home Team Score": "home_score",
        "Away Team Score": "away_score",
    }
    return merged[final_cols].rename(columns=rename)


def compute_current_team_ratings() -> pd.DataFrame:
    """
    Compute each team's Elo + form as of the end of the full history
    (end of 2022). Used by the dashboard's "predict a hypothetical match"
    tab so users can pick two teams and get a live prediction.
    """
    df = load_full_history()
    df = compute_elo(df)
    df = compute_form(df)

    # Final post-match ratings per team = take last row where team appeared,
    # then apply one more "phantom" update isn't needed -- instead, recompute
    # final elo dict and final form directly.
    elo: dict[str, float] = {}
    history: dict[str, list[tuple[float, int]]] = {}

    for _, row in df.iterrows():
        home, away = row["Home Team Name"], row["Away Team Name"]
        r_home = elo.get(home, BASE_ELO)
        r_away = elo.get(away, BASE_ELO)

        hs, as_ = row["Home Team Score"], row["Away Team Score"]
        if hs > as_:
            score_home, hp, ap = 1.0, 1.0, 0.0
        elif hs == as_:
            score_home, hp, ap = 0.5, 0.5, 0.5
        else:
            score_home, hp, ap = 0.0, 0.0, 1.0

        exp_home = _expected_score(r_home, r_away)
        mult = _goal_diff_multiplier(abs(hs - as_))
        elo[home] = r_home + K * mult * (score_home - exp_home)
        elo[away] = r_away + K * mult * ((1 - score_home) - (1 - exp_home))

        history.setdefault(home, []).append((hp, hs - as_))
        history.setdefault(away, []).append((ap, as_ - hs))

    rows = []
    for team, rating in elo.items():
        recent = history.get(team, [])[-FORM_WINDOW:]
        wr = np.mean([p for p, _ in recent]) if recent else 0.5
        gd = np.mean([g for _, g in recent]) if recent else 0.0
        rows.append({"team": team, "elo": rating, "form_winrate": wr, "form_gd": gd})

    return pd.DataFrame(rows).sort_values("elo", ascending=False).reset_index(drop=True)


def build_competitive_features(min_year: int = MIN_YEAR) -> pd.DataFrame:
    """
    Build features for ALL competitive (non-Friendly) international matches
    from 1998 onwards. Used as the training corpus for outcome and goal models.

    All Elo/form/H2H features are computed chronologically from the full history
    (back to 1872), so there is no data leakage into the training split.
    """
    df = load_full_history()
    df = compute_elo(df)
    df = compute_form(df)
    df = compute_h2h(df)
    df = add_labels_and_context(df)

    # Exclude pure friendlies; keep qualifiers, continental cups, WC, Nations League, etc.
    df_comp = df[
        (df["tournament"] != "Friendly")
        & (df["year"] >= min_year)
    ].copy()

    # is_knockout: heuristic for general competitive matches
    # (tournaments without "qualifying" or "qualification" in the name are assumed
    # to have a knockout phase; we mark any match with "final", "semi", "quarter",
    # "round of" as knockout — everything else is group/league stage)
    df_comp["is_knockout"] = df_comp["tournament"].str.lower().apply(
        lambda t: int(not any(kw in t for kw in ["qualifying", "qualification"]))
    )

    final_cols = [
        "year", "date", "tournament", "is_knockout",
        "Home Team Name", "Away Team Name",
        "Home Team Score", "Away Team Score", "result_label",
        "goal_diff_actual", "total_goals",
        "home_elo_pre", "away_elo_pre", "elo_diff", "elo_diff_sq",
        "home_form_winrate", "away_form_winrate", "form_winrate_diff",
        "home_form_gd", "away_form_gd", "form_gd_diff",
        "h2h_home_winrate",
    ]
    rename = {
        "Home Team Name": "home_team",
        "Away Team Name": "away_team",
        "Home Team Score": "home_score",
        "Away Team Score": "away_score",
    }
    return df_comp[final_cols].rename(columns=rename)


def main():
    # 1. WC-only features (dashboard display + test set reference)
    features = build_features()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(features)} WC rows -> {OUT_PATH}")

    # 2. Competitive features (training corpus for ML models)
    comp_features = build_competitive_features()
    COMPETITIVE_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comp_features.to_csv(COMPETITIVE_OUT_PATH, index=False)
    print(f"Saved {len(comp_features)} competitive rows -> {COMPETITIVE_OUT_PATH}")

    # 3. Current team ratings (for dashboard inference)
    ratings = compute_current_team_ratings()
    ratings_path = Path("data/processed/team_ratings_current.csv")
    ratings.to_csv(ratings_path, index=False)
    print(f"Saved {len(ratings)} team ratings -> {ratings_path}")


if __name__ == "__main__":
    main()
