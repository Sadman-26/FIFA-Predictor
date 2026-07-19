"""
Clean the raw FIFA World Cup 1930-2022 match dataset and filter to 1998-2022.

Input:  data/raw/FIFA World Cup 1930-2022 All Match Dataset.csv
Output: data/processed/matches_1998_2022.csv

Usage:
    python -m src.data.clean_matches
"""

import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/FIFA World Cup 1930-2022 All Match Dataset.csv")
OUT_PATH = Path("data/processed/matches_1998_2022.csv")

MIN_YEAR = 1998

# Team name normalization
NAME_MAP = {
    "Ivory Coast": "Côte d'Ivoire",
}

# Defunct/transitional entities to exclude (predecessors of teams that
# still exist under a different name -- e.g. Serbia)
EXCLUDE_TEAMS = ["Yugoslavia", "Serbia and Montenegro"]

OUTPUT_COLUMNS = {
    "Match Date": "date",
    "Stage Name": "stage",
    "Home Team Name": "home_team",
    "Away Team Name": "away_team",
    "Home Team Score": "home_score",
    "Away Team Score": "away_score",
    "Result": "result",
    "Extra Time": "extra_time",
    "Penalty Shootout": "penalty_shootout",
    "Home Team Score Penalties": "home_pso",
    "Away Team Score Penalties": "away_pso",
}


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin1")
    df["year"] = df["tournament Name"].str[:4].astype(int)
    return df


def clean(df: pd.DataFrame, min_year: int = MIN_YEAR) -> pd.DataFrame:
    df = df[df["year"] >= min_year].copy()

    for col in ["Home Team Name", "Away Team Name"]:
        df[col] = df[col].replace(NAME_MAP)

    mask = ~(
        df["Home Team Name"].isin(EXCLUDE_TEAMS)
        | df["Away Team Name"].isin(EXCLUDE_TEAMS)
    )
    df = df[mask].copy()

    cols = ["year"] + list(OUTPUT_COLUMNS.keys())
    df = df[cols].rename(columns=OUTPUT_COLUMNS)
    return df


def main():
    df = load_raw()
    cleaned = clean(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(cleaned)} matches ({cleaned.year.min()}-{cleaned.year.max()}) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
