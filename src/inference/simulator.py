"""
World Cup 2026 Tournament Simulator

Simulates the 48-team World Cup 2026 from the group stage to the final.
Uses the model's match outcome probabilities stochastically to simulate match results.
"""

import sys
from pathlib import Path
import random
import pandas as pd

# Add the project root to sys.path so we can import src
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.inference.predict import predict_match

# 12 Groups of 4 teams each (48 teams total)
# Defined exactly as in the official FIFA World Cup 2026 schedule:
GROUPS = {
    "Group A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "Group B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "Group C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "Group D": ["USA", "Paraguay", "Australia", "Türkiye"],
    "Group E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "Group F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "Group G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "Group H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "Group I": ["France", "Senegal", "Iraq", "Norway"],
    "Group J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "Group K": ["Portugal", "Congo DR", "Uzbekistan", "Colombia"],
    "Group L": ["England", "Croatia", "Ghana", "Panama"]
}


MATCHUP_CACHE = {}

def precompute_matchups(teams: list[str]):
    """
    Precomputes predictions for all possible pairs in teams in a single batch
    and saves them in MATCHUP_CACHE to optimize Monte Carlo simulation speed.
    """
    global MATCHUP_CACHE
    MATCHUP_CACHE.clear()

    from src.inference.predict import (_ratings, _clf, _scaler, _feature_cols,
                                       _label_encoder, _load, MAP_2026_TO_HISTORICAL)
    _load()

    pairs = []
    features_list = []

    for t1 in teams:
        for t2 in teams:
            if t1 == t2:
                continue

            h_mapped = MAP_2026_TO_HISTORICAL.get(t1, t1)
            a_mapped = MAP_2026_TO_HISTORICAL.get(t2, t2)
            home = _ratings.loc[h_mapped]
            away = _ratings.loc[a_mapped]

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
                "h2h_home_winrate":   0.5,
                "is_knockout":        0,
            }
            pairs.append((t1, t2))
            features_list.append(features)

    X = pd.DataFrame(features_list)[_feature_cols]
    X_scaled = _scaler.transform(X)
    probas = _clf.predict_proba(X_scaled)
    # Use LabelEncoder to get string class names (clf.classes_ may be integers)
    class_names = _label_encoder.classes_ if _label_encoder is not None else _clf.classes_

    for (t1, t2), proba in zip(pairs, probas):
        MATCHUP_CACHE[(t1, t2)] = dict(zip(class_names, proba.round(3)))


def simulate_match(team_a: str, team_b: str, is_knockout: bool = False) -> dict:
    """
    Simulate a match between team_a and team_b stochastically using model probabilities.
    If is_knockout is True, resolves draws via simulated penalty shootouts.
    """
    if (team_a, team_b) in MATCHUP_CACHE:
        probs = MATCHUP_CACHE[(team_a, team_b)]
    else:
        try:
            probs = predict_match(team_a, team_b)
        except Exception:
            # Fallback if prediction fails
            probs = {"Home Win": 0.38, "Draw": 0.28, "Away Win": 0.34}

    # Normalize probabilities to ensure they sum to 1.0
    p_home = probs.get("Home Win", 0.38)
    p_draw = probs.get("Draw", 0.28)
    p_away = probs.get("Away Win", 0.34)
    total = p_home + p_draw + p_away
    p_home /= total
    p_draw /= total
    p_away /= total

    r = random.random()
    if r < p_home:
        outcome = "Home Win"
    elif r < p_home + p_draw:
        outcome = "Draw"
    else:
        outcome = "Away Win"

    # Generate realistic goals
    if outcome == "Draw":
        score_choices = [0, 1, 2]
        score_probs = [0.35, 0.50, 0.15]
        goals = random.choices(score_choices, weights=score_probs)[0]
        goals_a = goals
        goals_b = goals
        winner = None
        details = "Draw"
    elif outcome == "Home Win":
        score_choices = [(1, 0), (2, 1), (2, 0), (3, 1), (3, 0), (3, 2)]
        score_probs = [0.35, 0.30, 0.20, 0.08, 0.05, 0.02]
        goals_a, goals_b = random.choices(score_choices, weights=score_probs)[0]
        winner = team_a
        details = f"{team_a} Win"
    else:
        score_choices = [(1, 0), (2, 1), (2, 0), (3, 1), (3, 0), (3, 2)]
        score_probs = [0.35, 0.30, 0.20, 0.08, 0.05, 0.02]
        goals_b, goals_a = random.choices(score_choices, weights=score_probs)[0]
        winner = team_b
        details = f"{team_b} Win"

    if is_knockout and outcome == "Draw":
        # Resolve draw with a simulated penalty shootout (50/50 chance)
        shootout_winner = random.choice([team_a, team_b])
        winner = shootout_winner
        if shootout_winner == team_a:
            goals_a_so = random.randint(3, 5)
            goals_b_so = goals_a_so - random.randint(1, 2)
            details = f"{team_a} advances (draw {goals_a}-{goals_b}, wins {goals_a_so}-{goals_b_so} on penalties)"
        else:
            goals_b_so = random.randint(3, 5)
            goals_a_so = goals_b_so - random.randint(1, 2)
            details = f"{team_b} advances (draw {goals_a}-{goals_b}, wins {goals_b_so}-{goals_a_so} on penalties)"

    return {
        "team_a": team_a,
        "team_b": team_b,
        "goals_a": goals_a,
        "goals_b": goals_b,
        "outcome": outcome,
        "winner": winner,
        "details": details
    }


def simulate_group_stage(fast: bool = False) -> tuple[dict, list]:
    """
    Simulates the group stage for all 12 groups.
    If fast is True, returns standings as lists of sorted team names and stats tuples,
    and bypasses building the detailed matches logs.
    """
    group_standings = {}
    all_group_matches = []

    for grp_name, teams in GROUPS.items():
        # Initialize standings for this group
        standings = {
            team: {"played": 0, "wins": 0, "draws": 0, "losses": 0, "gf": 0, "ga": 0, "gd": 0, "points": 0}
            for team in teams
        }

        # Each group has 4 teams, resulting in 6 matches
        matchups = [
            (teams[0], teams[1]),
            (teams[2], teams[3]),
            (teams[0], teams[2]),
            (teams[1], teams[3]),
            (teams[0], teams[3]),
            (teams[1], teams[2]),
        ]

        for team_a, team_b in matchups:
            res = simulate_match(team_a, team_b, is_knockout=False)
            if not fast:
                all_group_matches.append({
                    "group": grp_name,
                    "team_a": team_a,
                    "team_b": team_b,
                    "score": f"{res['goals_a']}-{res['goals_b']}",
                    "outcome": res["outcome"]
                })

            # Update stats
            standings[team_a]["played"] += 1
            standings[team_b]["played"] += 1
            standings[team_a]["gf"] += res["goals_a"]
            standings[team_a]["ga"] += res["goals_b"]
            standings[team_b]["gf"] += res["goals_b"]
            standings[team_b]["ga"] += res["goals_a"]
            standings[team_a]["gd"] = standings[team_a]["gf"] - standings[team_a]["ga"]
            standings[team_b]["gd"] = standings[team_b]["gf"] - standings[team_b]["ga"]

            if res["outcome"] == "Draw":
                standings[team_a]["draws"] += 1
                standings[team_b]["draws"] += 1
                standings[team_a]["points"] += 1
                standings[team_b]["points"] += 1
            elif res["outcome"] == "Home Win":
                standings[team_a]["wins"] += 1
                standings[team_b]["losses"] += 1
                standings[team_a]["points"] += 3
            else:
                standings[team_b]["wins"] += 1
                standings[team_a]["losses"] += 1
                standings[team_b]["points"] += 3

        # Sort in pure Python (extremely fast)
        sorted_teams = sorted(
            standings.items(),
            key=lambda x: (x[1]["points"], x[1]["gd"], x[1]["gf"]),
            reverse=True
        )

        if fast:
            group_standings[grp_name] = sorted_teams
        else:
            # Convert to DataFrame and sort by points, goal difference, and goals scored
            rows = []
            for pos, (team, stats) in enumerate(sorted_teams, 1):
                stats["team"] = team
                stats["position"] = pos
                rows.append(stats)
            group_standings[grp_name] = pd.DataFrame(rows)

    return group_standings, all_group_matches


def simulate_tournament(fast: bool = False) -> dict:
    """
    Simulates the entire 2026 World Cup.
    If fast is True, skips all DataFrame operations and detailed logging.
    """
    group_standings, group_matches = simulate_group_stage(fast=fast)

    # Identify advancing teams
    winners = {}
    runners_up = {}
    third_placed = []

    if fast:
        for grp_name, sorted_list in group_standings.items():
            winners[grp_name] = sorted_list[0][0]
            runners_up[grp_name] = sorted_list[1][0]
            
            third_team, stats = sorted_list[2]
            stats["team"] = third_team
            stats["group"] = grp_name
            third_placed.append(stats)
            
        # Rank 3rd place teams to find the top 8
        third_placed.sort(key=lambda x: (x["points"], x["gd"], x["gf"]), reverse=True)
        top_8_third = [x["team"] for x in third_placed[:8]]
    else:
        for grp_name, df in group_standings.items():
            winners[grp_name] = df.loc[df["position"] == 1, "team"].values[0]
            runners_up[grp_name] = df.loc[df["position"] == 2, "team"].values[0]
            # Keep track of 3rd place team
            third_team_info = df.loc[df["position"] == 3].copy()
            third_team_info["group"] = grp_name
            third_placed.append(third_team_info)

        # Rank 3rd place teams to find the top 8
        third_df = pd.concat(third_placed).sort_values(
            by=["points", "gd", "gf"], ascending=[False, False, False]
        ).reset_index(drop=True)
        top_8_third = third_df.head(8)["team"].tolist()

    r32_pairings = [
        (winners["Group A"], top_8_third[0] if len(top_8_third) > 0 else runners_up["Group L"]),
        (runners_up["Group B"], runners_up["Group F"]),
        (winners["Group C"], top_8_third[1] if len(top_8_third) > 1 else runners_up["Group K"]),
        (winners["Group D"], runners_up["Group E"]),
        (winners["Group E"], top_8_third[2] if len(top_8_third) > 2 else runners_up["Group J"]),
        (runners_up["Group A"], runners_up["Group D"]),
        (winners["Group F"], top_8_third[3] if len(top_8_third) > 3 else runners_up["Group I"]),
        (winners["Group G"], runners_up["Group H"]),
        (winners["Group H"], top_8_third[4] if len(top_8_third) > 4 else runners_up["Group A"]),
        (runners_up["Group C"], runners_up["Group G"]),
        (winners["Group I"], top_8_third[5] if len(top_8_third) > 5 else runners_up["Group B"]),
        (winners["Group J"], runners_up["Group K"]),
        (winners["Group K"], top_8_third[6] if len(top_8_third) > 6 else runners_up["Group C"]),
        (runners_up["Group I"], runners_up["Group L"]),
        (winners["Group L"], top_8_third[7] if len(top_8_third) > 7 else runners_up["Group D"]),
        (winners["Group B"], runners_up["Group J"]),
    ]

    # Simulate Round of 32
    r16_teams = []
    if fast:
        for t1, t2 in r32_pairings:
            res = simulate_match(t1, t2, is_knockout=True)
            r16_teams.append(res["winner"])
    else:
        r32_results = []
        for idx, (t1, t2) in enumerate(r32_pairings):
            res = simulate_match(t1, t2, is_knockout=True)
            r32_results.append({
                "match": f"Match {idx+1}",
                "team_a": t1,
                "team_b": t2,
                "score": f"{res['goals_a']}-{res['goals_b']}",
                "winner": res["winner"],
                "details": res["details"]
            })
            r16_teams.append(res["winner"])

    # Simulate Round of 16 (8 matches)
    qf_teams = []
    if fast:
        for i in range(8):
            t1, t2 = r16_teams[2 * i], r16_teams[2 * i + 1]
            res = simulate_match(t1, t2, is_knockout=True)
            qf_teams.append(res["winner"])
    else:
        r16_results = []
        for i in range(8):
            t1, t2 = r16_teams[2 * i], r16_teams[2 * i + 1]
            res = simulate_match(t1, t2, is_knockout=True)
            r16_results.append({
                "match": f"R16 Match {i+1}",
                "team_a": t1,
                "team_b": t2,
                "score": f"{res['goals_a']}-{res['goals_b']}",
                "winner": res["winner"],
                "details": res["details"]
            })
            qf_teams.append(res["winner"])

    # Simulate Quarterfinals (4 matches)
    sf_teams = []
    if fast:
        for i in range(4):
            t1, t2 = qf_teams[2 * i], qf_teams[2 * i + 1]
            res = simulate_match(t1, t2, is_knockout=True)
            sf_teams.append(res["winner"])
    else:
        qf_results = []
        for i in range(4):
            t1, t2 = qf_teams[2 * i], qf_teams[2 * i + 1]
            res = simulate_match(t1, t2, is_knockout=True)
            qf_results.append({
                "match": f"QF Match {i+1}",
                "team_a": t1,
                "team_b": t2,
                "score": f"{res['goals_a']}-{res['goals_b']}",
                "winner": res["winner"],
                "details": res["details"]
            })
            sf_teams.append(res["winner"])

    # Simulate Semifinals (2 matches)
    finalist_teams = []
    third_place_teams = []
    if fast:
        for i in range(2):
            t1, t2 = sf_teams[2 * i], sf_teams[2 * i + 1]
            res = simulate_match(t1, t2, is_knockout=True)
            finalist_teams.append(res["winner"])
            loser = t1 if res["winner"] == t2 else t2
            third_place_teams.append(loser)
    else:
        sf_results = []
        for i in range(2):
            t1, t2 = sf_teams[2 * i], sf_teams[2 * i + 1]
            res = simulate_match(t1, t2, is_knockout=True)
            sf_results.append({
                "match": f"SF Match {i+1}",
                "team_a": t1,
                "team_b": t2,
                "score": f"{res['goals_a']}-{res['goals_b']}",
                "winner": res["winner"],
                "details": res["details"]
            })
            finalist_teams.append(res["winner"])
            # Loser goes to third place play-off
            loser = t1 if res["winner"] == t2 else t2
            third_place_teams.append(loser)

    if fast:
        final_res = simulate_match(finalist_teams[0], finalist_teams[1], is_knockout=True)
        return {
            "champion": final_res["winner"],
            "r32_teams": [pair[0] for pair in r32_pairings] + [pair[1] for pair in r32_pairings],
            "r16_teams": r16_teams,
            "qf_teams": qf_teams,
            "sf_teams": sf_teams,
            "finalist_teams": finalist_teams,
            "group_winners": [winners[g] for g in winners]
        }
    else:
        # Simulate Third Place Play-off
        tp_res = simulate_match(third_place_teams[0], third_place_teams[1], is_knockout=True)
        third_place_result = {
            "match": "Third Place Play-off",
            "team_a": third_place_teams[0],
            "team_b": third_place_teams[1],
            "score": f"{tp_res['goals_a']}-{tp_res['goals_b']}",
            "winner": tp_res["winner"],
            "details": tp_res["details"]
        }

        # Simulate Final
        final_res = simulate_match(finalist_teams[0], finalist_teams[1], is_knockout=True)
        final_result = {
            "match": "Final",
            "team_a": finalist_teams[0],
            "team_b": finalist_teams[1],
            "score": f"{final_res['goals_a']}-{final_res['goals_b']}",
            "winner": final_res["winner"],
            "details": final_res["details"]
        }

        return {
            "group_standings": group_standings,
            "group_matches": group_matches,
            "third_place_ranking": third_df,
            "top_8_third": top_8_third,
            "round_of_32": r32_results,
            "round_of_16": r16_results,
            "quarterfinals": qf_results,
            "semifinals": sf_results,
            "third_place_playoff": third_place_result,
            "final": final_result,
            "champion": final_res["winner"]
        }


def run_monte_carlo(n_simulations: int = 1000) -> pd.DataFrame:
    """
    Runs `n_simulations` tournament simulations stochastically and aggregates
    the probability of each team reaching various stages of the tournament.
    """
    # Get all 48 teams
    teams = []
    for grp, t_list in GROUPS.items():
        teams.extend(t_list)
    teams = sorted(list(set(teams)))

    # Pre-populate the cache for lightning-fast lookups
    precompute_matchups(teams)

    # Initialize statistics tracker
    stats = {
        t: {
            "group_winner": 0,
            "reached_r32": 0,
            "reached_r16": 0,
            "reached_qf": 0,
            "reached_sf": 0,
            "reached_final": 0,
            "champion": 0
        }
        for t in teams
    }

    for _ in range(n_simulations):
        res = simulate_tournament(fast=True)

        # Track group winners
        for g_winner in res["group_winners"]:
            stats[g_winner]["group_winner"] += 1

        # Track R32
        for t in res["r32_teams"]:
            stats[t]["reached_r32"] += 1

        # Track R16
        for t in res["r16_teams"]:
            stats[t]["reached_r16"] += 1

        # Track QF
        for t in res["qf_teams"]:
            stats[t]["reached_qf"] += 1

        # Track SF
        for t in res["sf_teams"]:
            stats[t]["reached_sf"] += 1

        # Track Final
        for t in res["finalist_teams"]:
            stats[t]["reached_final"] += 1

        # Track Champion
        stats[res["champion"]]["champion"] += 1

    # Convert counts to percentages
    rows = []
    for team, data in stats.items():
        rows.append({
            "Team": team,
            "Win Group (%)": round((data["group_winner"] / n_simulations) * 100, 1),
            "Reach R32 (%)": round((data["reached_r32"] / n_simulations) * 100, 1),
            "Reach R16 (%)": round((data["reached_r16"] / n_simulations) * 100, 1),
            "Reach QF (%)": round((data["reached_qf"] / n_simulations) * 100, 1),
            "Reach SF (%)": round((data["reached_sf"] / n_simulations) * 100, 1),
            "Reach Final (%)": round((data["reached_final"] / n_simulations) * 100, 1),
            "Champion (%)": round((data["champion"] / n_simulations) * 100, 1),
        })

    df = pd.DataFrame(rows).sort_values(by="Champion (%)", ascending=False).reset_index(drop=True)
    return df


if __name__ == "__main__":
    # Test single simulation
    print("Simulating single World Cup tournament...")
    res = simulate_tournament()
    print(f"Single run Champion: {res['champion']}")
    print(f"Final Score: {res['final']['team_a']} {res['final']['score']} {res['final']['team_b']} ({res['final']['details']})")

    # Test Monte Carlo simulation
    print("\nRunning Monte Carlo simulation (100 runs)...")
    import time
    start = time.time()
    df_mc = run_monte_carlo(100)
    end = time.time()
    print(f"Monte Carlo completed in {end - start:.3f} seconds.")
    print("Top 10 predicted champions:")
    print(df_mc.head(10).to_string())
