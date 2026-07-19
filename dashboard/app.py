"""
World Cup Match Predictor Dashboard

Run with:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Allow importing src.* when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.predict import predict_match, predict_goals, list_teams  # noqa: E402
from src.inference.simulator import simulate_tournament, GROUPS, run_monte_carlo

st.set_page_config(page_title="World Cup Match Predictor", layout="wide")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


@st.cache_data
def load_summary():
    df = pd.read_csv(DATA_DIR / "raw" / "FIFA - World Cup Summary.csv")
    df.columns = [c.strip().title().replace(" ", "_") for c in df.columns]
    df = df[df["Year"] >= 1998]
    return df


@st.cache_data
def load_standings(year: int):
    path = DATA_DIR / "raw" / "standings" / f"FIFA - {year}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_match_features():
    return pd.read_csv(DATA_DIR / "processed" / "matches_features.csv")


@st.cache_data
def load_metrics():
    import json
    with open(MODELS_DIR / "metrics.json") as f:
        return json.load(f)


@st.cache_resource
def load_model_artifacts():
    clf = joblib.load(MODELS_DIR / "match_predictor.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    feature_cols = joblib.load(MODELS_DIR / "feature_cols.joblib")
    # LabelEncoder maps integer outputs back to string class names
    le_path = MODELS_DIR / "label_encoder.joblib"
    le = joblib.load(le_path) if le_path.exists() else None
    return clf, scaler, feature_cols, le


@st.cache_data
def add_retrospective_predictions(df: pd.DataFrame) -> pd.DataFrame:
    clf, scaler, feature_cols, le = load_model_artifacts()
    X = df[feature_cols]
    proba = clf.predict_proba(scaler.transform(X))
    # Use LabelEncoder classes for string column names (e.g. "Away Win", "Draw", "Home Win")
    class_names = le.classes_ if le is not None else clf.classes_
    proba_df = pd.DataFrame(proba, columns=[f"prob_{c}" for c in class_names], index=df.index)
    out = pd.concat([df, proba_df], axis=1)
    raw_pred = clf.predict(scaler.transform(X))
    # Decode integer predictions back to string labels if LabelEncoder is present
    out["predicted"] = le.inverse_transform(raw_pred) if le is not None else raw_pred
    out["correct"] = out["predicted"] == out["result_label"]
    return out


st.title("World Cup Match Predictor")
st.caption("Explore World Cup history, browse 1998–2022 match results vs. model predictions, and simulate matchups.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Tournament History",
    "Tournament Deep Dive",
    "Match Browser",
    "Predict a Match",
    "World Cup 2026 Simulator",
    "⚽ Goal Predictor",
])

# ---------------------------------------------------------------------------
# Tab 1: Tournament History
# ---------------------------------------------------------------------------
with tab1:
    st.header("World Cup History (1998–2022)")
    summary = load_summary()

    col1, col2 = st.columns([2, 1])

    with col1:
        fig = px.line(
            summary, x="Year", y="Avg_Goals_Per_Game",
            markers=True, title="Average Goals per Game over Time"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        champ_counts = summary["Champion"].value_counts().reset_index()
        champ_counts.columns = ["Country", "Titles"]
        fig2 = px.bar(
            champ_counts, x="Titles", y="Country", orientation="h",
            title="World Cup Titles by Country"
        )
        fig2.update_layout(yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("All Tournaments")
    display_cols = ["Year", "Host", "Champion", "Runner_Up", "Third_Place", "Teams", "Matches_Played", "Goals_Scored", "Avg_Goals_Per_Game"]
    display_cols = [c for c in display_cols if c in summary.columns]
    st.dataframe(summary[display_cols], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2: Tournament Deep Dive
# ---------------------------------------------------------------------------
with tab2:
    st.header("Tournament Deep Dive")
    summary = load_summary()
    years = sorted(summary["Year"].unique(), reverse=True)
    year = st.selectbox("Select a World Cup year", years, key="deepdive_year")

    row = summary[summary["Year"] == year].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Host", row.get("Host", "—"))
    c2.metric("Champion", row.get("Champion", "—"))
    c3.metric("Runner Up", row.get("Runner_Up", "—"))
    c4.metric("Third Place", row.get("Third_Place", "—"))

    standings = load_standings(year)
    if standings is not None:
        st.subheader(f"{year} Final Standings")
        st.dataframe(
            standings.sort_values("Position"),
            use_container_width=True, hide_index=True
        )

        fig = px.bar(
            standings.sort_values("Points", ascending=False).head(10),
            x="Team", y="Points", color="Points",
            title=f"Top 10 Teams by Points — {year}"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"No standings file found for {year} (data/raw/standings/FIFA - {year}.csv).")

# ---------------------------------------------------------------------------
# Tab 3: Match Browser
# ---------------------------------------------------------------------------
with tab3:
    st.header("Match Browser (1998–2022)")
    st.caption("Actual results vs. the model's retrospective prediction (model was trained on 1998–2014, evaluated on 2018 & 2022).")

    matches = load_match_features()
    matches = add_retrospective_predictions(matches)

    metrics = load_metrics()
    m1, m2, m3 = st.columns(3)
    m1.metric("Test Accuracy", f"{metrics['test_accuracy']*100:.1f}%")
    m2.metric("Naive Baseline (Home Win)", f"{metrics['baseline_accuracy']*100:.1f}%")
    m3.metric("Test Log Loss", f"{metrics['test_log_loss']}")
    st.caption(metrics.get("note", ""))

    col1, col2, col3 = st.columns(3)
    with col1:
        year_filter = st.multiselect("Year", sorted(matches["year"].unique()), default=None)
    with col2:
        team_filter = st.text_input("Filter by team name (optional)")
    with col3:
        only_correct = st.selectbox("Prediction outcome", ["All", "Correct only", "Incorrect only"])

    filtered = matches.copy()
    if year_filter:
        filtered = filtered[filtered["year"].isin(year_filter)]
    if team_filter:
        filtered = filtered[
            filtered["home_team"].str.contains(team_filter, case=False)
            | filtered["away_team"].str.contains(team_filter, case=False)
        ]
    if only_correct == "Correct only":
        filtered = filtered[filtered["correct"]]
    elif only_correct == "Incorrect only":
        filtered = filtered[~filtered["correct"]]

    display = filtered[[
        "year", "date", "stage", "home_team", "home_score", "away_score", "away_team",
        "result_label", "predicted", "prob_Home Win", "prob_Draw", "prob_Away Win"
    ]].rename(columns={
        "result_label": "Actual Result", "predicted": "Predicted Result",
        "prob_Home Win": "P(Home Win)", "prob_Draw": "P(Draw)", "prob_Away Win": "P(Away Win)"
    })
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption(f"{len(filtered)} matches shown")

# ---------------------------------------------------------------------------
# Tab 4: Predict a Match
# ---------------------------------------------------------------------------
with tab4:
    st.header("Predict a Match")
    st.caption("Uses each team's current Elo rating and recent form (as of the end of 2022) to estimate outcome probabilities for a hypothetical matchup.")

    # Filter to only show teams playing in the World Cup 2026
    teams_2026 = sorted(list({t for group in GROUPS.values() for t in group}))
    teams = [t for t in list_teams() if t in teams_2026]

    col1, col2 = st.columns(2)
    with col1:
        home_team = st.selectbox("Home Team", teams, index=teams.index("Brazil") if "Brazil" in teams else 0)
    with col2:
        away_team = st.selectbox("Away Team", teams, index=teams.index("Argentina") if "Argentina" in teams else 1)

    if home_team == away_team:
        st.warning("Pick two different teams.")
    else:
        result = predict_match(home_team, away_team)
        st.subheader(f"{home_team} vs {away_team}")

        cols = st.columns(3)
        for col, (label, prob) in zip(cols, result.items()):
            col.metric(label, f"{prob*100:.1f}%")

        fig = px.bar(
            x=list(result.keys()), y=list(result.values()),
            labels={"x": "Outcome", "y": "Probability"},
            title="Predicted Outcome Probabilities",
            range_y=[0, 1],
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Note: predictions are based on historical Elo/form and have moderate "
            "accuracy (~54% on held-out World Cups); use as a guide, not a guarantee."
        )

# ---------------------------------------------------------------------------
# Tab 5: World Cup 2026 Simulator
# ---------------------------------------------------------------------------
FLAGS = {
    'Algeria': '🇩🇿',
    'Argentina': '🇦🇷',
    'Australia': '🇦🇺',
    'Austria': '🇦🇹',
    'Belgium': '🇧🇪',
    'Bosnia and Herzegovina': '🇧🇦',
    'Brazil': '🇧🇷',
    'Canada': '🇨🇦',
    'Cape Verde': '🇨🇻',
    'Colombia': '🇨🇴',
    'Congo DR': '🇨🇩',
    'Croatia': '🇭🇷',
    'Curaçao': '🇨🇼',
    'Czechia': '🇨🇿',
    'Denmark': '🇩🇰',
    'Ecuador': '🇪🇨',
    'Egypt': '🇪🇬',
    'England': '🏴󠁧󠁢󠁥󠁮󠁧󠁿',
    'France': '🇫🇷',
    'Germany': '🇩🇪',
    'Ghana': '🇬🇭',
    'Haiti': '🇭🇹',
    'Iran': '🇮🇷',
    'Iraq': '🇮🇶',
    'Italy': '🇮🇹',
    'Ivory Coast': '🇨🇮',
    'Japan': '🇯🇵',
    'Jordan': '🇯🇴',
    'Mexico': '🇲🇽',
    'Morocco': '🇲🇦',
    'Netherlands': '🇳🇱',
    'New Zealand': '🇳🇿',
    'Norway': '🇳🇴',
    'Panama': '🇵🇦',
    'Paraguay': '🇵🇾',
    'Peru': '🇵🇪',
    'Poland': '🇵🇱',
    'Portugal': '🇵🇹',
    'Qatar': '🇶🇦',
    'Saudi Arabia': '🇸🇦',
    'Scotland': '🏴󠁧󠁢󠁳󠁣󠁴󠁿',
    'Senegal': '🇸🇳',
    'South Africa': '🇿🇦',
    'South Korea': '🇰🇷',
    'Spain': '🇪🇸',
    'Sweden': '🇸🇪',
    'Switzerland': '🇨🇭',
    'Tunisia': '🇹🇳',
    'Türkiye': '🇹🇷',
    'Uruguay': '🇺🇾',
    'USA': '🇺🇸',
    'Uzbekistan': '🇺🇿'
}

def get_flag(team_name: str) -> str:
    return FLAGS.get(team_name, "🏳️")

with tab5:
    st.header("World Cup 2026 Simulator")
    st.caption("Run a full stochastic simulation of the 48-team World Cup 2026 based on team Elo ratings and current form.")

    st.subheader("Tournament Groups (48 Teams)")
    cols = st.columns(4)
    group_list = list(GROUPS.keys())
    for idx, grp in enumerate(group_list):
        col = cols[idx % 4]
        with col:
            with st.expander(f"📁 {grp}", expanded=False):
                for t in GROUPS[grp]:
                    st.write(f"{get_flag(t)} {t}")

    st.markdown(" ")
    if "mc_results" not in st.session_state:
        with st.spinner("Running Monte Carlo simulation (500 runs)..."):
            st.session_state["mc_results"] = run_monte_carlo(500)
            st.session_state["sim_results"] = simulate_tournament(fast=False)

    if st.button("🔄 Re-run Monte Carlo Simulation (500 runs)", type="primary"):
        with st.spinner("Re-running Monte Carlo simulation..."):
            st.session_state["mc_results"] = run_monte_carlo(500)
            st.session_state["sim_results"] = simulate_tournament(fast=False)

    if "mc_results" in st.session_state:
        st.subheader("Monte Carlo Simulation Results (Progression Probabilities)")
        st.caption("Aggregated progression likelihoods (%) for each team based on 500 stochastic tournament runs.")
        mc_df = st.session_state["mc_results"]
        display_mc_df = mc_df.copy()
        display_mc_df["Team"] = display_mc_df["Team"].apply(lambda x: f"{get_flag(x)} {x}")
        st.dataframe(display_mc_df, hide_index=True, use_container_width=True)

    if "sim_results" in st.session_state:
        res = st.session_state["sim_results"]
        champ = res["champion"]

        with st.expander("🔍 Explore a Sample Tournament Run (Bracket & Standings)", expanded=False):
            st.markdown(
                f"""
                <div style="background-color:#1e293b;padding:25px;border-radius:15px;text-align:center;border:2px solid #eab308;margin-bottom:20px;">
                    <h1 style="color:#eab308;margin:0;font-size:3em;font-family:'Outfit', sans-serif;">🏆 SAMPLE CHAMPION 🏆</h1>
                    <h2 style="color:white;margin:10px 0 0 0;font-size:2.5em;font-family:'Outfit', sans-serif;">{get_flag(champ)} {champ} {get_flag(champ)}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("🥇 The Final")
                f = res["final"]
                st.markdown(
                    f"**{get_flag(f['team_a'])} {f['team_a']}** vs **{get_flag(f['team_b'])} {f['team_b']}**  \n"
                    f"Score: `{f['score']}`  \n"
                    f"*Details:* {f['details']}"
                )
            with col2:
                st.subheader("🥉 Third Place Play-off")
                tp = res["third_place_playoff"]
                st.markdown(
                    f"**{get_flag(tp['team_a'])} {tp['team_a']}** vs **{get_flag(tp['team_b'])} {tp['team_b']}**  \n"
                    f"Score: `{tp['score']}`  \n"
                    f"*Details:* {tp['details']}"
                )

            st.markdown("---")
            sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs([
                "Group Stage Results",
                "Round of 32 & 16",
                "Quarterfinals & Semifinals",
                "Visual Bracket Overview"
            ])

            with sub_tab1:
                st.subheader("Group Standings")
                g_cols = st.columns(3)
                for idx, (grp_name, df) in enumerate(res["group_standings"].items()):
                    with g_cols[idx % 3]:
                        st.write(f"### {grp_name}")
                        display_df = df.copy().rename(columns={
                            "position": "Pos", "team": "Team", "played": "Pld",
                            "wins": "W", "draws": "D", "losses": "L",
                            "gf": "GF", "ga": "GA", "gd": "GD", "points": "Pts"
                        })
                        display_df["Team"] = display_df["Team"].apply(lambda x: f"{get_flag(x)} {x}")
                        st.dataframe(display_df, hide_index=True)

            with sub_tab2:
                col_r32, col_r16 = st.columns(2)
                with col_r32:
                    st.subheader("Round of 32")
                    for m in res["round_of_32"]:
                        st.write(
                            f"**{m['match']}**: {get_flag(m['team_a'])} {m['team_a']} vs {get_flag(m['team_b'])} {m['team_b']}  \n"
                            f"Result: `{m['score']}` | **Winner:** {get_flag(m['winner'])} {m['winner']}  \n"
                            f"*Details:* {m['details']}  \n"
                            "---"
                        )
                with col_r16:
                    st.subheader("Round of 16")
                    for m in res["round_of_16"]:
                        st.write(
                            f"**{m['match']}**: {get_flag(m['team_a'])} {m['team_a']} vs {get_flag(m['team_b'])} {m['team_b']}  \n"
                            f"Result: `{m['score']}` | **Winner:** {get_flag(m['winner'])} {m['winner']}  \n"
                            f"*Details:* {m['details']}  \n"
                            "---"
                        )

            with sub_tab3:
                col_qf, col_sf = st.columns(2)
                with col_qf:
                    st.subheader("Quarterfinals")
                    for m in res["quarterfinals"]:
                        st.write(
                            f"**{m['match']}**: {get_flag(m['team_a'])} {m['team_a']} vs {get_flag(m['team_b'])} {m['team_b']}  \n"
                            f"Result: `{m['score']}` | **Winner:** {get_flag(m['winner'])} {m['winner']}  \n"
                            f"*Details:* {m['details']}  \n"
                            "---"
                        )
                with col_sf:
                    st.subheader("Semifinals")
                    for m in res["semifinals"]:
                        st.write(
                            f"**{m['match']}**: {get_flag(m['team_a'])} {m['team_a']} vs {get_flag(m['team_b'])} {m['team_b']}  \n"
                            f"Result: `{m['score']}` | **Winner:** {get_flag(m['winner'])} {m['winner']}  \n"
                            f"*Details:* {m['details']}  \n"
                            "---"
                        )

            with sub_tab4:
                st.subheader("Knockout Bracket (Final Four)")
                sf1 = res["semifinals"][0]
                sf2 = res["semifinals"][1]
                final = res["final"]

                # Escape quotes for mermaid compatibility
                sf1_a = sf1['team_a'].replace('"', '')
                sf1_b = sf1['team_b'].replace('"', '')
                sf2_a = sf2['team_a'].replace('"', '')
                sf2_b = sf2['team_b'].replace('"', '')
                sf1_w = sf1['winner'].replace('"', '')
                sf2_w = sf2['winner'].replace('"', '')
                champ_clean = champ.replace('"', '')

                mermaid_code = f"""
                graph TD
                    SF1_A["{get_flag(sf1_a)} {sf1_a}"] --> SF1["SF 1: {sf1['score']}"]
                    SF1_B["{get_flag(sf1_b)} {sf1_b}"] --> SF1
                    
                    SF2_A["{get_flag(sf2_a)} {sf2_a}"] --> SF2["SF 2: {sf2['score']}"]
                    SF2_B["{get_flag(sf2_b)} {sf2_b}"] --> SF2
                    
                    SF1 -->|"{get_flag(sf1_w)} {sf1_w}"| F["Final: {final['score']}"]
                    SF2 -->|"{get_flag(sf2_w)} {sf2_w}"| F
                    
                    F -->|🏆 Champion| C["🏆 {champ_clean} 🏆"]
                    
                    style C fill:#eab308,stroke:#333,stroke-width:2px,color:#fff;
                """
                st.markdown(f"```mermaid\n{mermaid_code}\n```")

# ---------------------------------------------------------------------------
# Tab 6: Goal Predictor
# ---------------------------------------------------------------------------
import plotly.graph_objects as go
import numpy as np

with tab6:
    st.header("⚽ Goal Predictor")
    st.caption(
        "Predicts the expected number of goals each team will score using a "
        "Poisson regression model trained on World Cup matches (1998–2022). "
        "Hover the heatmap to explore exact-score probabilities."
    )

    teams_2026_gp = sorted(list({t for group in GROUPS.values() for t in group}))
    teams_gp = [t for t in list_teams() if t in teams_2026_gp]

    col_gp1, col_gp2, col_gp3 = st.columns([2, 2, 1])
    with col_gp1:
        gp_home = st.selectbox(
            "Home Team", teams_gp,
            index=teams_gp.index("Brazil") if "Brazil" in teams_gp else 0,
            key="gp_home"
        )
    with col_gp2:
        gp_away = st.selectbox(
            "Away Team", teams_gp,
            index=teams_gp.index("Argentina") if "Argentina" in teams_gp else 1,
            key="gp_away"
        )
    with col_gp3:
        gp_knockout = st.checkbox("Knockout Stage", value=False, key="gp_knockout")

    if gp_home == gp_away:
        st.warning("Pick two different teams.")
    else:
        try:
            gp = predict_goals(gp_home, gp_away, is_knockout=gp_knockout)

            # ── Key metrics row ──────────────────────────────────────────────
            st.markdown("---")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                f"⚽ {get_flag(gp_home)} xG",
                f"{gp['lambda_home']:.2f}",
                help="Expected goals for the home team"
            )
            m2.metric(
                f"⚽ {get_flag(gp_away)} xG",
                f"{gp['lambda_away']:.2f}",
                help="Expected goals for the away team"
            )
            mls = gp["most_likely_score"]
            m3.metric(
                "🎯 Most Likely Score",
                f"{mls[0]} – {mls[1]}",
                help="Single most probable exact scoreline"
            )
            m4.metric(
                "📈 Over 2.5 Goals",
                f"{gp['prob_over_2_5']*100:.1f}%",
                help="Probability total goals exceeds 2.5"
            )
            m5.metric(
                "🔁 Both Teams Score",
                f"{gp['prob_btts']*100:.1f}%",
                help="Probability both teams score at least one goal"
            )

            st.markdown("---")

            # ── Score probability heatmap ────────────────────────────────────
            max_goals_disp = 6
            grid_size = max_goals_disp + 1
            z = np.zeros((grid_size, grid_size))
            for (i, j), p in gp["score_grid"].items():
                if i <= max_goals_disp and j <= max_goals_disp:
                    z[i][j] = p * 100  # convert to %

            # Annotate each cell with probability
            annotations = []
            for i in range(grid_size):
                for j in range(grid_size):
                    annotations.append(
                        dict(
                            x=j, y=i, text=f"{z[i][j]:.1f}%",
                            xref="x", yref="y",
                            showarrow=False,
                            font=dict(size=11, color="white" if z[i][j] < 8 else "#1e293b")
                        )
                    )

            fig_heat = go.Figure(data=go.Heatmap(
                z=z,
                x=[str(j) for j in range(grid_size)],
                y=[str(i) for i in range(grid_size)],
                colorscale=[
                    [0, "#0f172a"],
                    [0.3, "#1d4ed8"],
                    [0.7, "#06b6d4"],
                    [1.0, "#fbbf24"]
                ],
                showscale=True,
                colorbar=dict(title="Prob (%)")
            ))
            fig_heat.update_layout(
                title=dict(
                    text=f"Score Probability Grid — {get_flag(gp_home)} {gp_home} vs {get_flag(gp_away)} {gp_away}",
                    font=dict(size=16)
                ),
                xaxis_title=f"{gp_away} Goals (away)",
                yaxis_title=f"{gp_home} Goals (home)",
                annotations=annotations,
                height=480,
                plot_bgcolor="#0f172a",
                paper_bgcolor="#0f172a",
                font=dict(color="white"),
                xaxis=dict(gridcolor="#1e293b"),
                yaxis=dict(gridcolor="#1e293b"),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

            # ── Top 10 most likely scorelines ────────────────────────────────
            st.subheader("🏅 Top 10 Most Likely Scorelines")
            top_scores = sorted(gp["score_grid"].items(), key=lambda x: x[1], reverse=True)[:10]
            score_rows = []
            for rank, ((hg, ag), prob) in enumerate(top_scores, 1):
                if hg > ag:
                    result_label = f"{get_flag(gp_home)} {gp_home} Win"
                elif hg < ag:
                    result_label = f"{get_flag(gp_away)} {gp_away} Win"
                else:
                    result_label = "Draw"
                score_rows.append({
                    "Rank": rank,
                    "Score": f"{hg} – {ag}",
                    "Result": result_label,
                    "Probability": f"{prob*100:.2f}%"
                })

            score_df = pd.DataFrame(score_rows)
            st.dataframe(score_df, use_container_width=True, hide_index=True)

            # ── Goals distribution bar charts ─────────────────────────────────
            st.subheader("📊 Individual Team Goal Distributions")
            col_d1, col_d2 = st.columns(2)

            goal_labels = [str(g) for g in range(grid_size)]

            with col_d1:
                # Home goals marginal distribution
                from scipy.stats import poisson as _poisson
                home_probs = [_poisson.pmf(g, gp["lambda_home"]) * 100 for g in range(grid_size)]
                fig_h = go.Figure(go.Bar(
                    x=goal_labels, y=home_probs,
                    marker_color=["#fbbf24" if g == mls[0] else "#1d4ed8" for g in range(grid_size)],
                    text=[f"{p:.1f}%" for p in home_probs],
                    textposition="outside"
                ))
                fig_h.update_layout(
                    title=f"{get_flag(gp_home)} {gp_home} — Goals Scored",
                    xaxis_title="Goals", yaxis_title="Probability (%)",
                    plot_bgcolor="#0f172a", paper_bgcolor="#0f172a",
                    font=dict(color="white"),
                    showlegend=False, height=320
                )
                st.plotly_chart(fig_h, use_container_width=True)

            with col_d2:
                # Away goals marginal distribution
                away_probs = [_poisson.pmf(g, gp["lambda_away"]) * 100 for g in range(grid_size)]
                fig_a = go.Figure(go.Bar(
                    x=goal_labels, y=away_probs,
                    marker_color=["#fbbf24" if g == mls[1] else "#f97316" for g in range(grid_size)],
                    text=[f"{p:.1f}%" for p in away_probs],
                    textposition="outside"
                ))
                fig_a.update_layout(
                    title=f"{get_flag(gp_away)} {gp_away} — Goals Scored",
                    xaxis_title="Goals", yaxis_title="Probability (%)",
                    plot_bgcolor="#0f172a", paper_bgcolor="#0f172a",
                    font=dict(color="white"),
                    showlegend=False, height=320
                )
                st.plotly_chart(fig_a, use_container_width=True)

            st.caption(
                "⚡ Model: Independent Poisson regression trained on World Cup 1998–2022 data. "
                "xG (expected goals) are derived from Elo ratings and recent form. "
                "Score probabilities assume goals are statistically independent."
            )

        except RuntimeError as e:
            st.error(str(e))
            st.info("Run: `.venv/bin/python -m src.models.train_goal_models` to train goal models.")
        except Exception as e:
            st.error(f"Could not generate goal prediction: {e}")
