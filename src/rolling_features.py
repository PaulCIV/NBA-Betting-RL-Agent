"""

import pandas as pd

IN_CSV = "nba_with_odds.csv"
OUT_CSV = "nba_with_odds_rolling.csv"

df = pd.read_csv(IN_CSV, parse_dates=["date"])


home_cols = ["season", "date", "home_team", "home_pts", "visitor_pts", "home_win"]
away_cols = ["season", "date", "visitor_team", "visitor_pts", "home_pts", "home_win"]

home = df[home_cols].copy()
home.columns = ["season", "date", "team", "pts_for", "pts_against", "home_win"]
home["is_home"] = 1

away = df[away_cols].copy()
away.columns = ["season", "date", "team", "pts_for", "pts_against", "home_win"]
away["is_home"] = 0
away["home_win"] = 1 - away["home_win"]  

teams_games = pd.concat([home, away], ignore_index=True)
teams_games = teams_games.sort_values(["team", "date"]).reset_index(drop=True)

# Compute rolling stats per team
window_short = 5
window_long = 10

def add_rolling(group):
    group = group.sort_values("date")
    group["pf_last5"] = group["pts_for"].rolling(window_short).mean().shift(1)
    group["pa_last5"] = group["pts_against"].rolling(window_short).mean().shift(1)
    group["margin_last5"] = (group["pts_for"] - group["pts_against"]).rolling(window_short).mean().shift(1)
    group["win_rate_last5"] = group["home_win"].rolling(window_short).mean().shift(1)

    group["pf_last10"] = group["pts_for"].rolling(window_long).mean().shift(1)
    group["pa_last10"] = group["pts_against"].rolling(window_long).mean().shift(1)
    group["margin_last10"] = (group["pts_for"] - group["pts_against"]).rolling(window_long).mean().shift(1)
    group["win_rate_last10"] = group["home_win"].rolling(window_long).mean().shift(1)

    group["games_played"] = range(1, len(group) + 1)
    return group

teams_games = teams_games.groupby("team", group_keys=False).apply(add_rolling)

# Split back into home/away and merge into original df
home_features = teams_games[teams_games["is_home"] == 1].copy()
home_features = home_features.drop(columns=["pts_for", "pts_against", "home_win", "is_home"])
home_features = home_features.rename(columns={c: f"home_{c}" for c in home_features.columns if c not in ["season", "date", "team"]})
home_features = home_features.rename(columns={"team": "home_team"})

away_features = teams_games[teams_games["is_home"] == 0].copy()
away_features = away_features.drop(columns=["pts_for", "pts_against", "home_win", "is_home"])
away_features = away_features.rename(columns={c: f"visitor_{c}" for c in away_features.columns if c not in ["season", "date", "team"]})
away_features = away_features.rename(columns={"team": "visitor_team"})

df = df.merge(
    home_features,
    on=["season", "date", "home_team"],
    how="left",
)
df = df.merge(
    away_features,
    on=["season", "date", "visitor_team"],
    how="left",
)

print("[INFO] Final with rolling shape:", df.shape)
df.to_csv(OUT_CSV, index=False)
print("[INFO] Saved to", OUT_CSV)

"""