import pandas as pd
import numpy as np

BREF_CSV = "nba_bref_games_with_team_features.csv"
ODDS_CSV = "nba_2008-2025.csv"
OUT_MERGED = "nba_merged_with_odds.csv"
OUT_FINAL = "nba_master_with_odds_rolling.csv"


# name map

TEAM_MAP = {
    "atl": "Atlanta Hawks",
    "bkn": "Brooklyn Nets",
    "bos": "Boston Celtics",
    "cha": "Charlotte Hornets",
    "chi": "Chicago Bulls",
    "cle": "Cleveland Cavaliers",
    "dal": "Dallas Mavericks",
    "den": "Denver Nuggets",
    "det": "Detroit Pistons",
    "gs":  "Golden State Warriors",
    "hou": "Houston Rockets",
    "ind": "Indiana Pacers",
    "lac": "Los Angeles Clippers",
    "lal": "Los Angeles Lakers",
    "mem": "Memphis Grizzlies",
    "mia": "Miami Heat",
    "mil": "Milwaukee Bucks",
    "min": "Minnesota Timberwolves",
    "no":  "New Orleans Pelicans",
    "ny":  "New York Knicks",
    "okc": "Oklahoma City Thunder",
    "orl": "Orlando Magic",
    "phi": "Philadelphia 76ers",
    "phx": "Phoenix Suns",
    "por": "Portland Trail Blazers",
    "sa":  "San Antonio Spurs",
    "sac": "Sacramento Kings",
    "tor": "Toronto Raptors",
    "utah": "Utah Jazz",
    "wsh": "Washington Wizards",
}



bref = pd.read_csv(BREF_CSV)


odds = pd.read_csv(ODDS_CSV)



bref["date"] = pd.to_datetime(bref["date"])
odds["date"] = pd.to_datetime(odds["date"])

#kaggle map


odds["visitor_team"] = odds["away"].map(TEAM_MAP)
odds["home_team"] = odds["home"].map(TEAM_MAP)

unmapped_away = odds[odds["visitor_team"].isna()]["away"].unique()
unmapped_home = odds[odds["home_team"].isna()]["home"].unique()



merged = pd.merge(
    bref,
    odds,
    on=["date", "home_team", "visitor_team"],
    how="inner",
    suffixes=("_bref", "_odds"),
)



merged["date"] = pd.to_datetime(merged["date"])

merged.to_csv(OUT_MERGED, index=False)



#rolling features
def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    
    base = df.copy()

   
    base["date"] = pd.to_datetime(base["date"])

    
    home_cols = ["date", "home_team", "home_pts", "visitor_pts", "home_win"]
    away_cols = ["date", "visitor_team", "visitor_pts", "home_pts", "home_win"]

    home = base[home_cols].copy()
    home.columns = ["date", "team", "pts_for", "pts_against", "home_win"]
    home["is_home"] = 1

    away = base[away_cols].copy()
    away.columns = ["date", "team", "pts_for", "pts_against", "home_win"]
    away["is_home"] = 0
    away["home_win"] = 1 - away["home_win"]

    team_games = pd.concat([home, away], ignore_index=True)

    
    team_games["date"] = pd.to_datetime(team_games["date"])

    team_games = team_games.sort_values(["team", "date"]).reset_index(drop=True)

    def compute_rolling(group: pd.DataFrame) -> pd.DataFrame:
        group = group.sort_values("date")
        margin = group["pts_for"] - group["pts_against"]

        for w in [5, 10]:
            group[f"pf_last{w}"] = group["pts_for"].rolling(w).mean().shift(1)
            group[f"pa_last{w}"] = group["pts_against"].rolling(w).mean().shift(1)
            group[f"margin_last{w}"] = margin.rolling(w).mean().shift(1)
            group[f"win_rate_last{w}"] = group["home_win"].rolling(w).mean().shift(1)

        group["prev_date"] = group["date"].shift(1)
        group["rest_days"] = (group["date"] - group["prev_date"]).dt.days
        group["is_b2b"] = (group["rest_days"] == 1).astype(float)

        group["games_played"] = np.arange(1, len(group) + 1)

        return group

    team_games = team_games.groupby("team", group_keys=False).apply(compute_rolling)
    team_games = team_games.drop(columns=["prev_date"])

    home_feats = team_games[team_games["is_home"] == 1].copy()
    home_feats = home_feats.drop(columns=["pts_for", "pts_against", "home_win", "is_home"])
    home_feats = home_feats.rename(columns={"team": "home_team"})

    for col in list(home_feats.columns):
        if col not in ["date", "home_team"]:
            home_feats.rename(columns={col: f"home_{col}"}, inplace=True)

    visitor_feats = team_games[team_games["is_home"] == 0].copy()
    visitor_feats = visitor_feats.drop(columns=["pts_for", "pts_against", "home_win", "is_home"])
    visitor_feats = visitor_feats.rename(columns={"team": "visitor_team"})

    for col in list(visitor_feats.columns):
        if col not in ["date", "visitor_team"]:
            visitor_feats.rename(columns={col: f"visitor_{col}"}, inplace=True)

    out = base.merge(home_feats, on=["date", "home_team"], how="left")
    out = out.merge(visitor_feats, on=["date", "visitor_team"], how="left")

    return out



merged_rolling = add_rolling_features(merged)
print("[INFO] Final shape with rolling:", merged_rolling.shape)

merged_rolling.to_csv(OUT_FINAL, index=False)
print(f"[INFO] Saved final dataset with odds + rolling to {OUT_FINAL}")