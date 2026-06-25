import pandas as pd

GAMES_CSV = "nba_bref_games_with_team_features_full.csv"
ODDS_CSV = "nba_odds_raw.csv"
OUT_CSV = "nba_with_odds.csv"

def clean_team_name(name: str) -> str:
    if not isinstance(name, str):
        return name
    return name.replace("*", "").strip()

# Load games
games = pd.read_csv(GAMES_CSV, parse_dates=["date"])
games["home_team"] = games["home_team"].apply(clean_team_name)
games["visitor_team"] = games["visitor_team"].apply(clean_team_name)

# Load odds 
odds = pd.read_csv(ODDS_CSV, parse_dates=["date"])


odds["home_team"] = odds["home_team"].apply(clean_team_name)
odds["away_team"] = odds["away_team"].apply(clean_team_name)

merged = games.merge(
    odds,
    left_on=["date", "home_team", "visitor_team"],
    right_on=["date", "home_team", "away_team"],
    how="inner",
)


merged.to_csv(OUT_CSV, index=False)
print("[INFO] Saved to", OUT_CSV)
