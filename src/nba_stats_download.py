import time
import requests
import pandas as pd
from functools import reduce

# =========================
# CONFIG
# =========================

# Seasons in Basketball-Reference style: NBA_2015 = 2014–15, NBA_2024 = 2023–24
# Change this however you want.
SEASONS = list(range(2015, 2025))  # 2015, 2016, ..., 2024  (10 seasons)

# polite delay between HTTP requests (seconds)
REQUEST_SLEEP = 1.0

OUTPUT_CSV = "nba_bref_games_with_team_features.csv"


# =========================
# HTTP HELPER
# =========================

def fetch_html_tables(url: str):
    """
    Fetches all HTML tables from a URL using pandas.read_html.
    Adds a small sleep to be polite.
    """
    print(f"[INFO] Fetching {url}")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    time.sleep(REQUEST_SLEEP)
    tables = pd.read_html(resp.text)
    return tables


# =========================
# UTILS
# =========================

def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flattens MultiIndex columns from Basketball-Reference into single strings.
    Example: ('Shooting', 'FG%') -> 'Shooting_FG%'.
    """
    if isinstance(df.columns, pd.MultiIndex):
        new_cols = []
        for tup in df.columns:
            parts = [str(p) for p in tup if p and str(p).strip() not in ["", "Unnamed: 0_level_0"]]
            name = "_".join(parts).strip("_")
            new_cols.append(name if name else "col")
        df.columns = new_cols
    else:
        df.columns = [str(c) for c in df.columns]
    return df


def clean_team_name(name: str) -> str:
    """
    Remove asterisks (playoff markers) and extra spaces from team names.
    """
    if not isinstance(name, str):
        return name
    return name.replace("*", "").strip()


# =========================
# 1. SEASON GAME SCHEDULE
# =========================

def fetch_season_schedule(season: int) -> pd.DataFrame:
    """
    Fetch the full schedule (and results) for one NBA season from:
        https://www.basketball-reference.com/leagues/NBA_{season}_games.html

    Returns a DataFrame with:
        season, date, visitor_team, visitor_pts, home_team, home_pts, home_win, etc.
    """
    url = f"https://www.basketball-reference.com/leagues/NBA_{season}_games.html"
    tables = fetch_html_tables(url)
    if not tables:
        raise RuntimeError(f"No tables found at {url}")

    # First table on the page is the schedule
    df = tables[0]
    df = flatten_columns(df)

    # Drop rows that are headers repeated in the middle ("Date" again) or NaNs
    df = df[df["Date"].notna()]
    df = df[df["Date"] != "Date"]

    # Some rows might be playoffs; if you only want regular season, you can filter by "Type"
    # But many schedules separate months; this table is usually regular-season only.
    # If there's a 'PTS' column for visitor and 'PTS.1' for home, rename them.
    rename_map = {}
    for col in df.columns:
        if "Visitor/Neutral" in col:
            rename_map[col] = "visitor_team"
        elif col == "PTS":
            # first PTS column (visitor)
            rename_map[col] = "visitor_pts"
        elif "Home/Neutral" in col:
            rename_map[col] = "home_team"
        elif col == "PTS.1":
            rename_map[col] = "home_pts"
        elif col == "Date":
            rename_map[col] = "date"

    df = df.rename(columns=rename_map)

    # Keep just the columns we care about (plus some extra like OT, Notes if present)
    keep_cols = ["date", "visitor_team", "visitor_pts", "home_team", "home_pts"]
    extra_cols = [c for c in df.columns if c not in keep_cols and c not in ["Unnamed: 6", "Unnamed: 7", "Spread"]]
    keep_cols = keep_cols + extra_cols
    df = df[keep_cols]

    # Convert scores to numeric
    df["visitor_pts"] = pd.to_numeric(df["visitor_pts"], errors="coerce")
    df["home_pts"] = pd.to_numeric(df["home_pts"], errors="coerce")

    # Drop rows with missing scores (future games or schedule-only rows)
    df = df.dropna(subset=["visitor_pts", "home_pts"])

    # Label
    df["season"] = season
    df["date"] = pd.to_datetime(df["date"])

    df["visitor_team"] = df["visitor_team"].apply(clean_team_name)
    df["home_team"] = df["home_team"].apply(clean_team_name)

    df["home_win"] = (df["home_pts"] > df["visitor_pts"]).astype(int)
    df["point_diff_home_minus_away"] = df["home_pts"] - df["visitor_pts"]

    return df.reset_index(drop=True)


# =========================
# 2. TEAM-SEASON FEATURES
# =========================

def fetch_team_season_tables(season: int) -> pd.DataFrame:
    """
    Fetch several team-level tables for one season from the main season summary page:
        https://www.basketball-reference.com/leagues/NBA_{season}.html

    We:
      - Grab all tables that have a 'Team' column.
      - Clean + flatten them.
      - Merge them into a single wide table keyed by (season, team).

    This gives you a ton of season-level features: SRS, ORtg, DRtg, Pace, etc.
    """
    url = f"https://www.basketball-reference.com/leagues/NBA_{season}.html"
    tables = fetch_html_tables(url)

    team_dfs = []

    for idx, raw in enumerate(tables):
        df = raw.copy()
        df = flatten_columns(df)

        # Only keep tables that have a "Team" column
        if "Team" not in df.columns:
            continue

        # Drop header / summary rows that sometimes repeat
        df = df[df["Team"].notna()]
        df["Team"] = df["Team"].astype(str)
        df = df[df["Team"] != "Team"]  # remove embedded header rows
        df = df[df["Team"] != "League Average"]  # drop league average rows

        df["Team"] = df["Team"].apply(clean_team_name)
        df["season"] = season

        # Set index for later merge
        df = df.set_index(["season", "Team"])

        # Give columns a suffix so we know which table they came from
        suffix = f"_t{idx}"
        # Avoid double-suffixing a "Rk" index-like column
        new_cols = []
        for c in df.columns:
            if c in ["Rk"]:
                new_cols.append(c + suffix)
            else:
                new_cols.append(f"{c}{suffix}")
        df.columns = new_cols

        team_dfs.append(df)

    if not team_dfs:
        raise RuntimeError(f"No team tables with 'Team' column found for season {season}")

    # Merge all team tables horizontally
    team_features = reduce(lambda left, right: left.join(right, how="outer"), team_dfs)

    # Drop duplicate columns (same name)
    team_features = team_features.loc[:, ~team_features.columns.duplicated()]

    # Convert all numeric-like columns to numeric where possible
    for c in team_features.columns:
        team_features[c] = pd.to_numeric(team_features[c], errors="ignore")

    return team_features.reset_index()  # columns: ['season', 'Team', ...features...]


# =========================
# 3. JOIN GAMES WITH TEAM FEATURES
# =========================

def build_games_with_team_features(seasons):
    """
    For each season:
      - Fetch schedule with results
      - Fetch team season features
      - Merge to get home_* and away_* season-level stats per game
    """
    all_games = []

    for season in seasons:
        print("\n==============================")
        print(f"  SEASON {season}")
        print("==============================")

        # --- schedule ---
        games_df = fetch_season_schedule(season)
        print(f"[INFO] Season {season}: {len(games_df)} games after filtering.")

        # --- team features ---
        team_feats = fetch_team_season_tables(season)
        print(f"[INFO] Season {season}: {team_feats['Team'].nunique()} teams in features.")

        # Prepare home and away feature tables
        home_feats = team_feats.copy()
        home_feats = home_feats.rename(columns={"Team": "home_team"})
        # add prefix home_
        home_cols = [c for c in home_feats.columns if c not in ["season", "home_team"]]
        home_feats = home_feats.rename(columns={c: f"home_{c}" for c in home_cols})

        away_feats = team_feats.copy()
        away_feats = away_feats.rename(columns={"Team": "visitor_team"})
        away_cols = [c for c in away_feats.columns if c not in ["season", "visitor_team"]]
        away_feats = away_feats.rename(columns={c: f"visitor_{c}" for c in away_cols})

        # Merge
        merged = games_df.merge(
            home_feats,
            on=["season", "home_team"],
            how="left"
        )
        merged = merged.merge(
            away_feats,
            on=["season", "visitor_team"],
            how="left"
        )

        print(f"[INFO] Season {season}: merged shape = {merged.shape}")
        all_games.append(merged)

    full = pd.concat(all_games, ignore_index=True)
    full = full.sort_values(["season", "date"]).reset_index(drop=True)
    return full


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    print(f"[INFO] Building dataset for seasons: {SEASONS}")
    df = build_games_with_team_features(SEASONS)
    print(f"[INFO] Final shape: {df.shape}")
    print(f"[INFO] Saving to {OUTPUT_CSV}")
    df.to_csv(OUTPUT_CSV, index=False)
    print("[INFO] Done.")