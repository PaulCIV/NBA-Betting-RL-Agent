
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces



import numpy as np
import gymnasium as gym
from gymnasium import spaces

class NBABettingEnv(gym.Env):
    def __init__(
        self,
        slates,
        max_games_per_day,
        num_features_per_team,
        bet_sizes=(0.0, 0.005, 0.01, 0.02, 0.05),
        initial_bankroll=1000.0,
        day_budget_frac=0.05,
        bankroll_floor_frac=0.2,
        no_bet_penalty=0.001
    ):
    # this is the bane the no bet must be included DONT FORGET ^^
        super().__init__()

        self.slates = slates
        self.max_K = int(max_games_per_day)
        self.F = int(num_features_per_team)

        self.bet_sizes = np.asarray(bet_sizes, dtype=np.float32)
        self.initial_bankroll = float(initial_bankroll)
        self.day_budget_frac = float(day_budget_frac)
        self.bankroll_floor_frac = float(bankroll_floor_frac)
        self.no_bet_penalty = float(no_bet_penalty)

        
        self.action_space = spaces.MultiDiscrete([3, len(self.bet_sizes)] * self.max_K)

        
        per_game_dim = 1 + 2 + self.F + self.F  
        self.obs_dim = 2 + self.max_K * per_game_dim
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self.rng = np.random.default_rng()
        self._episode_reset_state()

    
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._episode_reset_state()
        return self._get_obs(), {}

    def render(self):
        print(
            f"Day {self.day_idx+1}/{len(self.slates)} | "
            f"Bankroll: ${self.bankroll:,.2f}"
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.int64)
        sides   = action[0::2]
        size_ix = action[1::2]

        day_budget = self.day_budget_frac * self.bankroll
        stakes = np.zeros(self.max_K, dtype=np.float32)
        chosen = np.zeros(self.max_K, dtype=np.int8)

        
        for i in range(self.max_K):
            if not self.valid_mask[i]:
                continue
            if sides[i] == 0:
                continue

            stake = float(self.bet_sizes[size_ix[i]] * day_budget)
            if stake > 0:
                stakes[i] = stake
                chosen[i] = sides[i]

        
        total_req = stakes.sum()
        if total_req > day_budget and total_req > 0:
            stakes *= day_budget / total_req

      
        pnl = 0.0
        num_bets = 0

        for i in range(self.max_K):
            if not self.valid_mask[i] or chosen[i] == 0:
                continue

            num_bets += 1

            p_home = float(np.clip(self.implied_home[i], 1e-3, 1 - 1e-3))
            p_away = float(np.clip(self.implied_away[i], 1e-3, 1 - 1e-3))
            stake  = float(stakes[i])
            home_won = (self.result[i] == 1)

            
            if chosen[i] == 1:  
                pnl += stake * ((1.0 / p_home) - 1.0) if home_won else -stake
            else:              
                pnl += stake * ((1.0 / p_away) - 1.0) if (not home_won) else -stake

        prev_bankroll = self.bankroll
        self.bankroll += pnl

        
        any_valid_games = bool(self.valid_mask.any())
        any_bet = (num_bets > 0)

        if not any_valid_games:
            
            reward = 0.0
        elif not any_bet:
            
            reward = -1.0
        else:
            
            if pnl > 0:
                
                reward = 1.0
            elif pnl < 0:
                
                reward = 0.0
            else:
                reward = 0.0

        reward = float(np.clip(reward, -1.0, 1.0))
        

        
        self.day_idx += 1
        done = (
            self.day_idx >= len(self.slates) or
            self.bankroll <= self.bankroll_floor_frac * self.initial_bankroll
        )

        if not done:
            self._cache_today()

        return self._get_obs(), reward, done, False, {
            "pnl": pnl,
            "bankroll": self.bankroll,
            "num_bets": num_bets,
            "reward": reward,
        }
       
        

  
    def _episode_reset_state(self):
        self.bankroll = float(self.initial_bankroll)
        self.day_idx = 0
        self._cache_today()

    def _cache_today(self):
        slate = self.slates[self.day_idx]
        K = min(len(slate["implied_home"]), self.max_K)

        self.valid_mask = np.zeros(self.max_K, dtype=bool)
        self.valid_mask[:K] = True

        # Pad 1D
        def pad1(x, fill=0.0):
            arr = np.full(self.max_K, fill, dtype=np.float32)
            x = np.asarray(x, dtype=np.float32)
            arr[:len(x)] = x[:self.max_K]
            return arr

        # Pad 2D
        def pad2(x, fill=0.0):
            out = np.full((self.max_K, self.F), fill, dtype=np.float32)
            x = np.asarray(x, dtype=np.float32)
            out[:x.shape[0], :x.shape[1]] = x[:self.max_K, :self.F]
            return out

        self.implied_home = pad1(slate["implied_home"], 0.5)
        self.implied_away = pad1(slate["implied_away"], 0.5)
        self.home_feats   = pad2(slate["home_feats"], 0.0)
        self.away_feats   = pad2(slate["away_feats"], 0.0)
        self.result       = pad1(slate["result"], -1.0)

    def _get_obs(self):
        bankroll_norm = np.float32(self.bankroll / self.initial_bankroll)
        day_budget_norm = np.float32((self.day_budget_frac * self.bankroll) / self.initial_bankroll)

        obs = [bankroll_norm, day_budget_norm]

        for i in range(self.max_K):
            obs.append(1.0 if self.valid_mask[i] else 0.0)
            obs.append(self.implied_home[i])
            obs.append(self.implied_away[i])
            obs.extend(self.home_feats[i])
            obs.extend(self.away_feats[i])

        return np.asarray(obs, dtype=np.float32)




DATA_CSV = "nba_master_with_odds_rolling.csv"  


def american_to_prob(odds_array):
    
    odds = np.asarray(odds_array, dtype=np.float32)
    probs = np.empty_like(odds, dtype=np.float32)

    neg_mask = odds < 0
    pos_mask = ~neg_mask

   
    probs[neg_mask] = (-odds[neg_mask]) / ((-odds[neg_mask]) + 100.0)

    probs[pos_mask] = 100.0 / (odds[pos_mask] + 100.0)

    return np.clip(probs, 1e-3, 1 - 1e-3)


def pick_moneyline_columns(df):
    
    candidates_home = [
        "moneyline_home",
        "home_moneyline",
        "home_ml",
        "ml_home",
    ]
    candidates_away = [
        "moneyline_away",
        "away_moneyline",
        "away_ml",
        "ml_away",
    ]

    home_col = None
    away_col = None

    for c in candidates_home:
        if c in df.columns:
            home_col = c
            break

    for c in candidates_away:
        if c in df.columns:
            away_col = c
            break

    if home_col is None or away_col is None:
        raise RuntimeError(
            f"Could not find moneyline columns in df. "
            f"Cols present: {list(df.columns)[:50]}"
        )

    
    return home_col, away_col


def pick_feature_columns(df):
   
    blacklist = {
        "home_win",
        "home_pts",
        "home_any_injured",
        "home_implied_home",  
        "home_implied_away",
    }

   
    home_candidates = []
    for col in df.columns:
        if not col.startswith("home_"):
            continue
        if col in blacklist:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            home_candidates.append(col)

    
    home_features = []
    visitor_features = []
    for hc in home_candidates:
        vc = hc.replace("home_", "visitor_", 1)
        if vc in df.columns and pd.api.types.is_numeric_dtype(df[vc]):
            home_features.append(hc)
            visitor_features.append(vc)

    
    return home_features, visitor_features


def build_slates_from_df(df):
    
    
    df = df.copy()

    
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_win"])

    
    home_ml_col, away_ml_col = pick_moneyline_columns(df)

    
    before = len(df)
    df = df.dropna(subset=[home_ml_col, away_ml_col])
    after = len(df)
    

    
    home_feat_cols, visitor_feat_cols = pick_feature_columns(df)

    slates = []

    
    for date, group in df.sort_values("date").groupby("date"):
        g = group.reset_index(drop=True)
        if len(g) == 0:
            continue

        implied_home = american_to_prob(g[home_ml_col].values)
        implied_away = american_to_prob(g[away_ml_col].values)

        home_feats = g[home_feat_cols].values.astype(np.float32)
        away_feats = g[visitor_feat_cols].values.astype(np.float32)

        result = g["home_win"].values.astype(np.int32)

        slates.append({
            "implied_home": implied_home,
            "implied_away": implied_away,
            "home_feats":   home_feats,
            "away_feats":   away_feats,
            "result":       result,
        })

    max_K = max(len(s["implied_home"]) for s in slates)
    F = len(home_feat_cols)
    

    return slates, max_K, F
        



#sanity test
if __name__ == "__main__":
   
    df = pd.read_csv(DATA_CSV)


    slates, max_K, F = build_slates_from_df(df)

    
    env = NBABettingEnv(
        slates=slates,
        max_games_per_day=max_K,
        num_features_per_team=F,
        bet_sizes=(0.0, 0.005, 0.01, 0.02, 0.05),
        initial_bankroll=1000.0,
        day_budget_frac=0.05,
        bankroll_floor_frac=0.2,
    )

    
    obs, _ = env.reset(seed=42)


    for t in range(200):
        
        side = np.random.randint(0, 3, size=max_K, dtype=np.int64)
        size = np.random.randint(0, len(env.bet_sizes), size=max_K, dtype=np.int64)
        action = np.vstack([side, size]).T.reshape(-1)

        obs, reward, done, trunc, info = env.step(action)
        env.render()
        print("  Reward:", round(reward, 4), "| Bankroll:", round(info["bankroll"], 2))

        if done:
            print("[INFO] Episode finished early.")
            break