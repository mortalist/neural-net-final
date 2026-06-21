"""Shared configuration for the event-fingerprinting project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"

EVENTS_CSV = DATA_DIR / "events.csv"
REACTION_CSV = DATA_DIR / "reaction_times.csv"
QUIET_DAYS_CSV = DATA_DIR / "quiet_days.csv"
DATASET_NPZ = DATA_DIR / "dataset.npz"
RESULTS_JSON = DATA_DIR / "results.json"

ET = "America/New_York"

# --- window definition (abstract: -30 to +10 minutes around event onset) ---
PRE_MIN = 30          # bars before t0
POST_MIN = 10         # bars from t0 onward (t0 .. t0+9)
WINDOW = PRE_MIN + POST_MIN          # 40 bars
N_FEATURES = 5                       # per-bar features
INPUT_DIM = WINDOW * N_FEATURES      # 200

BASELINE_MIN = 60     # trailing bars used for normalisation / sigma (>= 2*PRE_MIN)
REACTION_K = 3.0      # |return| > k * sigma  -> market has reacted
FEATURE_CLIP = 10.0
WEIGHT_DECAY = 1e-3   # L2 regularization coefficient (Hagan Ch. 13)

TAIL_MIN = 90         # post-event bars captured for category-typing features
TAIL_N_FEATURES = 6   # summary statistics: cum_ret_30, cum_ret_90, mean_abs, persistence,
                      #                     max_excursion, ret_30_60

CATEGORIES = ["monetary", "geopolitical", "macro", "earnings"]

# --- data collection ---
BUDGET_USD = 70.0     # hard stop for cumulative Databento spend
QUIET_ABS_RET = 0.005     # |close-to-close| < 0.5% counts as a quiet day
N_QUIET_DAYS_FUT = 800    # quiet days fetched for ES/NQ futures
N_QUIET_DAYS_EQ = 150     # quiet days per equity symbol
NEG_PER_DAY = 15          # negative windows sampled per symbol-day
SHIFTS = (-3, -2, -1, 0, 1, 2, 3)  # positive-window augmentation offsets (7-fold)

EQUITY_SYMBOLS = {        # symbol -> dataset used for quiet-day negatives
    "TSLA": "XNAS.ITCH",
    "NVDA": "XNAS.ITCH",
    "META": "XNAS.ITCH",
    "AMZN": "XNAS.ITCH",
    "AAPL": "XNAS.ITCH",
    "MSFT": "XNAS.ITCH",
    "GOOGL": "XNAS.ITCH",
    "AMD":  "XNAS.ITCH",
    "UNH":  "DBEQ.BASIC",
    "NFLX": "XNAS.ITCH",
    "COIN": "XNAS.ITCH",
    "JPM":  "DBEQ.BASIC",
}
FUTURES = [("GLBX.MDP3", "ES.v.0"), ("GLBX.MDP3", "NQ.v.0")]

# minute-of-day ranges (ET, inclusive) excluded when sampling negatives:
# open/close auctions and the usual scheduled-release slots.
NEG_EXCLUDE_ET = [
    ("08:20", "08:45"),   # 8:30 releases (CPI/NFP/...)
    ("09:25", "09:45"),   # cash open
    ("09:55", "10:15"),   # 10:00 releases (ISM, confidence, ...)
    ("13:55", "15:15"),   # FOMC statement + press conference
    ("15:50", "16:10"),   # cash close
]

SEED = 20231991
