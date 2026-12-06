"""
config.py
Shared settings used by every script: file paths, split dates, class names.
Keeping them in one place means we change a value once and every script uses it.
"""
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent      # project root folder
RAW_CSV = ROOT / "data" / "raw" / "lahore_aqi_2019_to_2023.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "lahore_clean.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.pkl"

# ---------- Time-based split (no shuffling!) ----------
# Development set: Jun 2019 -> Dec 2022 (4 smog seasons). Used for training + tuning.
#   Tuning uses TimeSeriesSplit cross-validation INSIDE this period
#   (a single Jul-Dec 2022 validation set would only have ~80 usable days because of
#    missing AQI data, which is too small to choose hyperparameters reliably).
# Test set: Jan 2023 -> Nov 2023. Never touched until the final evaluation.
DEV_END = "2022-12-31"
TEST_START = "2023-01-01"
N_CV_SPLITS = 4              # number of time-ordered folds for tuning

# ---------- Target classes (based on US EPA AQI bands) ----------
CLASS_NAMES = [
    "Good/Moderate (0-100)",
    "Unhealthy for Sensitive (101-150)",
    "Unhealthy (151-200)",
    "Very Unhealthy/Hazardous (201+)",
]
SHORT_NAMES = ["Good/Mod", "USG", "Unhealthy", "V.Unhealthy+"]

RANDOM_STATE = 42            # fixed seed so results are reproducible
