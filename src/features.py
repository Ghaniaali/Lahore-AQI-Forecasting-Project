"""
features.py
STEP 3 - Turn the clean daily data into model inputs (X) and the target (y).

Target: TOMORROW's AQI category (4 classes, see config.CLASS_NAMES).
Features: only information available TODAY (today's AQI, past AQI, today's weather,
season). Nothing from the future is used, so there is no leakage.

The same build_features() function is used by training AND by the Streamlit app,
so the app computes features exactly the way the model was trained.
"""
import numpy as np
import pandas as pd

from config import CLEAN_CSV

WEATHER_COLS = [
    "avg_temp_c", "min_temp_c", "avg_dew_point_c", "avg_humidity_percent",
    "avg_wind_speed_kmh", "max_wind_speed_kmh", "avg_pressure_in",
]


def aqi_class(value):
    """Map an AQI number to one of 4 classes (US EPA bands, top bands merged)."""
    if pd.isna(value):
        return np.nan
    if value <= 100:
        return 0    # Good / Moderate
    if value <= 150:
        return 1    # Unhealthy for Sensitive Groups
    if value <= 200:
        return 2    # Unhealthy
    return 3        # Very Unhealthy / Hazardous


def build_features(df):
    """Build the feature table from a date-indexed DataFrame that has an 'aqi' column
    and the weather columns. Each row uses only that day and earlier days."""
    out = pd.DataFrame(index=df.index)

    # --- AQI history (pollution is "sticky": today's level is the best single clue) ---
    out["aqi_today"] = df["aqi"]
    for k in [1, 2, 3, 7]:
        out[f"aqi_lag{k}"] = df["aqi"].shift(k)                # AQI k days ago
    out["aqi_roll3_mean"] = df["aqi"].rolling(3).mean()         # average of last 3 days
    out["aqi_roll7_mean"] = df["aqi"].rolling(7).mean()         # average of last 7 days
    out["aqi_roll7_std"] = df["aqi"].rolling(7).std()           # how unstable the week was
    out["aqi_change_1d"] = df["aqi"] - df["aqi"].shift(1)       # rising or falling?

    # --- Today's weather ---
    for col in WEATHER_COLS:
        out[col] = df[col]
    # small difference between max & min temperature -> calm, foggy days (inversion)
    out["temp_range_c"] = df["max_temp_c"] - df["min_temp_c"]
    out["wind_lag1"] = df["avg_wind_speed_kmh"].shift(1)

    # --- Season (cyclical encoding so Dec 31 and Jan 1 are close together) ---
    doy = df.index.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["is_smog_season"] = df.index.month.isin([10, 11, 12, 1]).astype(int)
    return out


def make_dataset(df):
    """Return X (features) and y (tomorrow's class). Rows touching a missing day
    (in features or target) are dropped, so no invented values are used."""
    X = build_features(df)
    y = df["aqi"].shift(-1).apply(aqi_class).rename("target")   # shift(-1) = tomorrow
    data = pd.concat([X, y], axis=1).dropna()
    return data.drop(columns="target"), data["target"].astype(int)


def load_dataset():
    """Load the clean CSV and return X, y."""
    df = pd.read_csv(CLEAN_CSV, index_col="date", parse_dates=True)
    return make_dataset(df)


if __name__ == "__main__":
    X, y = load_dataset()
    print("Feature table:", X.shape)
    print("Features:", list(X.columns))
    print("Class counts:\n", y.value_counts().sort_index())
