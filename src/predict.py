"""
predict.py
Prediction helpers used by the Streamlit app (app.py).
Kept separate from the UI so the logic can be tested without Streamlit.

The key idea: the app builds features with the SAME build_features() function used in
training, so a prediction in the app is computed exactly like a prediction in testing.
"""
import joblib
import numpy as np
import pandas as pd

from config import MODEL_PATH
from features import build_features

ADVICE = [
    "Air is acceptable. Normal outdoor activity is fine.",
    "Sensitive groups (asthma, heart patients, children, elderly) should limit long outdoor activity.",
    "Everyone should reduce outdoor activity. Sensitive groups should stay indoors; consider a mask.",
    "Health alert: avoid outdoor activity, keep windows closed, wear an N95 mask if you must go out.",
]
COLORS = ["#4caf50", "#ff9800", "#f44336", "#7b1fa2"]


def load_bundle(path=MODEL_PATH):
    """Load {'model', 'model_name', 'features'}. Raises FileNotFoundError if not trained yet."""
    return joblib.load(path)


def validate_inputs(aqi_history, weather, wind_yesterday):
    """Return a list of human-readable problems with the inputs (empty list = all good).
    aqi_history: 8 AQI values, oldest first (7 days ago ... today)."""
    errors = []
    if any(v is None for v in aqi_history) or len(aqi_history) != 8:
        errors.append("Please enter AQI for today and each of the previous 7 days.")
    elif any(not (0 <= v <= 600) for v in aqi_history):
        errors.append("AQI values must be between 0 and 600.")

    if any(v is None for v in weather.values()) or wind_yesterday is None:
        errors.append("Please fill in all weather fields.")
        return errors

    ranges = {"avg_temp_c": (-10, 55), "min_temp_c": (-15, 50), "max_temp_c": (-5, 55),
              "avg_dew_point_c": (-25, 35), "avg_humidity_percent": (0, 100),
              "avg_wind_speed_kmh": (0, 100), "max_wind_speed_kmh": (0, 150),
              "avg_pressure_in": (27, 31)}
    for key, (lo, hi) in ranges.items():
        if not (lo <= weather[key] <= hi):
            errors.append(f"{key} = {weather[key]} is outside the realistic range {lo} to {hi}.")
    if not (weather["min_temp_c"] <= weather["avg_temp_c"] <= weather["max_temp_c"]):
        errors.append("Temperatures must satisfy: min <= average <= max.")
    if weather["max_wind_speed_kmh"] < weather["avg_wind_speed_kmh"]:
        errors.append("Max wind speed cannot be lower than average wind speed.")
    if not (0 <= wind_yesterday <= 100):
        errors.append("Yesterday's wind speed must be between 0 and 100 km/h.")
    return errors


def make_feature_row(date, aqi_history, weather, wind_yesterday, feature_order):
    """Build ONE feature row for `date` from user inputs, using build_features()."""
    dates = pd.date_range(end=pd.Timestamp(date), periods=8, freq="D")
    df = pd.DataFrame(index=dates)
    df["aqi"] = [float(v) for v in aqi_history]
    for key, value in weather.items():
        df[key] = np.nan
        df.loc[dates[-1], key] = value                       # today's weather
    df.loc[dates[-2], "avg_wind_speed_kmh"] = wind_yesterday  # needed for wind_lag1
    row = build_features(df).iloc[[-1]]
    return row[feature_order]


def predict(bundle, row):
    """Return (predicted class, list of 4 probabilities)."""
    model = bundle["model"]
    probs = model.predict_proba(row)[0]
    full = np.zeros(4)
    full[model.classes_] = probs
    return int(np.argmax(full)), full.tolist()
