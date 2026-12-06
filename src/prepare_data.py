"""
prepare_data.py
STEP 1 - Clean the raw Lahore AQI + weather data.

What it does:
  1. Reads the raw CSV and parses dates (format DD-MM-YY).
  2. Replaces physically impossible weather readings (sensor errors) with NaN.
  3. Converts imperial units to metric (F -> C, mph -> km/h).
  4. Fills small weather gaps (<= 3 days) by linear interpolation.
  5. Fills ONLY short AQI gaps (whole gap <= 3 days). Longer gaps stay empty,
     because filling them would mean inventing data.
  6. Saves the clean file to data/processed/lahore_clean.csv and prints a summary.

Run:  python src/prepare_data.py
"""
import numpy as np
import pandas as pd

from config import RAW_CSV, CLEAN_CSV, RESULTS_DIR

MAX_GAP_DAYS = 3   # largest gap we are willing to interpolate


def load_raw(path=RAW_CSV):
    """Read the raw CSV, parse the date column and sort by date."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%y")
    df = df.sort_values("date").set_index("date")
    df = df.rename(columns={"aqi_pm2.5": "aqi"})
    return df


def remove_sensor_errors(df):
    """Set impossible values to NaN and return how many were removed per column.
    Limits are generous: Lahore has never had 125 F (51.7 C) or 60+ mph average-day gusts
    in this data except obvious glitches (e.g. 196 F, 242 mph, pressure = 0)."""
    rules = {
        "max_temp_f": (20, 125),
        "avg_temp_f": (20, 125),
        "min_temp_f": (10, 125),
        "max_dew_point_f": (-10, 95),
        "avg_dew_point_f": (-10, 95),
        "min_dew_point_f": (-20, 95),
        "max_wind_speed_mph": (0, 60),
        "avg_wind_speed_mph": (0, 60),
        "min_wind_speed_mph": (0, 60),
        "max_pressure_in": (27, 31),
        "avg_pressure_in": (27, 31),
        "min_pressure_in": (27, 31),
        "aqi": (0, 999),   # AQI can go slightly above 500 in extreme smog (max here is 503)
    }
    removed = {}
    for col, (lo, hi) in rules.items():
        bad = (df[col] < lo) | (df[col] > hi)
        removed[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    return df, removed


def to_metric(df):
    """Convert Fahrenheit -> Celsius and mph -> km/h. Pressure stays in inches (inHg)."""
    for col in [c for c in df.columns if c.endswith("_f")]:
        df[col[:-2] + "_c"] = (df[col] - 32) * 5 / 9
    for col in [c for c in df.columns if c.endswith("_mph")]:
        df[col[:-4] + "_kmh"] = df[col] * 1.609
    df = df.drop(columns=[c for c in df.columns if c.endswith(("_f", "_mph"))])
    return df


def gap_lengths(series):
    """For every NaN value, return the total length of the NaN run it belongs to
    (0 for non-missing values). Used to decide which gaps are short enough to fill."""
    is_nan = series.isna()
    run_id = (is_nan != is_nan.shift()).cumsum()          # new id each time NaN/non-NaN switches
    run_len = is_nan.groupby(run_id).transform("sum")    # length of each NaN run
    return run_len.where(is_nan, 0)


def fill_short_gaps(series, max_gap=MAX_GAP_DAYS):
    """Linearly interpolate only NaN runs whose whole length is <= max_gap."""
    filled = series.interpolate(limit_area="inside")
    short = gap_lengths(series).between(1, max_gap)
    return series.where(~short, filled), short


def main():
    df = load_raw()
    n_days = len(df)
    aqi_missing_raw = int(df["aqi"].isna().sum())

    df, removed = remove_sensor_errors(df)
    df = to_metric(df)

    # weather: fill short gaps
    weather_cols = [c for c in df.columns if c != "aqi"]
    for col in weather_cols:
        df[col], _ = fill_short_gaps(df[col])

    # AQI: fill short gaps only, remember which days were filled
    df["aqi"], filled_mask = fill_short_gaps(df["aqi"])
    df["aqi_interpolated"] = filled_mask.astype(int)

    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV)

    # ---------- summary (numbers for the report) ----------
    lines = [
        f"Date range: {df.index.min().date()} to {df.index.max().date()} ({n_days} days)",
        f"AQI missing in raw data: {aqi_missing_raw} days ({aqi_missing_raw / n_days:.1%})",
        f"AQI days filled by interpolation (gaps <= {MAX_GAP_DAYS} days): {int(filled_mask.sum())}",
        f"AQI days still missing (long gaps, left empty): {int(df['aqi'].isna().sum())}",
        f"Longest AQI gap: {int(gap_lengths(load_raw()['aqi']).max())} days",
        "Sensor-error values set to NaN per column: "
        + ", ".join(f"{k}={v}" for k, v in removed.items() if v > 0),
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "data_cleaning_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved clean data -> {CLEAN_CSV}")


if __name__ == "__main__":
    main()
