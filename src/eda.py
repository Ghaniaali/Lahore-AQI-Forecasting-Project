"""
eda.py
STEP 2 - Exploratory Data Analysis. Saves 6 figures to figures/ for the report and slides.

Run:  python src/eda.py      (after prepare_data.py)
"""
import matplotlib
matplotlib.use("Agg")            # save figures without opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import CLEAN_CSV, RAW_CSV, FIG_DIR, SHORT_NAMES
from features import aqi_class

sns.set_theme(style="whitegrid")
BAND_COLORS = ["#4caf50", "#ff9800", "#f44336", "#7b1fa2"]


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def main():
    df = pd.read_csv(CLEAN_CSV, index_col="date", parse_dates=True)
    raw = pd.read_csv(RAW_CSV)
    raw["date"] = pd.to_datetime(raw["date"], format="%d-%m-%y")

    # 1. Daily AQI over time, with category bands (gaps show as breaks in the line)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for (lo, hi), c in zip([(0, 100), (100, 150), (150, 200), (200, 520)], BAND_COLORS):
        ax.axhspan(lo, hi, color=c, alpha=0.08)
    ax.plot(df.index, df["aqi"], lw=0.8, color="#333")
    ax.set(title="Fig 1. Daily PM2.5 AQI in Lahore (Jun 2019 - Nov 2023)", ylabel="US AQI (PM2.5)")
    save(fig, "fig1_daily_aqi.png")

    # 2. Seasonality: AQI distribution by month
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.boxplot(x=df.index.month, y=df["aqi"], ax=ax, color="#90caf9")
    ax.set(title="Fig 2. AQI by month - winter smog season (Oct-Jan)", xlabel="Month", ylabel="AQI")
    save(fig, "fig2_monthly_aqi.png")

    # 3. Correlation between AQI and weather
    cols = ["aqi", "avg_temp_c", "min_temp_c", "avg_dew_point_c", "avg_humidity_percent",
            "avg_wind_speed_kmh", "avg_pressure_in"]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Fig 3. Correlation between AQI and weather")
    save(fig, "fig3_correlation.png")

    # 4. AQI vs wind speed (low wind -> pollution stays trapped)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(x=df["avg_wind_speed_kmh"], y=df["aqi"], s=12, alpha=0.5, ax=ax)
    ax.set(title="Fig 4. AQI vs average wind speed", xlabel="Avg wind speed (km/h)", ylabel="AQI")
    save(fig, "fig4_aqi_vs_wind.png")

    # 5. Missing AQI days per year (raw data)
    miss = raw.groupby(raw["date"].dt.year)["aqi_pm2.5"].apply(lambda s: s.isna().sum())
    fig, ax = plt.subplots(figsize=(7, 4))
    miss.plot(kind="bar", ax=ax, color="#ef5350")
    ax.set(title="Fig 5. Days with missing AQI per year (raw data)", xlabel="Year", ylabel="Missing days")
    save(fig, "fig5_missing_per_year.png")

    # 6. Class distribution of the target
    counts = df["aqi"].dropna().apply(aqi_class).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(SHORT_NAMES, counts.values, color=BAND_COLORS)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha="center")
    ax.set(title="Fig 6. Days per AQI category", ylabel="Days")
    save(fig, "fig6_class_distribution.png")

    # Numbers worth quoting in the report
    monthly = df.groupby(df.index.month)["aqi"].mean().round(0)
    print("\nMean AQI by month:\n", monthly.to_string())
    print("\nCorrelation with AQI:\n", df[cols].corr()["aqi"].round(2).to_string())


if __name__ == "__main__":
    main()
