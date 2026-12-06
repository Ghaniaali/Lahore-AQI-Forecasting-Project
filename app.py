"""
app.py
STEP 7 - Streamlit demo: predict tomorrow's AQI category for Lahore.

Run:  streamlit run app.py      (after train.py and evaluate.py)
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from config import CLASS_NAMES, CLEAN_CSV, FIG_DIR, RESULTS_DIR, TEST_START   # noqa: E402
from features import aqi_class, load_dataset                                  # noqa: E402
from predict import (ADVICE, COLORS, load_bundle, make_feature_row,           # noqa: E402
                     predict, validate_inputs)

st.set_page_config(page_title="Lahore AQI Forecast", page_icon="🌫️", layout="wide")
st.title("🌫️ Lahore Air Quality Forecast")
st.caption("Predicts TOMORROW's PM2.5 AQI category from today's air quality and weather. "
           "Educational project - always follow official air-quality alerts.")

# ---------- Load the trained model (edge case: model not trained yet) ----------
try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("No trained model found. Run `python src/prepare_data.py` and "
             "`python src/train.py` first, then restart the app.")
    st.stop()

tab_predict, tab_results = st.tabs(["Predict tomorrow", "Test results (2023)"])

# ===================================================================
# TAB 1 - Prediction
# ===================================================================
with tab_predict:
    clean = pd.read_csv(CLEAN_CSV, index_col="date", parse_dates=True)

    # Optional: fill all inputs from a real day in the test period (great for the live demo)
    # only days whose full 8-day history and weather exist (same rows the model was tested on)
    test_days = load_dataset()[0][TEST_START:].index
    choice = st.selectbox("Fill inputs from a real 2023 day (optional)",
                          ["Enter my own values"] + [d.strftime("%Y-%m-%d") for d in test_days])

    if choice == "Enter my own values":
        day = pd.Timestamp("2023-11-15")
        hist = [250.0, 260.0, 240.0, 270.0, 280.0, 300.0, 290.0, 310.0]
        w = {"avg_temp_c": 18.0, "min_temp_c": 12.0, "max_temp_c": 25.0, "avg_dew_point_c": 11.0,
             "avg_humidity_percent": 65.0, "avg_wind_speed_kmh": 5.0,
             "max_wind_speed_kmh": 11.0, "avg_pressure_in": 29.4}
        wind_y = 6.0
    else:
        day = pd.Timestamp(choice)
        window = clean.loc[day - pd.Timedelta(days=7): day]
        hist = window["aqi"].round(0).tolist()
        today = clean.loc[day]
        w = {k: round(float(today[k]), 1) for k in
             ["avg_temp_c", "min_temp_c", "max_temp_c", "avg_dew_point_c",
              "avg_humidity_percent", "avg_wind_speed_kmh", "max_wind_speed_kmh",
              "avg_pressure_in"]}
        wind_y = round(float(clean.loc[day - pd.Timedelta(days=1), "avg_wind_speed_kmh"]), 1)

    k = choice   # widget keys depend on the choice so values reset when it changes
    date = st.date_input("Today's date", value=day, key=f"date{k}")

    st.subheader("AQI for the last 8 days")
    cols = st.columns(8)
    labels = [f"{i} days ago" for i in range(7, 0, -1)] + ["Today"]
    aqi_history = [c.number_input(lbl, value=hist[i] if i < len(hist) else None,
                                  step=1.0, key=f"aqi{i}{k}")
                   for i, (c, lbl) in enumerate(zip(cols, labels))]

    st.subheader("Today's weather")
    c1, c2, c3, c4 = st.columns(4)
    weather = {
        "avg_temp_c": c1.number_input("Avg temp (°C)", value=w["avg_temp_c"], key=f"t{k}"),
        "min_temp_c": c1.number_input("Min temp (°C)", value=w["min_temp_c"], key=f"tmin{k}"),
        "max_temp_c": c1.number_input("Max temp (°C)", value=w["max_temp_c"], key=f"tmax{k}"),
        "avg_dew_point_c": c2.number_input("Avg dew point (°C)", value=w["avg_dew_point_c"], key=f"dp{k}"),
        "avg_humidity_percent": c2.number_input("Avg humidity (%)", value=w["avg_humidity_percent"], key=f"h{k}"),
        "avg_wind_speed_kmh": c3.number_input("Avg wind (km/h)", value=w["avg_wind_speed_kmh"], key=f"w{k}"),
        "max_wind_speed_kmh": c3.number_input("Max wind (km/h)", value=w["max_wind_speed_kmh"], key=f"wmax{k}"),
        "avg_pressure_in": c4.number_input("Avg pressure (inHg)", value=w["avg_pressure_in"],
                                           step=0.1, format="%.2f", key=f"p{k}"),
    }
    wind_yesterday = c4.number_input("Yesterday's avg wind (km/h)", value=wind_y, key=f"wy{k}")

    if st.button("Predict tomorrow's air quality", type="primary"):
        problems = validate_inputs(aqi_history, weather, wind_yesterday)
        if problems:                      # edge case: invalid or missing inputs
            for p in problems:
                st.error(p)
        else:
            row = make_feature_row(date, aqi_history, weather, wind_yesterday, bundle["features"])
            cls, probs = predict(bundle, row)
            st.markdown(
                f"<div style='padding:16px;border-radius:10px;background:{COLORS[cls]};color:white'>"
                f"<h3 style='margin:0'>Tomorrow: {CLASS_NAMES[cls]}</h3>"
                f"<p style='margin:6px 0 0'>{ADVICE[cls]}</p></div>", unsafe_allow_html=True)
            st.write(f"Confidence: **{max(probs):.0%}**  ·  Model: {bundle['model_name']}")
            st.bar_chart(pd.DataFrame({"probability": probs}, index=CLASS_NAMES))

            if choice != "Enter my own values":   # show the real answer for a real day
                nxt = day + pd.Timedelta(days=1)
                if nxt in clean.index and pd.notna(clean.loc[nxt, "aqi"]):
                    real = int(aqi_class(clean.loc[nxt, "aqi"]))
                    ok = "✅ correct" if real == cls else "❌ wrong"
                    st.info(f"Actual AQI on {nxt.date()}: {clean.loc[nxt, 'aqi']:.0f} "
                            f"→ {CLASS_NAMES[real]} ({ok})")

# ===================================================================
# TAB 2 - Results on the 2023 test set
# ===================================================================
with tab_results:
    comp_path = RESULTS_DIR / "model_comparison.csv"
    if not comp_path.exists():
        st.warning("Run `python src/train.py` and `python src/evaluate.py` to see results.")
    else:
        st.subheader("Model comparison (test set: Jan-Nov 2023)")
        st.dataframe(pd.read_csv(comp_path), hide_index=True)
        for fig in ["fig8_confusion_matrices.png", "fig10_pred_vs_actual.png",
                    "fig9_feature_importance.png"]:
            if (FIG_DIR / fig).exists():
                st.image(str(FIG_DIR / fig))
