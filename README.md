# Lahore AQI Forecast 🌫️

**Predicting tomorrow's air-quality category in Lahore from today's pollution and weather.**
Artificial Intelligence – Group Project, The University of Lahore (Fall 2026)

| Member | Roll No. | Main contribution |
|---|---|---|
| Ghania Ali | 70149202 | Data cleaning, feature engineering, EDA, analysis notebook, README |
| Syed Hassan Irtaza | 70145652 | Model training & tuning, evaluation, Streamlit demo |

---

## 1. Problem
Lahore is one of the most polluted cities in the world, especially in the winter smog season (October–January).
We ask: **given today's AQI and weather, can we predict which AQI category tomorrow will fall into?**
An early warning lets schools, outdoor workers and people with asthma plan ahead.

Target classes (US EPA AQI bands, top bands merged so each class has enough days):

| Class | AQI range | Meaning |
|---|---|---|
| 0 | 0 – 100 | Good / Moderate |
| 1 | 101 – 150 | Unhealthy for Sensitive Groups |
| 2 | 151 – 200 | Unhealthy |
| 3 | 201+ | Very Unhealthy / Hazardous |

## 2. Dataset
- **File:** `data/raw/lahore_aqi_2019_to_2023.csv` – daily PM2.5 AQI + weather for Lahore, 1 Jun 2019 – 30 Nov 2023 (1,644 days).
- **Source:** Kaggle – `https://www.kaggle.com/datasets/shabbirchinioti/lahore-air-quality-index?resource=download` (accessed 5 Dec 2026). 
- `lahore_other_2019_to_2023.csv` (yearly population and vehicles) is included from the same download but **not used** as a feature (only 5 rows).

Data issues we found and handled (`src/prepare_data.py`):
- 221 days (13.4%) of AQI missing; longest gap 47 days. Gaps of ≤3 days were interpolated (27 days); longer gaps were **left empty** and those days dropped.
- Sensor errors set to missing, e.g. 127 days with minimum pressure = 0, 53 days with minimum temperature = 0 °F, wind gusts up to 242 mph.
- Imperial units converted to metric (°F → °C, mph → km/h).

## 3. Method
1. **Features** (`src/features.py`) – only information available *today*: today's AQI, AQI 1/2/3/7 days ago, 3- and 7-day rolling averages, 7-day standard deviation, 1-day change, today's weather (temperature, dew point, humidity, wind, pressure), daily temperature range, yesterday's wind, and season (day-of-year as sin/cos, smog-season flag). 21 features, 1,333 usable days.
2. **Time-based split** – Development: Jun 2019 – Dec 2022 (1,039 days). Test: Jan – Nov 2023 (294 days). No shuffling.
3. **Models** (`src/train.py`) – Persistence baseline (tomorrow = today), Logistic Regression, Random Forest, Gradient Boosting (scikit-learn `HistGradientBoostingClassifier`). All ML models use balanced class weights.
4. **Tuning** – `GridSearchCV` with `TimeSeriesSplit` (4 folds) on the development period, scored by macro-F1. The final model is chosen by **cross-validation** score, not test score.

## 4. Results (test set: Jan – Nov 2023)

| Model | CV macro-F1 | Accuracy | **Macro-F1** | Recall (Very Unhealthy+) |
|---|---|---|---|---|
| Persistence baseline | – | 0.609 | 0.574 | 0.812 |
| Logistic Regression | 0.541 | 0.605 | **0.600** | **0.884** |
| Random Forest (chosen by CV) | **0.568** | 0.592 | 0.582 | 0.812 |
| Gradient Boosting | 0.515 | 0.585 | 0.575 | 0.826 |

Key findings:
- Air quality is very **persistent** day to day, so the "tomorrow = today" baseline is hard to beat. The ML models improve macro-F1 only slightly (best +0.026).
- 116 of the Random Forest's 120 mistakes are off by **one** neighbouring category; only 4 are off by two or more (the baseline has 7).
- **Leakage check:** a random shuffled split gives macro-F1 0.652 vs 0.582 with the honest time split – shuffling leaks future days into training and inflates the score.
- Most important features (permutation importance): today's AQI, 7-day average AQI, wind speed.

All numbers are saved in `results/`, all figures in `figures/`.

## 5. How to run
Requires Python 3.10+.

```bash
git clone https://github.com/Ghaniaali/Lahore-AQI-Forecasting-Project.git
cd Lahore-AQI-Forecasting-Project
pip install -r requirements.txt

python run_all.py          # clean -> EDA -> train -> evaluate (about 1-2 minutes)
streamlit run app.py       # opens the demo in your browser
```
**Notebook:** `notebooks/lahore_aqi_analysis.ipynb` walks through every step with explanations and all outputs (open it in Jupyter, VS Code, or directly on GitHub).

Or run the steps one by one:
```bash
python src/prepare_data.py   # clean data      -> data/processed/lahore_clean.csv
python src/eda.py            # EDA figures     -> figures/fig1-6
python src/train.py          # train + tune    -> models/best_model.pkl, results/*.csv
python src/evaluate.py       # evaluation      -> results/*.txt, figures/fig7-10
```

## 6. Project structure
```
Lahore-AQI-Forecasting-Project/
├── app.py                  Streamlit demo
├── run_all.py              runs the whole pipeline
├── requirements.txt
├── notebooks/
│   └── lahore_aqi_analysis.ipynb   full walkthrough with outputs
├── data/raw/               original dataset (never edited)
├── data/processed/         cleaned data (generated)
├── src/
│   ├── config.py           paths, split dates, class names
│   ├── prepare_data.py     cleaning
│   ├── features.py         target + feature engineering
│   ├── eda.py              exploratory figures
│   ├── train.py            training, tuning, comparison, leakage experiment
│   ├── evaluate.py         detailed evaluation of the best model
│   └── predict.py          prediction + input validation used by the app
├── models/                 saved model (generated)
├── results/                metrics tables and text summaries
└── figures/                all plots
```

## 7. Limitations
- One monitoring station represents the whole city; the dataset ends in Nov 2023.
- 13% of AQI days are missing, mostly in 2021–2022.
- No wind direction, rainfall, or crop-burning (fire) data in the dataset.
- Predicts one day ahead only. The model is advisory and must not replace official alerts.

## 8. AI-use disclosure
As allowed by the course policy, an AI assistant (Claude, by Anthropic) was used to help write and debug parts of the code.
All code has been reviewed, run and is understood by both group members. The report was written by the group without AI tools.

## 9. References/libraries
- Dataset: Kaggle https://www.kaggle.com/datasets/shabbirchinioti/lahore-air-quality-index?resource=download
- US EPA, *AQI Basics* – AQI category definitions (airnow.gov)
- scikit-learn (Pedregosa et al., 2011), pandas, NumPy, Matplotlib, seaborn, joblib, Streamlit, Jupyter
