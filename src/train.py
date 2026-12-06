"""
train.py
STEPS 4 + 5 - Time-based split, train 4 models, tune them, compare them, save the best.

Models:
  1. Persistence baseline  - "tomorrow = today". No learning. Every model must beat this.
  2. Logistic Regression   - simple linear model (with feature scaling).
  3. Random Forest         - many decision trees trained on random samples (bagging).
  4. Gradient Boosting     - trees built one after another, each fixing the previous
                             one's mistakes (boosting). We use scikit-learn's
                             HistGradientBoostingClassifier (same idea as XGBoost).

Tuning: GridSearchCV with TimeSeriesSplit on the development period (2019-2022),
scored with macro-F1. The best model is chosen by its CROSS-VALIDATION score,
never by the test score (choosing by test score would be cheating).

Extra experiment: a RANDOM (shuffled) split, to show how data leakage inflates scores.

Run:  python src/train.py      (after prepare_data.py)
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (DEV_END, TEST_START, N_CV_SPLITS, RANDOM_STATE,
                    MODEL_DIR, MODEL_PATH, RESULTS_DIR)
from features import load_dataset, aqi_class


def time_split(X, y):
    """Split by date: everything up to DEV_END is development, the rest is test."""
    return X[:DEV_END], X[TEST_START:], y[:DEV_END], y[TEST_START:]


def scores(y_true, y_pred):
    """The metrics we report for every model."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        # recall of the most dangerous class: of all truly Very Unhealthy+ days,
        # how many did we catch?
        "recall_very_unhealthy": recall_score(y_true, y_pred, labels=[3], average="macro"),
    }


def model_grids():
    """Each model with the hyperparameter values we try."""
    return {
        "Logistic Regression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10]},           # C = 1/regularisation strength
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [200, 500],
             "max_depth": [5, 10, None],
             "min_samples_leaf": [1, 5]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"learning_rate": [0.03, 0.1],
             "max_depth": [3, 5],
             "max_iter": [100, 300],
             "l2_regularization": [0.0, 1.0]},
        ),
    }


def main():
    X, y = load_dataset()
    X_dev, X_test, y_dev, y_test = time_split(X, y)
    print(f"Development rows: {len(X_dev)} ({X_dev.index.min().date()} -> {X_dev.index.max().date()})")
    print(f"Test rows:        {len(X_test)} ({X_test.index.min().date()} -> {X_test.index.max().date()})")

    cv = TimeSeriesSplit(n_splits=N_CV_SPLITS)   # folds always train on past, validate on future
    rows, tuning_rows, fitted = [], [], {}

    # ---- 1. Persistence baseline: tomorrow's class = today's class ----
    y_pred = X_test["aqi_today"].apply(aqi_class).astype(int)
    rows.append({"model": "Persistence baseline", "cv_macro_f1": np.nan, **scores(y_test, y_pred)})

    # ---- 2-4. Tune and evaluate the ML models ----
    for name, (model, grid) in model_grids().items():
        search = GridSearchCV(model, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        search.fit(X_dev, y_dev)                         # refits best params on ALL dev data
        fitted[name] = search.best_estimator_
        y_pred = search.best_estimator_.predict(X_test)
        rows.append({"model": name, "cv_macro_f1": search.best_score_, **scores(y_test, y_pred)})
        print(f"{name:20s} best params {search.best_params_}  CV macro-F1 {search.best_score_:.3f}")

        for params, mean, std in zip(search.cv_results_["params"],
                                     search.cv_results_["mean_test_score"],
                                     search.cv_results_["std_test_score"]):
            tuning_rows.append({"model": name, "params": json.dumps(params),
                                "cv_macro_f1_mean": mean, "cv_macro_f1_std": std,
                                "chosen": params == search.best_params_})

    results = pd.DataFrame(rows).round(3)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(tuning_rows).round(4).to_csv(RESULTS_DIR / "tuning_results.csv", index=False)
    print("\n=== Test-set results (Jan-Nov 2023) ===")
    print(results.to_string(index=False))

    # ---- Choose the best model by CROSS-VALIDATION score (not test score) ----
    ml = results.dropna(subset=["cv_macro_f1"])
    best_name = ml.loc[ml["cv_macro_f1"].idxmax(), "model"]
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": fitted[best_name], "model_name": best_name,
                 "features": list(X.columns)}, MODEL_PATH)
    print(f"\nBest model by CV: {best_name} -> saved to {MODEL_PATH}")

    # ---- Leakage experiment: same best model, but a RANDOM shuffled split ----
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y, random_state=RANDOM_STATE)
    leaky = fitted[best_name].__class__(**fitted[best_name].get_params())
    leaky.fit(Xr_tr, yr_tr)
    random_f1 = f1_score(yr_te, leaky.predict(Xr_te), average="macro")
    time_f1 = results.loc[results["model"] == best_name, "macro_f1"].item()
    leak = pd.DataFrame([
        {"split": "Random 80/20 (shuffled, leaky)", "macro_f1": round(random_f1, 3)},
        {"split": "Time-based (train <=2022, test 2023)", "macro_f1": round(time_f1, 3)},
    ])
    leak.to_csv(RESULTS_DIR / "leakage_experiment.csv", index=False)
    print("\n=== Leakage experiment ===")
    print(leak.to_string(index=False))


if __name__ == "__main__":
    main()
