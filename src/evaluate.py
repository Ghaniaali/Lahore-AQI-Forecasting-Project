"""
evaluate.py
STEP 6 - Detailed evaluation of the saved best model on the 2023 test set.

Produces:
  results/classification_report.txt    precision / recall / F1 per class
  results/error_analysis.csv           every wrong prediction with its date
  results/error_summary.txt            off-by-one vs bigger errors, errors per month
  results/feature_importance.csv       permutation importance
  results/test_predictions.csv         actual vs predicted (used by the demo app)
  figures/fig7_model_comparison.png
  figures/fig8_confusion_matrices.png  best model vs persistence baseline
  figures/fig9_feature_importance.png
  figures/fig10_pred_vs_actual.png

Run:  python src/evaluate.py      (after train.py)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from config import (MODEL_PATH, RESULTS_DIR, FIG_DIR, CLASS_NAMES, SHORT_NAMES,
                    DEV_END, TEST_START, RANDOM_STATE)
from features import load_dataset, aqi_class

sns.set_theme(style="whitegrid")


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def main():
    bundle = joblib.load(MODEL_PATH)
    model, name = bundle["model"], bundle["model_name"]
    X, y = load_dataset()
    X_test, y_test = X[TEST_START:], y[TEST_START:]

    y_pred = model.predict(X_test)
    y_persist = X_test["aqi_today"].apply(aqi_class).astype(int).values

    # ---- 1. Classification report ----
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=3)
    (RESULTS_DIR / "classification_report.txt").write_text(f"Model: {name}\n\n{report}")
    print(f"Model: {name}\n{report}")

    # ---- 2. Model comparison chart ----
    comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    comp.set_index("model")[["macro_f1", "recall_very_unhealthy"]].plot(kind="bar", ax=ax)
    ax.set(title="Fig 7. Test results (2023) - all models", ylabel="Score", xlabel="", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=15)
    ax.legend(["Macro-F1", "Recall: Very Unhealthy+"])
    save(fig, "fig7_model_comparison.png")

    # ---- 3. Confusion matrices: best model vs persistence ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, pred, title in [(axes[0], y_pred, name), (axes[1], y_persist, "Persistence baseline")]:
        ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=[0, 1, 2, 3]),
                               display_labels=SHORT_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(title)
        ax.grid(False)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.suptitle("Fig 8. Confusion matrices on the 2023 test set")
    save(fig, "fig8_confusion_matrices.png")

    # ---- 4. Error analysis ----
    test_df = pd.DataFrame({"actual": y_test.values, "predicted": y_pred,
                            "persistence": y_persist,
                            "aqi_today": X_test["aqi_today"].values}, index=X_test.index)
    test_df["actual_name"] = test_df["actual"].map(dict(enumerate(SHORT_NAMES)))
    test_df["predicted_name"] = test_df["predicted"].map(dict(enumerate(SHORT_NAMES)))
    test_df["error_size"] = (test_df["predicted"] - test_df["actual"]).abs()
    test_df.to_csv(RESULTS_DIR / "test_predictions.csv", index_label="date")

    errors = test_df[test_df["error_size"] > 0]
    errors.to_csv(RESULTS_DIR / "error_analysis.csv", index_label="date")
    per_month = errors.groupby(errors.index.month).size()
    total_per_month = test_df.groupby(test_df.index.month).size()
    summary = [
        f"Model: {name}",
        f"Test days: {len(test_df)}, wrong: {len(errors)} ({len(errors)/len(test_df):.1%})",
        f"Off by exactly 1 class (neighbouring category): {(errors.error_size == 1).sum()}",
        f"Off by 2+ classes (serious): {(errors.error_size >= 2).sum()}",
        f"Under-predictions (said cleaner than reality): {(errors.predicted < errors.actual).sum()}",
        f"Over-predictions (said dirtier than reality): {(errors.predicted > errors.actual).sum()}",
        "",
        "Error rate per month (month: wrong / total):",
    ] + [f"  {m:2d}: {per_month.get(m, 0)} / {total_per_month[m]}  "
         f"({per_month.get(m, 0)/total_per_month[m]:.0%})" for m in total_per_month.index]
    (RESULTS_DIR / "error_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))

    # ---- 5. Permutation importance: how much does macro-F1 drop if we shuffle a feature? ----
    imp = permutation_importance(model, X_test, y_test, scoring="f1_macro",
                                 n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
    fi = (pd.DataFrame({"feature": X_test.columns, "importance": imp.importances_mean,
                        "std": imp.importances_std})
          .sort_values("importance", ascending=False))
    fi.round(4).to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    top = fi.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#42a5f5")
    ax.set(title=f"Fig 9. Permutation importance ({name}, test set)",
           xlabel="Drop in macro-F1 when feature is shuffled")
    save(fig, "fig9_feature_importance.png")
    print("\nTop features:\n", fi.head(8).round(4).to_string(index=False))

    # ---- 6. Predicted vs actual over time ----
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.step(test_df.index, test_df["actual"], where="mid", label="Actual", lw=1.5)
    ax.step(test_df.index, test_df["predicted"], where="mid", label="Predicted", lw=1, alpha=0.8)
    ax.set_yticks([0, 1, 2, 3], SHORT_NAMES)
    ax.set(title=f"Fig 10. Tomorrow's AQI category: actual vs predicted ({name}, 2023)")
    ax.legend()
    save(fig, "fig10_pred_vs_actual.png")


if __name__ == "__main__":
    main()
