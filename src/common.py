"""
Shared definitions for the models of section 3: data, attribute sets,
cross-validation, metrics and cost matrix. Every model script imports this
file, so all the models are evaluated in the same way and with the same folds.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # only save the figures to files, without opening windows
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, make_scorer
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "cardio_clean_numeric.csv"

# Attribute sets
FEATURE_SETS = {
    "complete": ["gender", "ap_hi", "ap_lo", "cholesterol", "gluc",
                 "smoke", "alco", "active", "age_years", "bmi"],
    "minimal": ["ap_hi", "age_years", "cholesterol", "bmi"],
}

# Cost matrix: a false negative costs 5, a false positive costs 1
COST_FN = 5
COST_FP = 1

# 10-fold stratified cross-validation (same folds for every model)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)


def load_data(feature_set):
    data = pd.read_csv(DATA_FILE, sep=";")
    X = data[FEATURE_SETS[feature_set]]
    y = data["cardio"]
    return X, y


def cost_per_patient(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y_true)


def _cell(i, j):
    """Number of patients of true class i predicted as class j in one fold."""
    return lambda y_true, y_pred: confusion_matrix(y_true, y_pred, labels=[0, 1])[i, j]


METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "cost"]

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "cost": make_scorer(cost_per_patient),
    # cells of the confusion matrix, added over the 10 folds
    "tn": make_scorer(_cell(0, 0)),
    "fp": make_scorer(_cell(0, 1)),
    "fn": make_scorer(_cell(1, 0)),
    "tp": make_scorer(_cell(1, 1)),
}


def models_folder(model):
    """Folder for the figures that interpret a model: models/<model>/"""
    folder = ROOT / "models" / model
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_results(results, title, model, feature_set, objective):
    """
    Save the cross-validation results in model_evaluation/<objective>/<model>/:
      * a table (PNG) with the mean and standard deviation of each metric,
      * a CSV with the value of each fold (needed later for the T-test),
      * the confusion matrix (PNG), adding the predictions of the 10 folds.
    objective is "accuracy" or "cost".
    """
    folder = ROOT / "model_evaluation" / objective / model
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{model}_{feature_set}"

    folds = pd.DataFrame({m: results[f"test_{m}"] for m in scoring})
    folds.to_csv(folder / f"{name}_folds.csv", index_label="fold")

    table_data = [[m.upper(), f"{folds[m].mean():.4f} \u00b1 {folds[m].std(ddof=0):.4f}"]
                  for m in METRICS]
    print(f"\n{title}")
    for row in table_data:
        print(f"  {row[0]:<10} {row[1]}")

    # Table of fixed proportions: the image is cut around the table (plus a
    # fixed band for the title), and long titles are made smaller to fit.
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.axis("off")
    table = ax.table(cellText=table_data, cellLoc="center", loc="upper center",
                     colWidths=[0.45, 0.55])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2)
    title_text = ax.set_title(title, pad=6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    while title_text.get_window_extent(renderer).width > 0.97 * table.get_window_extent(renderer).width:
        title_text.set_fontsize(title_text.get_fontsize() - 0.25)
        fig.canvas.draw()
    box = table.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
    area = Bbox.from_extents(box.x0 - 0.1, box.y0 - 0.1, box.x1 + 0.1, box.y1 + 0.35)
    fig.savefig(folder / f"{name}_cv_results.png", bbox_inches=area, dpi=150)
    plt.close(fig)

    matrix = np.array([[folds["tn"].sum(), folds["fp"].sum()],
                       [folds["fn"].sum(), folds["tp"].sum()]]).astype(int)
    ConfusionMatrixDisplay(matrix, display_labels=["Healthy", "Disease"]).plot(
        cmap="Blues", values_format="d", colorbar=False)
    plt.title(title)
    plt.savefig(folder / f"{name}_confusion_matrix.png", bbox_inches="tight")
    plt.close()
