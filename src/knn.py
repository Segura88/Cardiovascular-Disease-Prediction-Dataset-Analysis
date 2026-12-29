"""
k-Nearest Neighbours (k-NN).

Classifies each patient with the majority class of the k most similar
patients of the training data. The attributes are standardized inside each
fold (Pipeline), because the model is based on distances.

As in the reference code, several values of k are evaluated with
cross-validation and the best one is kept: the highest accuracy for the
accuracy-based model and the lowest cost for the cost-based model.

Cost-based: a patient is classified as sick when at least 1/6 of its
neighbours are sick (threshold 1/6). This is the same as counting the vote of
each sick neighbour 5 times, which is the effect of oversampling the sick
patients 5 times in the reference code.

Run from the repository root:  python src/knn.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import FixedThresholdClassifier, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

MODEL = "knn"
K_LIST = [1, 5, 11, 21, 51, 101, 151, 201]
COST_THRESHOLD = common.COST_FP / (common.COST_FP + common.COST_FN)   # 1/6


def knn(k, objective):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    if objective == "cost":
        model = FixedThresholdClassifier(model, threshold=COST_THRESHOLD,
                                         response_method="predict_proba")
    return model


def plot_k(table, objective, feature_set, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["accuracy", "cost"]):
        ax.errorbar(table["k"], table[f"{metric}_mean"], yerr=table[f"{metric}_std"],
                    marker="o", capsize=3)
        ax.set_xlabel("k (number of neighbours)")
        ax.set_ylabel(metric.capitalize())
        ax.grid(True)
    fig.suptitle(f"k-NN - {objective}: accuracy and cost vs k ({feature_set} set)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_decision_regions(X, y, k, title, path, n_points=3000):
    """Decision regions of k-NN on a 2D projection (PCA) of the standardized data."""
    X_2d = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(X))
    viz = KNeighborsClassifier(n_neighbors=k).fit(X_2d, y)
    xx, yy = np.meshgrid(np.linspace(X_2d[:, 0].min(), X_2d[:, 0].max(), 200),
                         np.linspace(X_2d[:, 1].min(), X_2d[:, 1].max(), 200))
    Z = viz.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    idx = np.random.RandomState(42).choice(len(y), n_points, replace=False)
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=["#2166ac", "#b2182b"], alpha=0.18)
    for c, label in [(0, "Healthy (0)"), (1, "Disease (1)")]:
        sel = idx[y[idx] == c]
        plt.scatter(X_2d[sel, 0], X_2d[sel, 1], s=8, alpha=0.5, label=label)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


folder = common.models_folder(MODEL)

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    for objective in ["accuracy", "cost"]:
        # Cross-validation for every k
        rows, all_results = [], {}
        for k in K_LIST:
            results = cross_validate(knn(k, objective), X, y, cv=common.cv,
                                     scoring=common.scoring, n_jobs=-1)
            all_results[k] = results
            rows.append({"k": k,
                         "accuracy_mean": results["test_accuracy"].mean(),
                         "accuracy_std": results["test_accuracy"].std(),
                         "cost_mean": results["test_cost"].mean(),
                         "cost_std": results["test_cost"].std()})
            print(f"{feature_set} | {objective} | k={k:3d}: "
                  f"accuracy={rows[-1]['accuracy_mean']:.4f}  cost={rows[-1]['cost_mean']:.4f}")
        table = pd.DataFrame(rows)

        evaluation = common.ROOT / "model_evaluation" / objective / MODEL
        evaluation.mkdir(parents=True, exist_ok=True)
        table.to_csv(evaluation / f"{MODEL}_{feature_set}_k_values.csv", index=False)
        plot_k(table, objective, feature_set, evaluation / f"{MODEL}_{feature_set}_vs_k.png")

        # Best k: highest accuracy (accuracy-based) or lowest cost (cost-based)
        if objective == "accuracy":
            best_k = int(table.loc[table["accuracy_mean"].idxmax(), "k"])
        else:
            best_k = int(table.loc[table["cost_mean"].idxmin(), "k"])
        common.save_results(all_results[best_k],
                            f"k-NN (k={best_k}) - {objective} ({feature_set} set)",
                            MODEL, feature_set, objective)

        plot_decision_regions(X, y.values, best_k,
                              f"k-NN decision regions (k={best_k}, PCA projection) - "
                              f"{objective} ({feature_set} set)",
                              folder / f"{MODEL}_{feature_set}_{objective}_decision_regions.png")
