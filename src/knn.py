"""
k-Nearest Neighbours. The attributes are standardized inside each fold.
Several values of k are tested; the best one is kept (highest accuracy or lowest cost).
Cost-based version: "disease" when at least 1/6 of the neighbours are sick (cost 5:1).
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

K_LIST = [1, 5, 11, 21, 51, 101, 151, 201]
folder = common.models_folder("knn")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    for objective in ["accuracy", "cost"]:
        # Cross-validation for every k
        rows, all_results = [], []
        for k in K_LIST:
            print(f"{feature_set} | {objective} | k = {k}")
            model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
            if objective == "cost":
                model = FixedThresholdClassifier(model, threshold=1/6, response_method="predict_proba")
            results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring, n_jobs=-1)
            all_results.append(results)
            rows.append([k, results["test_accuracy"].mean(), results["test_accuracy"].std(),
                         results["test_cost"].mean(), results["test_cost"].std()])
        table = pd.DataFrame(rows, columns=["k", "accuracy_mean", "accuracy_std", "cost_mean", "cost_std"])

        # Best k: highest accuracy (accuracy-based) or lowest cost (cost-based)
        if objective == "accuracy":
            best = table["accuracy_mean"].idxmax()
        else:
            best = table["cost_mean"].idxmin()
        best_k = K_LIST[best]
        common.save_results(all_results[best], f"k-NN (k={best_k}) - {objective} ({feature_set} set)",
                            "knn", feature_set, objective)

        # Accuracy and cost for every k
        evaluation = common.ROOT / "model_evaluation" / objective / "knn"
        table.to_csv(evaluation / f"knn_{feature_set}_k_values.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, metric in zip(axes, ["accuracy", "cost"]):
            ax.errorbar(table["k"], table[f"{metric}_mean"], yerr=table[f"{metric}_std"],
                        marker="o", capsize=3)
            ax.set_xlabel("k (number of neighbours)")
            ax.set_ylabel(metric.capitalize())
            ax.grid(True)
        fig.suptitle(f"k-NN - {objective}: accuracy and cost vs k ({feature_set} set)")
        fig.tight_layout()
        fig.savefig(evaluation / f"knn_{feature_set}_vs_k.png")
        plt.close(fig)

        # Decision regions on a 2D projection (PCA) of the standardized data
        X_2d = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(X))
        knn_2d = KNeighborsClassifier(n_neighbors=best_k).fit(X_2d, y)
        xx, yy = np.meshgrid(np.linspace(X_2d[:, 0].min(), X_2d[:, 0].max(), 200),
                             np.linspace(X_2d[:, 1].min(), X_2d[:, 1].max(), 200))
        Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        sample = np.random.RandomState(42).choice(len(y), 3000, replace=False)

        plt.figure(figsize=(8, 6))
        plt.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=["#2166ac", "#b2182b"], alpha=0.18)
        for c, label in [(0, "Healthy (0)"), (1, "Disease (1)")]:
            points = sample[y.values[sample] == c]
            plt.scatter(X_2d[points, 0], X_2d[points, 1], s=8, alpha=0.5, label=label)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title(f"k-NN decision regions (k={best_k}, PCA projection) - {objective} ({feature_set} set)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(folder / f"knn_{feature_set}_{objective}_decision_regions.png")
        plt.close()