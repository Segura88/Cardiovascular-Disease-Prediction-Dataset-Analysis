"""
Decision tree. No normalization is needed, because each question uses one attribute.
Several maximum depths are tested; the best one is kept (highest accuracy or lowest cost).
Cost-based version: class_weight = {0: 1, 1: 5}.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree

import common

DEPTHS = [2, 3, 4, 5, 6, 8, 10, 15]
folder = common.models_folder("decision_tree")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    for objective, class_weight in [("accuracy", None), ("cost", {0: 1, 1: 5})]:
        # Cross-validation for every depth
        means, all_results = [], []
        for depth in DEPTHS:
            model = DecisionTreeClassifier(max_depth=depth, class_weight=class_weight, random_state=42)
            results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring)
            all_results.append(results)
            means.append(results[f"test_{objective}"].mean())

        # Best depth: highest accuracy (accuracy-based) or lowest cost (cost-based)
        if objective == "accuracy":
            best = np.argmax(means)
        else:
            best = np.argmin(means)
        best_depth = DEPTHS[best]
        common.save_results(all_results[best],
                            f"Decision tree (depth {best_depth}) - {objective} ({feature_set} set)",
                            "decision_tree", feature_set, objective)

        # Accuracy or cost for every depth
        name = f"decision_tree_{feature_set}_{objective}"
        plt.figure(figsize=(7, 4))
        plt.plot(DEPTHS, means, marker="o")
        plt.axvline(best_depth, color="grey", linestyle="--", label=f"Best depth: {best_depth}")
        plt.xlabel("Maximum depth")
        plt.ylabel(objective.capitalize())
        plt.title(f"Decision tree - {objective} for each depth ({feature_set} set)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(folder / f"{name}_depth.png")
        plt.close()

        # Final model on the whole data set, to interpret it (only the first 3 levels are drawn)
        model = DecisionTreeClassifier(max_depth=best_depth, class_weight=class_weight, random_state=42)
        model.fit(X, y)
        plt.figure(figsize=(20, 9))
        plot_tree(model, max_depth=2, feature_names=X.columns, class_names=["Healthy", "Disease"],
                  filled=True, rounded=True, proportion=True, impurity=False, precision=2, fontsize=10)
        plt.title(f"Decision tree - {objective} ({feature_set} set), first 3 levels of {best_depth}")
        plt.savefig(folder / f"{name}_tree.png", bbox_inches="tight")
        plt.close()