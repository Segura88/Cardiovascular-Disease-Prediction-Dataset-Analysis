"""
Decision Tree.

The tree splits the patients step by step with simple rules on one attribute
at a time (for example "ap_hi <= 129.5"), until each group is mostly of one
class. Trees do not need normalization.

The maximum depth controls the complexity of the tree: a very deep tree
memorizes the training data (overfitting) and a very shallow one is too
simple. As with k-NN, several depths are evaluated with cross-validation and
the best one is kept: the highest accuracy for the accuracy-based model and
the lowest cost for the cost-based model.

Accuracy-based: no class weights.
Cost-based: class_weight = {0: 1, 1: 5}, errors on sick patients count 5 times more.

For the interpretation, a tree of depth 3 is drawn (a deeper tree cannot be read).

Run from the repository root:  python src/decisiontree.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree

import common

MODEL = "decision_tree"
DEPTHS = [2, 3, 4, 5, 6, 8, 10, 15, None]   # None = no limit


def plot_depth(table, objective, feature_set, path):
    labels = [str(d) if d is not None else "no limit" for d in table["max_depth"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["accuracy", "cost"]):
        ax.errorbar(labels, table[f"{metric}_mean"], yerr=table[f"{metric}_std"],
                    marker="o", capsize=3)
        ax.set_xlabel("Maximum depth")
        ax.set_ylabel(metric.capitalize())
        ax.grid(True)
    fig.suptitle(f"Decision Tree - {objective}: accuracy and cost vs depth ({feature_set} set)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


folder = common.models_folder(MODEL)

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    for objective, class_weight in [("accuracy", None), ("cost", {0: 1, 1: common.COST_FN})]:
        # Cross-validation for every depth
        rows, all_results = [], {}
        for depth in DEPTHS:
            tree = DecisionTreeClassifier(max_depth=depth, class_weight=class_weight,
                                          random_state=42)
            results = cross_validate(tree, X, y, cv=common.cv, scoring=common.scoring)
            all_results[depth] = results
            rows.append({"max_depth": depth,
                         "accuracy_mean": results["test_accuracy"].mean(),
                         "accuracy_std": results["test_accuracy"].std(),
                         "cost_mean": results["test_cost"].mean(),
                         "cost_std": results["test_cost"].std()})
            print(f"{feature_set} | {objective} | depth={depth}: "
                  f"accuracy={rows[-1]['accuracy_mean']:.4f}  cost={rows[-1]['cost_mean']:.4f}")
        table = pd.DataFrame(rows, dtype=object)

        evaluation = common.ROOT / "model_evaluation" / objective / MODEL
        evaluation.mkdir(parents=True, exist_ok=True)
        table.to_csv(evaluation / f"{MODEL}_{feature_set}_depths.csv", index=False)
        plot_depth(table, objective, feature_set, evaluation / f"{MODEL}_{feature_set}_vs_depth.png")

        # Best depth: highest accuracy (accuracy-based) or lowest cost (cost-based)
        metric = "accuracy_mean" if objective == "accuracy" else "cost_mean"
        best = rows[max(range(len(rows)), key=lambda i: rows[i][metric] * (1 if objective == "accuracy" else -1))]
        best_depth = best["max_depth"]
        common.save_results(all_results[best_depth],
                            f"Decision Tree (depth={best_depth}) - {objective} ({feature_set} set)",
                            MODEL, feature_set, objective)

        # Tree of depth 3 trained on all the data, to interpret it
        small_tree = DecisionTreeClassifier(max_depth=3, class_weight=class_weight,
                                            random_state=42).fit(X, y)
        plt.figure(figsize=(20, 10))
        plot_tree(small_tree, filled=True, feature_names=X.columns,
                  class_names=["Healthy", "Disease"], proportion=True, rounded=True)
        plt.title(f"Decision Tree (depth 3) - {objective} ({feature_set} set)")
        plt.savefig(folder / f"{MODEL}_{feature_set}_{objective}_tree.png", bbox_inches="tight")
        plt.close()
