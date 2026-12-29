"""
Decision tree.

The tree classifies each patient with simple questions about one attribute at
a time (for example, ap_hi <= 129.5). No normalization is needed.

The maximum depth controls the complexity: a very shallow tree is too simple
and a very deep one memorizes the training data (overfitting). Several depths
are compared with cross-validation and the best one is kept: the one with the
highest accuracy (accuracy-based) or with the lowest cost (cost-based).

Accuracy-based: all the errors have the same weight.
Cost-based: the costs of the errors are used as class weights.

Run from the repository root:  python src/decision_tree.py
"""

import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, plot_tree

import common

DEPTHS = [2, 3, 4, 5, 6, 8, 10, 15]
WEIGHTS = {"accuracy": None,
           "cost": {0: common.COST_FP, 1: common.COST_FN}}

folder = common.models_folder("decision_tree")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    for objective, weights in WEIGHTS.items():
        print(f"\nDecision tree - {objective} ({feature_set} set)")

        # Cross-validation with each depth
        results = {}
        means = {}
        for depth in DEPTHS:
            tree = DecisionTreeClassifier(max_depth=depth, class_weight=weights, random_state=42)
            results[depth] = cross_validate(tree, X, y, cv=common.cv, scoring=common.scoring)
            means[depth] = results[depth][f"test_{objective}"].mean()
            print(f"  depth {depth}: {objective} = {means[depth]:.4f}")

        # Best depth: highest accuracy or lowest cost
        if objective == "accuracy":
            best_depth = max(means, key=means.get)
        else:
            best_depth = min(means, key=means.get)
        common.save_results(results[best_depth],
                            f"Decision tree (depth {best_depth}) - {objective} ({feature_set} set)",
                            "decision_tree", feature_set, objective)

        # Accuracy or cost for each depth
        plt.figure(figsize=(7, 4))
        plt.plot(list(means.keys()), list(means.values()), marker="o")
        plt.axvline(best_depth, color="grey", linestyle="--", label=f"Best depth: {best_depth}")
        plt.xlabel("Maximum depth")
        plt.ylabel(objective.capitalize())
        plt.title(f"Decision tree - {objective} for each depth ({feature_set} set)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(folder / f"decision_tree_{feature_set}_{objective}_depth.png")
        plt.close()

        # Best tree trained with all the patients. Only the first 3 levels are
        # drawn, because the complete tree is too large to be read.
        tree = DecisionTreeClassifier(max_depth=best_depth, class_weight=weights, random_state=42)
        tree.fit(X, y)
        plt.figure(figsize=(20, 9))
        plot_tree(tree, max_depth=2, feature_names=list(X.columns), class_names=["Healthy", "Disease"],
                  filled=True, rounded=True, proportion=True, impurity=False, precision=2, fontsize=10)
        plt.title(f"Decision tree - {objective} ({feature_set} set), first 3 levels of {best_depth}")
        plt.savefig(folder / f"decision_tree_{feature_set}_{objective}_tree.png", bbox_inches="tight")
        plt.close()
