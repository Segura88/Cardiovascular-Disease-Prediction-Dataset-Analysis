"""
Paired t-test between all the models, with the results of the 10 folds.
It is paired because all the models were evaluated with the same folds.
If p < 0.05, the difference between two models is statistically significant.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

import common

MODELS = ["naive_bayes", "elastic_net", "decision_tree", "bayesian_network", "knn",
          "support_vector_machine", "neural_network_1hl", "neural_network_2hl", "deep_learning"]
NAMES = ["Naive Bayes", "Elastic Net", "Decision tree", "Bayesian network", "k-NN",
         "SVM", "Neural network (1)", "Neural network (2)", "Deep learning"]

for objective in ["accuracy", "cost"]:
    evaluation = common.ROOT / "model_evaluation" / objective
    folder = evaluation / "t_test"
    folder.mkdir(exist_ok=True)

    for feature_set in common.FEATURE_SETS:
        # One column per model and one row per fold, from the best model to the worst
        folds = pd.DataFrame()
        for model, name in zip(MODELS, NAMES):
            results = pd.read_csv(evaluation / model / f"{model}_{feature_set}_folds.csv")
            folds[name] = results[objective]
        order = folds.mean().sort_values(ascending=(objective == "cost")).index
        folds = folds[order]

        # p-value of each pair of models
        p_values = pd.DataFrame(np.nan, index=order, columns=order)
        for a in order:
            for b in order:
                if a != b:
                    p_values.loc[a, b] = ttest_rel(folds[a], folds[b]).pvalue
        p_values.to_csv(folder / f"t_test_{feature_set}.csv")

        # Table of p-values: blue if the difference is significant, grey if it is not
        fig, ax = plt.subplots(figsize=(11, 6.5))
        ax.imshow(p_values < 0.05, cmap="Blues", vmin=0, vmax=2.5)
        for i in range(len(order)):
            for j in range(len(order)):
                p = p_values.iloc[i, j]
                if i == j:
                    text = "-"
                elif p < 0.001:
                    text = "<0.001"
                else:
                    text = f"{p:.3f}"
                ax.text(j, i, text, ha="center", va="center")
        ax.set_xticks(range(len(order)), order, rotation=35, ha="right")
        ax.set_yticks(range(len(order)), [f"{name} ({folds[name].mean():.4f})" for name in order])
        ax.set_aspect("auto")
        ax.set_title(f"Paired t-test - {objective} ({feature_set} set): p-values (blue: p < 0.05)")
        fig.tight_layout()
        fig.savefig(folder / f"t_test_{feature_set}.png", dpi=150)
        plt.close(fig)