"""
Statistical analysis of the results (Section 4.3).
All the models were evaluated with the same 10 folds, so they are compared with
paired t-tests on the results of each fold (significance level 0.05):
  1. every pair of models (accuracy for the accuracy-trained models, cost for the cost-trained ones);
  2. complete set against minimal set, for each model;
  3. cost-trained models against sending every patient to further tests (cost 0.505).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, ttest_rel

import common

MODELS = {"naive_bayes": "Naive Bayes", "decision_tree": "Decision tree",
          "elastic_net": "Elastic Net", "bayesian_network": "Bayesian network",
          "knn": "k-NN", "support_vector_machine": "SVM",
          "neural_network_1hl": "Neural network (1 layer)", "neural_network_2hl": "Neural network (2 layers)",
          "deep_learning": "Deep learning"}
ALPHA = 0.05
SHORT_NAMES = {"Neural network (1 layer)": "NN (1 layer)", "Neural network (2 layers)": "NN (2 layers)",
               "Bayesian network": "Bayesian net."}   # shorter names for the matrices
ALL_TO_TESTS = 0.505   # cost of sending every patient to further tests (Section 3.1)

folder = common.ROOT / "model_evaluation" / "statistical_analysis"
folder.mkdir(exist_ok=True)


def fold_values(objective, feature_set):
    """Accuracy or cost of each model in each of the 10 folds (one column per model)."""
    return pd.DataFrame({name: pd.read_csv(common.ROOT / "model_evaluation" / objective / model /
                                           f"{model}_{feature_set}_folds.csv")[objective]
                         for model, name in MODELS.items()})


# 1. Every pair of models
for objective in ["accuracy", "cost"]:
    for feature_set in common.FEATURE_SETS:
        values = fold_values(objective, feature_set)
        values = values[values.mean().sort_values(ascending=(objective == "cost")).index]   # best first
        p_values = pd.DataFrame(1.0, index=values.columns, columns=values.columns)
        for a in values.columns:
            for b in values.columns:
                if a != b:
                    p_values.loc[a, b] = ttest_rel(values[a], values[b]).pvalue
        p_values.round(4).to_csv(folder / f"t_test_{objective}_{feature_set}.csv")

        # Matrix of p-values: blue when the difference is significant (p < 0.05)
        n = len(p_values)
        fig, ax = plt.subplots(figsize=(9, 6.2))
        for i in range(n):
            for j in range(n):
                p = p_values.iloc[i, j]
                if i == j:
                    color, text = "white", "–"
                else:
                    color = "#9ecae1" if p < ALPHA else "#f0f0f0"
                    text = "<0.001" if p < 0.001 else f"{p:.3f}"
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=2))
                ax.text(j, i, text, ha="center", va="center", fontsize=9)
        names = [SHORT_NAMES.get(name, name) for name in p_values.index]
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks(range(n), names, rotation=35, ha="left")
        ax.xaxis.tick_top()
        ax.set_yticks(range(n), names)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        fig.tight_layout()
        fig.savefig(folder / f"t_test_{objective}_{feature_set}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

# 2. Complete set against minimal set
rows = []
for objective in ["accuracy", "cost"]:
    complete, minimal = fold_values(objective, "complete"), fold_values(objective, "minimal")
    for name in MODELS.values():
        p = ttest_rel(complete[name], minimal[name]).pvalue
        rows.append([objective, name, complete[name].mean(), minimal[name].mean(),
                     minimal[name].mean() - complete[name].mean(), p, p < ALPHA])
sets = pd.DataFrame(rows, columns=["objective", "model", "complete", "minimal", "difference",
                                   "p_value", "significant"])
sets.round(4).to_csv(folder / "t_test_complete_vs_minimal.csv", index=False)
print(sets.round(4).to_string(index=False))

# 3. Cost-trained models against sending every patient to further tests
rows = []
for feature_set in common.FEATURE_SETS:
    values = fold_values("cost", feature_set)
    for name in MODELS.values():
        p = ttest_1samp(values[name], ALL_TO_TESTS, alternative="less").pvalue
        rows.append([feature_set, name, values[name].mean(), ALL_TO_TESTS - values[name].mean(), p, p < ALPHA])
baseline = pd.DataFrame(rows, columns=["feature_set", "model", "cost", "saving_per_patient",
                                       "p_value", "significant"])
baseline.round(4).to_csv(folder / "t_test_cost_vs_all_to_tests.csv", index=False)
print()
print(baseline.round(4).to_string(index=False))