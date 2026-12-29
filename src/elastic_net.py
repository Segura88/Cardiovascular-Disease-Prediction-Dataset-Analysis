"""
Elastic Net logistic regression: half L1, half L2 (l1_ratio = 0.5).
The attributes are standardized inside each fold.
Cost-based version: class_weight = {0: 1, 1: 5}.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

folder = common.models_folder("elastic_net")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    for objective, class_weight in [("accuracy", None), ("cost", {0: 1, 1: 5})]:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(l1_ratio=0.5, solver="saga", max_iter=10000,
                                                 class_weight=class_weight, random_state=42))
        results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring)
        common.save_results(results, f"Elastic Net - {objective} ({feature_set} set)",
                            "elastic_net", feature_set, objective)

        # Final model on the whole data set, to interpret it
        model.fit(X, y)
        name = f"elastic_net_{feature_set}_{objective}"

        # Coefficients, ordered by absolute value
        coefs = model[-1].coef_[0]
        order = np.argsort(np.abs(coefs))[::-1]
        plt.figure(figsize=(10, 6))
        plt.barh(X.columns[order], coefs[order])
        plt.axvline(0, color="black", linewidth=0.8)
        plt.gca().invert_yaxis()
        plt.xlabel("Coefficient (standardized attributes)")
        plt.title(f"Elastic Net coefficients - {objective} ({feature_set} set)")
        plt.tight_layout()
        plt.savefig(folder / f"{name}_coefficients.png")
        plt.close()

        # Predicted probabilities of the healthy and the sick patients
        probs = model.predict_proba(X)[:, 1]
        plt.figure(figsize=(8, 5))
        plt.hist(probs[y == 0], bins=50, alpha=0.6, label="Healthy (0)", density=True)
        plt.hist(probs[y == 1], bins=50, alpha=0.6, label="Disease (1)", density=True)
        plt.xlabel("Predicted probability of disease")
        plt.ylabel("Density")
        plt.title(f"Elastic Net predicted probabilities - {objective} ({feature_set} set)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(folder / f"{name}_probabilities.png")
        plt.close()

# Choice of the parameters (complete set): accuracy for several values of
# l1_ratio and of the regularization strength alpha
X, y = common.load_data("complete")
rows = []
for l1_ratio in [0.0, 0.5, 1.0]:
    for alpha in [1000, 100, 10, 1, 0.1]:
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(l1_ratio=l1_ratio, alpha=alpha, solver="saga",
                                                 max_iter=10000, random_state=42))
        scores = cross_validate(model, X, y, cv=common.cv, scoring="accuracy", n_jobs=-1)
        rows.append([l1_ratio, alpha, scores["test_score"].mean(), scores["test_score"].std()])
grid = pd.DataFrame(rows, columns=["l1_ratio", "alpha", "accuracy_mean", "accuracy_std"])
grid.to_csv(common.ROOT / "model_evaluation" / "accuracy" / "elastic_net" / "elastic_net_parameters.csv",
            index=False)