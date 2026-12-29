"""
Elastic Net logistic regression.

Logistic regression with a penalty that combines L1 (can set coefficients
to 0) and L2 (shrinks the coefficients of correlated attributes). Parameters:
l1_ratio = 0.5 (half L1, half L2) and the default regularization strength
(alpha = 1, C = 1 in scikit-learn < 1.10). Several combinations are tested
first (elastic_net_parameters.csv): the accuracy hardly changes, so these
balanced default values are kept.

The attributes are standardized inside each fold (Pipeline), so the
coefficients are comparable and no information from the test fold is used.

Accuracy-based: no class weights.
Cost-based: class_weight = {0: 1, 1: 5}, errors on sick patients count 5 times more.

Run from the repository root:  python src/elastic_net.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common


def elastic_net(class_weight=None):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(l1_ratio=0.5, solver="saga", max_iter=10000,
                           class_weight=class_weight, random_state=42))


def coefficients_plot(model, feature_names, title, path):
    coefs = model[-1].coef_.ravel()
    idx = np.argsort(np.abs(coefs))[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh([feature_names[i] for i in idx], coefs[idx])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.gca().invert_yaxis()
    plt.xlabel("Coefficient (standardized attributes)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def probability_histogram(model, X, y, title, path):
    probs = model.predict_proba(X)[:, 1]
    plt.figure(figsize=(8, 5))
    plt.hist(probs[y == 0], bins=50, alpha=0.6, label="Healthy (0)", density=True)
    plt.hist(probs[y == 1], bins=50, alpha=0.6, label="Disease (1)", density=True)
    plt.xlabel("Predicted probability of disease")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


folder = common.models_folder("elastic_net")

# Choice of the parameters: accuracy for several combinations of the penalty
# mix (l1_ratio) and the regularization strength (alpha = 1 / C), complete set.
# In scikit-learn >= 1.10 the strength is called alpha; in older versions, C.
strength = "alpha" if "alpha" in LogisticRegression().get_params() else "C"
X, y = common.load_data("complete")
rows = []
for l1_ratio in [0.0, 0.5, 1.0]:
    for alpha in [1000, 100, 10, 1, 0.1]:
        model = elastic_net()
        model.set_params(logisticregression__l1_ratio=l1_ratio,
                         **{f"logisticregression__{strength}": alpha if strength == "alpha" else 1 / alpha})
        scores = cross_validate(model, X, y, cv=common.cv, scoring="accuracy", n_jobs=-1)
        rows.append({"l1_ratio": l1_ratio, "alpha": alpha,
                     "accuracy_mean": scores["test_score"].mean(),
                     "accuracy_std": scores["test_score"].std()})
grid = pd.DataFrame(rows)
evaluation = common.ROOT / "model_evaluation" / "accuracy" / "elastic_net"
evaluation.mkdir(parents=True, exist_ok=True)
grid.to_csv(evaluation / "elastic_net_parameters.csv", index=False)
print(grid.pivot(index="l1_ratio", columns="alpha", values="accuracy_mean").round(4))

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    for objective, class_weight in [("accuracy", None), ("cost", {0: 1, 1: common.COST_FN})]:
        name = f"elastic_net_{feature_set}"

        # Cross-validation
        results = cross_validate(elastic_net(class_weight), X, y, cv=common.cv,
                                 scoring=common.scoring)
        common.save_results(results, f"Elastic Net - {objective} ({feature_set} set)",
                            "elastic_net", feature_set, objective)

        # Final model on the whole data set, to interpret it
        final = elastic_net(class_weight).fit(X, y)
        coefficients_plot(final, X.columns.tolist(),
                          f"Elastic Net coefficients - {objective} ({feature_set} set)",
                          folder / f"{name}_{objective}_coefficients.png")
        probability_histogram(final, X, y,
                              f"Elastic Net predicted probabilities - {objective} ({feature_set} set)",
                              folder / f"{name}_{objective}_probabilities.png")
