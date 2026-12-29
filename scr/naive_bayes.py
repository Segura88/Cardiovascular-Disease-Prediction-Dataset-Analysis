"""
Naive Bayes (Gaussian).

Accuracy-based: GaussianNB with the default parameters.
Cost-based: Naive Bayes has no class weights, so the cost is introduced
through the prior probabilities of the classes. Using priors proportional to
the cost of each error (1/6 for healthy, 5/6 for disease) is equivalent to
predicting "disease" when its probability is at least 1/6, which is the
decision that minimizes the expected cost with the cost matrix 5:1.

No normalization is applied, because Naive Bayes is not affected by the
scale of the attributes.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB

import common

priors_cost = [common.COST_FP / (common.COST_FP + common.COST_FN),
               common.COST_FN / (common.COST_FP + common.COST_FN)]

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    # Accuracy-based model
    nb = GaussianNB()
    results = cross_validate(nb, X, y, cv=common.cv, scoring=common.scoring)
    common.save_results(results, f"Naive Bayes - accuracy ({feature_set} set)",
                        "naive_bayes", feature_set, "accuracy")

    # Cost-based model
    nb_cost = GaussianNB(priors=priors_cost)
    results_cost = cross_validate(nb_cost, X, y, cv=common.cv, scoring=common.scoring)
    common.save_results(results_cost, f"Naive Bayes - cost ({feature_set} set)",
                        "naive_bayes", feature_set, "cost")

    # Final model on the whole data set, to interpret it.
    # For each attribute: difference between the mean of the sick and the
    # healthy patients, in standard deviations (the larger, the more it
    # separates the classes). The cost version has the same means, only the
    # priors change, so one figure is enough.
    nb_final = GaussianNB().fit(X, y)
    std = np.sqrt(nb_final.var_.mean(axis=0))
    separation = (nb_final.theta_[1] - nb_final.theta_[0]) / std

    folder = common.models_folder("naive_bayes")
    plt.figure(figsize=(10, 6))
    plt.barh(X.columns, separation)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Difference between class means (in standard deviations)")
    plt.title(f"Naive Bayes - separation of the classes ({feature_set} set)")
    plt.tight_layout()
    plt.savefig(folder / f"naive_bayes_{feature_set}_separation.png")
    plt.close()
