"""
Gaussian Naive Bayes.
Cost-based version: priors proportional to the cost of each error (1/6, 5/6).
No normalization is needed, because the model is not affected by the scale.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB

import common

folder = common.models_folder("naive_bayes")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    # Accuracy-based model and cost-based model (cost 5:1 -> priors 1/6 and 5/6)
    for objective, model in [("accuracy", GaussianNB()),
                             ("cost", GaussianNB(priors=[1/6, 5/6]))]:
        results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring)
        common.save_results(results, f"Naive Bayes - {objective} ({feature_set} set)",
                            "naive_bayes", feature_set, objective)

    # Separation of the classes: difference between the class means of each
    # attribute, in standard deviations (same for both versions)
    nb_final = GaussianNB().fit(X, y)
    std = np.sqrt(nb_final.var_.mean(axis=0))
    separation = (nb_final.theta_[1] - nb_final.theta_[0]) / std

    plt.figure(figsize=(10, 6))
    plt.barh(X.columns, separation)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Difference between class means (in standard deviations)")
    plt.title(f"Naive Bayes - separation of the classes ({feature_set} set)")
    plt.tight_layout()
    plt.savefig(folder / f"naive_bayes_{feature_set}_separation.png")
    plt.close()