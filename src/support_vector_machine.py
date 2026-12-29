"""
Support vector machine (SVM).

The SVM looks for the boundary that separates the two classes with the largest
margin. With the RBF kernel the boundary can be curved. The attributes are
normalized, because the SVM works with distances.

* C: penalty of the errors. A large C tries to classify every training patient
  correctly (risk of overfitting).
* gamma: reach of each patient. A large gamma gives a more irregular boundary.

The training time grows very quickly with the number of patients. For this
reason, in each fold the SVM is trained with a random sample of 10,000 training
patients, but it is evaluated with all the patients of the validation fold. The
folds are the same as in the other models, so the results can be compared.

Accuracy-based: all the errors have the same weight.
Cost-based: the costs of the errors are used as class weights.

Run from the repository root:  python src/support_vector_machine.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, make_scorer
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import common

SAMPLE_SIZE = 10000
PARAMETERS = {"sampledsvc__C": [0.1, 1, 10], "sampledsvc__gamma": [0.01, 0.1]}

WEIGHTS = {"accuracy": None,
           "cost": {0: common.COST_FP, 1: common.COST_FN}}
SCORERS = {"accuracy": make_scorer(accuracy_score),
           "cost": make_scorer(common.cost_per_patient, greater_is_better=False)}


class SampledSVC(SVC):
    """SVC that is trained with a random sample if there are too many patients."""

    def fit(self, X, y):
        if len(X) > SAMPLE_SIZE:
            X, _, y, _ = train_test_split(X, y, train_size=SAMPLE_SIZE, stratify=y, random_state=42)
        return super().fit(X, y)


def plot_boundary(model, X, title, path):
    """Areas predicted as healthy and disease for each age and systolic pressure.
    The other attributes are fixed at their median."""
    age, ap_hi = np.meshgrid(np.linspace(40, 65, 100), np.linspace(90, 180, 100))
    grid = pd.DataFrame({column: np.full(age.size, X[column].median()) for column in X.columns})
    grid["age_years"] = age.ravel()
    grid["ap_hi"] = ap_hi.ravel()
    prediction = model.predict(grid).reshape(age.shape)

    plt.figure(figsize=(7, 5))
    plt.contourf(age, ap_hi, prediction, levels=[-0.5, 0.5, 1.5], colors=["lightblue", "orange"])
    plt.scatter([], [], color="lightblue", marker="s", label="Predicted healthy")
    plt.scatter([], [], color="orange", marker="s", label="Predicted disease")
    plt.xlabel("age_years")
    plt.ylabel("ap_hi")
    plt.title(title)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


folder = common.models_folder("support_vector_machine")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)
    X_sample, _, y_sample, _ = train_test_split(X, y, train_size=SAMPLE_SIZE, stratify=y, random_state=42)

    for objective, weights in WEIGHTS.items():
        print(f"\nSVM - {objective} ({feature_set} set): training", flush=True)

        # Best C and gamma, with 5 folds on a sample
        svm = make_pipeline(StandardScaler(), SampledSVC(kernel="rbf", class_weight=weights))
        search = GridSearchCV(svm, PARAMETERS, cv=5, scoring=SCORERS[objective], n_jobs=-1)
        search.fit(X_sample, y_sample)
        C = search.best_params_["sampledsvc__C"]
        gamma = search.best_params_["sampledsvc__gamma"]

        # Cross-validation with the same 10 folds as the other models
        results = cross_validate(search.best_estimator_, X, y, cv=common.cv, scoring=common.scoring)
        common.save_results(results, f"SVM (C={C}, gamma={gamma}) - {objective} ({feature_set} set)",
                            "support_vector_machine", feature_set, objective)

        # Final model, to interpret it
        model = search.best_estimator_.fit(X, y)
        print(f"  Support vectors: {model[-1].n_support_.sum()} of {SAMPLE_SIZE} patients")
        plot_boundary(model, X, f"SVM - {objective} ({feature_set} set)",
                      folder / f"support_vector_machine_{feature_set}_{objective}_boundary.png")