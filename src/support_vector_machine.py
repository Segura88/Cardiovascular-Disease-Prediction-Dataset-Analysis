"""
Support vector machine with RBF kernel. The attributes are standardized inside each fold.
In each fold it is trained with a sample of 10,000 patients, because it is very slow.
C and gamma are selected with 5 folds on a sample (highest accuracy or lowest cost).
Cost-based version: class_weight = {0: 1, 1: 5}.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import common

PARAMETERS = {"sampledsvc__C": [0.1, 1, 10], "sampledsvc__gamma": [0.01, 0.1]}


class SampledSVC(SVC):
    """SVC trained with a random sample of 10,000 patients."""

    def fit(self, X, y):
        if len(X) > 10000:
            X, _, y, _ = train_test_split(X, y, train_size=10000, stratify=y, random_state=42)
        return super().fit(X, y)


cost_scorer = make_scorer(common.cost_per_patient, greater_is_better=False)
folder = common.models_folder("support_vector_machine")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)
    X_sample, _, y_sample, _ = train_test_split(X, y, train_size=10000, stratify=y, random_state=42)

    for objective, class_weight, scorer in [("accuracy", None, "accuracy"),
                                            ("cost", {0: 1, 1: 5}, cost_scorer)]:
        print(f"{feature_set} | {objective}")

        # Best C and gamma
        model = make_pipeline(StandardScaler(), SampledSVC(kernel="rbf", class_weight=class_weight))
        search = GridSearchCV(model, PARAMETERS, cv=5, scoring=scorer, n_jobs=-1)
        search.fit(X_sample, y_sample)
        model = search.best_estimator_
        C, gamma = model[-1].C, model[-1].gamma

        results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring)
        common.save_results(results, f"SVM (C={C}, gamma={gamma}) - {objective} ({feature_set} set)",
                            "support_vector_machine", feature_set, objective)

        # Final model on the whole data set, to interpret it
        model.fit(X, y)

        # Prediction for each age and systolic pressure, with the other attributes at their median
        age, ap_hi = np.meshgrid(np.linspace(40, 65, 100), np.linspace(90, 180, 100))
        grid = pd.DataFrame([X.median()] * age.size)
        grid["age_years"] = age.ravel()
        grid["ap_hi"] = ap_hi.ravel()
        prediction = model.predict(grid).reshape(age.shape)

        plt.figure(figsize=(7, 5))
        plt.contourf(age, ap_hi, prediction, levels=[-0.5, 0.5, 1.5], colors=["lightblue", "orange"])
        plt.scatter([], [], color="lightblue", marker="s", label="Predicted healthy")
        plt.scatter([], [], color="orange", marker="s", label="Predicted disease")
        plt.xlabel("age_years")
        plt.ylabel("ap_hi")
        plt.title(f"SVM - {objective} ({feature_set} set)")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(folder / f"support_vector_machine_{feature_set}_{objective}_boundary.png")
        plt.close()