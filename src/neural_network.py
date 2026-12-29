"""
Neural networks with one and two hidden layers.

Each neuron adds its inputs multiplied by some weights and applies the ReLU
function. During the training, the weights are adjusted little by little to
reduce the error. Each complete pass through the training data is an epoch.
The attributes are normalized, because the network learns better when all of
them have the same scale.

Several numbers of neurons are compared and the one with the highest accuracy
is kept. To avoid overfitting, 10% of the training patients are separated and
the training stops when their accuracy does not improve (early stopping).

Accuracy-based: "disease" when its probability is at least 0.5.
Cost-based: "disease" when its probability is at least
COST_FP / (COST_FP + COST_FN), the limit with the lowest expected cost.

Run from the repository root:  python src/neural_network.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

# Numbers of neurons that are compared. (32, 16) = 32 in the first layer and 16 in the second
NETWORKS = {"neural_network_1hl": [(8,), (16,), (32,)],
            "neural_network_2hl": [(16, 8), (32, 16), (64, 32)]}

THRESHOLDS = {"accuracy": 0.5,
              "cost": common.COST_FP / (common.COST_FP + common.COST_FN)}

for name, sizes in NETWORKS.items():
    folder = common.models_folder(name)

    for feature_set in common.FEATURE_SETS:
        X, y = common.load_data(feature_set)
        print(f"\n{name} ({feature_set} set): training, it takes a few minutes...", flush=True)

        # Best number of neurons, with 5 folds
        network = make_pipeline(StandardScaler(),
                                MLPClassifier(activation="relu", early_stopping=True, random_state=42))
        search = GridSearchCV(network, {"mlpclassifier__hidden_layer_sizes": sizes},
                              cv=5, scoring="accuracy", n_jobs=-1)
        search.fit(X, y)
        for size, accuracy in zip(sizes, search.cv_results_["mean_test_score"]):
            print(f"  neurons {size}: accuracy = {accuracy:.4f}")
        best_size = search.best_params_["mlpclassifier__hidden_layer_sizes"]

        # Cross-validation with the same 10 folds as the other models
        for objective, threshold in THRESHOLDS.items():
            model = FixedThresholdClassifier(search.best_estimator_, threshold=threshold,
                                             response_method="predict_proba")
            results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring)
            common.save_results(results, f"Neural network {best_size} - {objective} ({feature_set} set)",
                                name, feature_set, objective)

        # Network trained with all the patients, to interpret it. The threshold does
        # not change the network, so the figures are the same for both versions.
        network = search.best_estimator_
        mlp = network[-1]

        # Training curves
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        epochs = range(1, len(mlp.loss_curve_) + 1)
        axes[0].plot(epochs, mlp.loss_curve_)
        axes[0].set(title="Error in the training data", xlabel="Epoch", ylabel="Loss")
        axes[1].plot(epochs, mlp.validation_scores_)
        axes[1].set(title="Accuracy in the 10% separated", xlabel="Epoch", ylabel="Accuracy")
        fig.suptitle(f"Neural network {best_size} ({feature_set} set)")
        fig.tight_layout()
        fig.savefig(folder / f"{name}_{feature_set}_training.png")
        plt.close(fig)

        # Importance: decrease of the accuracy when the values of one attribute are shuffled
        importance = permutation_importance(network, X, y, scoring="accuracy", n_repeats=5, random_state=42)
        importance = pd.Series(importance.importances_mean, index=X.columns).sort_values()
        plt.figure(figsize=(8, 5))
        plt.barh(importance.index, importance)
        plt.xlabel("Decrease of the accuracy when the attribute is shuffled")
        plt.title(f"Neural network {best_size} - importance ({feature_set} set)")
        plt.tight_layout()
        plt.savefig(folder / f"{name}_{feature_set}_importance.png")
        plt.close()