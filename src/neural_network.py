"""
Neural networks with one and two hidden layers (ReLU and early stopping).
The attributes are standardized inside each fold.
Several numbers of neurons are tested with 5 folds; the most accurate one is kept.
Cost-based version: "disease" when its probability is at least 1/6 (cost 5:1).
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

# Neurons of each hidden layer
ONE_LAYER = [(8,), (16,), (32,)]
TWO_LAYERS = [(16, 8), (32, 16), (64, 32)]

for name, sizes in [("neural_network_1hl", ONE_LAYER), ("neural_network_2hl", TWO_LAYERS)]:
    folder = common.models_folder(name)

    for feature_set in common.FEATURE_SETS:
        X, y = common.load_data(feature_set)
        print(f"{name} | {feature_set}")

        # Best number of neurons
        model = make_pipeline(StandardScaler(),
                              MLPClassifier(activation="relu", early_stopping=True, random_state=42))
        search = GridSearchCV(model, {"mlpclassifier__hidden_layer_sizes": sizes},
                              cv=5, scoring="accuracy", n_jobs=-1)
        search.fit(X, y)
        network = search.best_estimator_   # already trained on the whole data set
        size = network[-1].hidden_layer_sizes

        for objective, threshold in [("accuracy", 1/2), ("cost", 1/6)]:
            model = FixedThresholdClassifier(network, threshold=threshold, response_method="predict_proba")
            results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring)
            common.save_results(results, f"Neural network {size} - {objective} ({feature_set} set)",
                                name, feature_set, objective)

        # Training curves (same network for both versions)
        epochs = range(1, network[-1].n_iter_ + 1)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(epochs, network[-1].loss_curve_)
        axes[0].set(title="Error in the training data", xlabel="Epoch", ylabel="Loss")
        axes[1].plot(epochs, network[-1].validation_scores_)
        axes[1].set(title="Accuracy in the 10% separated", xlabel="Epoch", ylabel="Accuracy")
        fig.suptitle(f"Neural network {size} ({feature_set} set)")
        fig.tight_layout()
        fig.savefig(folder / f"{name}_{feature_set}_training.png")
        plt.close(fig)

        # Importance: decrease of the accuracy when the values of one attribute are shuffled
        result = permutation_importance(network, X, y, scoring="accuracy", n_repeats=5, random_state=42)
        order = np.argsort(result.importances_mean)
        plt.figure(figsize=(8, 5))
        plt.barh(X.columns[order], result.importances_mean[order])
        plt.xlabel("Decrease of the accuracy when the attribute is shuffled")
        plt.title(f"Neural network {size} - importance ({feature_set} set)")
        plt.tight_layout()
        plt.savefig(folder / f"{name}_{feature_set}_importance.png")
        plt.close()