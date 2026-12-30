"""
Deep learning: neural network with several hidden layers and dropout (Keras).
Same training as the neural network: attributes standardized inside each fold,
Adam, batches of 200 and early stopping with 10% of the training patients.
Cost-based version: "disease" when its probability is at least 1/6 (cost 5:1).
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # hide the TensorFlow messages

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import layers
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import common

# Networks that are compared: number of neurons of each hidden layer, and dropout
LAYERS = [(64, 32, 16), (128, 64, 32, 16), (256, 128, 64, 32, 16)]
DROPOUTS = [0.0, 0.2, 0.4]


def train_network(X_train, y_train, sizes, dropout):
    keras.utils.set_random_seed(42)
    scaler = StandardScaler().fit(X_train)

    network = keras.Sequential([layers.Input(shape=(X_train.shape[1],))])
    for neurons in sizes:
        network.add(layers.Dense(neurons, activation="relu"))
        network.add(layers.Dropout(dropout))   # switches off a part of the neurons at random
    network.add(layers.Dense(1, activation="sigmoid"))
    network.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    # Stops when the accuracy of the 10% separated does not improve in 10 epochs
    early_stopping = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10,
                                                   restore_best_weights=True)
    history = network.fit(scaler.transform(X_train), y_train, validation_split=0.1, epochs=200,
                          batch_size=200, callbacks=[early_stopping], verbose=0)
    return network, scaler, history


def cv_probabilities(X, y, sizes, dropout):
    """Probability of disease of each patient, predicted by the network trained without its fold."""
    probabilities = np.zeros(len(y))
    for train, test in common.cv.split(X, y):
        network, scaler, history = train_network(X.iloc[train], y.iloc[train], sizes, dropout)
        probabilities[test] = network.predict(scaler.transform(X.iloc[test]), verbose=0).ravel()
    return probabilities


def fold_results(y, probabilities, threshold):
    """Metrics of each fold, in the same format as cross_validate."""
    results = {f"test_{metric}": [] for metric in common.scoring}
    for train, test in common.cv.split(y, y):
        y_true, prob = y.iloc[test], probabilities[test]
        y_pred = (prob >= threshold).astype(int)
        results["test_accuracy"].append(accuracy_score(y_true, y_pred))
        results["test_precision"].append(precision_score(y_true, y_pred))
        results["test_recall"].append(recall_score(y_true, y_pred))
        results["test_f1"].append(f1_score(y_true, y_pred))
        results["test_roc_auc"].append(roc_auc_score(y_true, prob))
        results["test_cost"].append(common.cost_per_patient(y_true, y_pred))
        for value in ["tn", "fp", "fn", "tp"]:
            results[f"test_{value}"].append(common.confusion_value(y_true, y_pred, value))
    return results


folder = common.models_folder("deep_learning")

# Choice of the network (complete set): accuracy of every combination of layers and dropout
X, y = common.load_data("complete")
rows, probabilities = [], {}
for sizes in LAYERS:
    for dropout in DROPOUTS:
        print(f"complete | layers {sizes} | dropout {dropout}", flush=True)
        probabilities[sizes, dropout] = cv_probabilities(X, y, sizes, dropout)
        accuracy = fold_results(y, probabilities[sizes, dropout], 0.5)["test_accuracy"]
        rows.append([len(sizes), str(sizes), dropout, np.mean(accuracy), np.std(accuracy)])
grid = pd.DataFrame(rows, columns=["hidden_layers", "neurons", "dropout", "accuracy_mean", "accuracy_std"])
best = grid["accuracy_mean"].idxmax()
best_sizes, best_dropout = LAYERS[best // len(DROPOUTS)], DROPOUTS[best % len(DROPOUTS)]

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)
    if feature_set == "complete":
        prob = probabilities[best_sizes, best_dropout]   # already calculated in the comparison
    else:
        print(f"{feature_set} | layers {best_sizes} | dropout {best_dropout}", flush=True)
        prob = cv_probabilities(X, y, best_sizes, best_dropout)

    # The threshold does not change the network, so the same probabilities are used
    for objective, threshold in [("accuracy", 0.5), ("cost", 1/6)]:
        common.save_results(fold_results(y, prob, threshold),
                            f"Deep learning {best_sizes} - {objective} ({feature_set} set)",
                            "deep_learning", feature_set, objective)

    # Network trained with all the patients, to interpret it
    network, scaler, history = train_network(X, y, best_sizes, best_dropout)

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history.history["loss"]) + 1)
    axes[0].plot(epochs, history.history["loss"], label="Training data")
    axes[0].plot(epochs, history.history["val_loss"], label="10% separated")
    axes[0].set(title="Error", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, history.history["accuracy"], label="Training data")
    axes[1].plot(epochs, history.history["val_accuracy"], label="10% separated")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    fig.suptitle(f"Deep learning {best_sizes}, dropout {best_dropout} ({feature_set} set)")
    fig.tight_layout()
    fig.savefig(folder / f"deep_learning_{feature_set}_training.png")
    plt.close(fig)

    # Importance: decrease of the accuracy when the values of one attribute are shuffled
    X_scaled = scaler.transform(X)
    accuracy = accuracy_score(y, network.predict(X_scaled, verbose=0).ravel() >= 0.5)
    importance = []
    for i in range(X.shape[1]):
        X_shuffled = X_scaled.copy()
        X_shuffled[:, i] = np.random.RandomState(42).permutation(X_shuffled[:, i])
        importance.append(accuracy - accuracy_score(y, network.predict(X_shuffled, verbose=0).ravel() >= 0.5))
    importance = pd.Series(importance, index=X.columns).sort_values()
    plt.figure(figsize=(8, 5))
    plt.barh(importance.index, importance)
    plt.xlabel("Decrease of the accuracy when the attribute is shuffled")
    plt.title(f"Deep learning {best_sizes} - importance ({feature_set} set)")
    plt.tight_layout()
    plt.savefig(folder / f"deep_learning_{feature_set}_importance.png")
    plt.close()

grid.to_csv(common.ROOT / "model_evaluation" / "accuracy" / "deep_learning" / "deep_learning_parameters.csv",
            index=False)