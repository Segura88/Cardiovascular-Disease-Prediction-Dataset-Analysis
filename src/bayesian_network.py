"""
Bayesian network. The graph is learned with hill climbing (BIC) in each fold.
The numeric attributes are divided into intervals, so no normalization is needed.
Cost-based version: "disease" when its probability is at least 1/6 (cost 5:1).
"""

import logging
import warnings

# Hide the messages of pgmpy
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from pgmpy.estimators import HillClimbSearch
from pgmpy.models import DiscreteBayesianNetwork
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_validate

import common

# Limits of the intervals of the numeric attributes
INTERVALS = {"ap_hi": [120, 130, 140, 160],
             "ap_lo": [80, 90, 100],
             "age_years": [45, 50, 55, 60],
             "bmi": [25, 30, 35]}


class BayesianNetwork(ClassifierMixin, BaseEstimator):
    """pgmpy network with the functions that cross_validate needs."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        data = X.assign(cardio=y).astype("category")

        # Learn the graph and then the probability tables
        graph = HillClimbSearch(data).estimate(scoring_method="bic-d", show_progress=False)
        self.network_ = DiscreteBayesianNetwork(graph.edges())
        self.network_.add_nodes_from(data.columns)
        self.network_.fit(data)
        return self

    def predict_proba(self, X):
        # Many patients have the same values: each combination is calculated only once
        patients = X.drop_duplicates()
        probability = self.network_.predict_probability(patients)["cardio_1"]
        patients = patients.assign(probability=probability.values)
        p = X.merge(patients, on=list(X.columns), how="left")["probability"].values
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


folder = common.models_folder("bayesian_network")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)

    # Replace the numeric values with the number of their interval (0, 1, 2...)
    for column in INTERVALS:
        if column in X.columns:
            X[column] = np.digitize(X[column], INTERVALS[column])
    X = X.astype(int).astype("category")

    for objective, threshold in [("accuracy", 1/2), ("cost", 1/6)]:
        model = BayesianNetwork(threshold)
        results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring)
        common.save_results(results, f"Bayesian network - {objective} ({feature_set} set)",
                            "bayesian_network", feature_set, objective)

    # Final model on the whole data set, to interpret it (same graph for both versions)
    network = BayesianNetwork().fit(X, y).network_
    colors = ["orange" if node == "cardio" else "lightblue" for node in network.nodes()]
    plt.figure(figsize=(9, 8))
    nx.draw(network, nx.circular_layout(network), with_labels=True, node_color=colors,
            node_size=3500, font_size=10, arrowsize=18, edge_color="grey")
    plt.title(f"Bayesian network ({feature_set} set)")
    plt.margins(0.12)
    plt.savefig(folder / f"bayesian_network_{feature_set}_graph.png", bbox_inches="tight")
    plt.close()