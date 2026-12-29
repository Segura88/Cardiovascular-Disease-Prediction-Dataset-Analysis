"""
Bayesian network.

Naive Bayes supposes that all the attributes are independent. A Bayesian
network does not: it learns from the data which variables depend on each other
and represents these relations as a graph with arrows.

1. The numeric attributes are divided into intervals, because the network works
   with categories. The limits are fixed (medical or round values), so they are
   the same in all the folds.
2. Hill climbing looks for the graph: it adds, removes or reverses one arrow at
   a time while the BIC improves. The BIC rewards the graphs that explain the
   data well and penalizes the ones with too many arrows.
3. With the graph, the probability tables are calculated from the data.

Both the graph and the tables are learned again in each fold.

Accuracy-based: "disease" when its probability is at least 0.5.
Cost-based: "disease" when its probability is at least
COST_FP / (COST_FP + COST_FN), the limit with the lowest expected cost.

Run from the repository root:  python src/bayesian_network.py
"""

import logging
import warnings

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

# Limits of the intervals
INTERVALS = {"ap_hi": [120, 130, 140, 160],
             "ap_lo": [80, 90, 100],
             "age_years": [45, 50, 55, 60],
             "bmi": [25, 30, 35]}

THRESHOLDS = {"accuracy": 0.5,
              "cost": common.COST_FP / (common.COST_FP + common.COST_FN)}


def divide_into_intervals(X):
    """Replace each numeric value with the number of its interval (0, 1, 2...)."""
    X = X.copy()
    for column, limits in INTERVALS.items():
        if column in X.columns:
            X[column] = np.digitize(X[column], limits)
    return X.astype(int).astype("category")


class BayesianNetwork(ClassifierMixin, BaseEstimator):
    """Gives the pgmpy network the functions of a scikit-learn model
    (fit, predict_proba and predict), so that cross_validate can use it."""

    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        data = X.assign(cardio=y).astype("category")

        # Learn the graph and then the probability tables
        graph = HillClimbSearch(data).estimate(scoring_method="bic-d", show_progress=False)
        self.network_ = DiscreteBayesianNetwork(graph.edges())
        self.network_.add_nodes_from(data.columns)      # attributes without arrows
        self.network_.fit(data)
        return self

    def predict_proba(self, X):
        # Many patients have the same values: each combination is calculated once
        columns = list(X.columns)
        patients = X.drop_duplicates()
        probability = self.network_.predict_probability(patients)["cardio_1"]
        patients = patients.assign(probability=probability.values)
        p = X.merge(patients, on=columns, how="left")["probability"].values
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


folder = common.models_folder("bayesian_network")

for feature_set in common.FEATURE_SETS:
    X, y = common.load_data(feature_set)
    X = divide_into_intervals(X)

    for objective, threshold in THRESHOLDS.items():
        model = BayesianNetwork(threshold)
        results = cross_validate(model, X, y, cv=common.cv, scoring=common.scoring, error_score="raise")
        common.save_results(results, f"Bayesian network - {objective} ({feature_set} set)",
                            "bayesian_network", feature_set, objective)

    # Network trained with all the patients, to interpret it
    network = BayesianNetwork().fit(X, y).network_
    print("  Connected to cardio:", sorted(list(network.predecessors("cardio")) +
                                           list(network.successors("cardio"))))

    colors = ["orange" if node == "cardio" else "lightblue" for node in network.nodes()]
    plt.figure(figsize=(9, 8))
    nx.draw(network, nx.circular_layout(network), with_labels=True, node_color=colors,
            node_size=3500, font_size=10, arrowsize=18, edge_color="grey")
    plt.title(f"Bayesian network ({feature_set} set)")
    plt.margins(0.12)
    plt.savefig(folder / f"bayesian_network_{feature_set}_graph.png", bbox_inches="tight")
    plt.close()