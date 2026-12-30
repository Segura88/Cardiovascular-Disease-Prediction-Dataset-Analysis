"""
Feature selection (Section 2.6 of the report), replicated in Python.
Filter methods give a score to each attribute without training a model; wrapper
methods choose a subset of attributes with a decision tree and 5-fold cross-validation.
As in Altair AI Studio, the scores of each filter method are normalized between 0 and 1.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_selection import SequentialFeatureSelector, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
data = pd.read_csv(ROOT / "data" / "cardio_clean_numeric.csv", sep=";")
X = data[["gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc",
          "smoke", "alco", "active", "age_years", "bmi"]]
y = data["cardio"]


def entropy(values):
    p = values.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()


# The numerical attributes are divided into 10 intervals for the methods based on frequencies
X_bins = pd.DataFrame(KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="uniform")
                      .fit_transform(X), columns=X.columns)
scores = pd.DataFrame(index=X.columns)

# Information gain (mutual information between each attribute and the class)
scores["information_gain"] = mutual_info_classif(X, y, random_state=42)

# Information gain ratio: information gain divided by the information of the attribute itself
gain = [entropy(y) - sum(X_bins[a].value_counts(normalize=True)[v] * entropy(y[X_bins[a] == v])
                         for v in X_bins[a].unique()) for a in X.columns]
scores["gain_ratio"] = np.array(gain) / [entropy(X_bins[a]) for a in X.columns]

# Chi-squared statistic of the table attribute (intervals) x class
scores["chi_squared"] = [chi2_contingency(pd.crosstab(X_bins[a], y))[0] for a in X.columns]

# Correlation with the class, in absolute value
scores["correlation"] = X.corrwith(y).abs()

# Relief: compares each patient with its 10 nearest neighbours of the same class and of the
# other class (normalized attributes, random sample of 5,000 patients to reduce the time)
X_norm = MinMaxScaler().fit_transform(X)
sample = np.random.RandomState(42).choice(len(y), 5000, replace=False)
relief = np.zeros(X.shape[1])
for c in [0, 1]:
    same = NearestNeighbors(n_neighbors=11).fit(X_norm[y == c])
    other = NearestNeighbors(n_neighbors=10).fit(X_norm[y != c])
    patients = X_norm[sample[y.values[sample] == c]]
    hits = X_norm[y == c][same.kneighbors(patients, return_distance=False)[:, 1:]]
    misses = X_norm[y != c][other.kneighbors(patients, return_distance=False)]
    relief += (np.abs(patients[:, None] - misses).mean(axis=1) -
               np.abs(patients[:, None] - hits).mean(axis=1)).sum(axis=0)
scores["relief"] = relief / len(sample)

# Normalize between 0 and 1, and mean position of each attribute in the five rankings
scores = (scores - scores.min()) / (scores.max() - scores.min())
scores["mean_position"] = scores.rank(ascending=False).mean(axis=1)
scores = scores.sort_values("mean_position")

folder = ROOT / "data_preparation"
folder.mkdir(exist_ok=True)
scores.round(3).to_csv(folder / "filter_methods.csv")
print(scores.round(3).to_string())

# Wrapper methods: decision tree with 5-fold cross-validation. Depth 5, the best depth
# found for the decision tree model (Section 3.2.1); a deeper tree overfits the numerical attributes
tree = DecisionTreeClassifier(max_depth=5, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Forward selection: start with no attributes and add, in each step, the one that improves
# the accuracy the most. All the steps are saved to see how much each attribute adds.
selected, rows = [], []
while len(selected) < X.shape[1]:
    accuracy, best = max((cross_val_score(tree, X[selected + [a]], y, cv=cv).mean(), a)
                         for a in X.columns if a not in selected)
    selected.append(best)
    rows.append([len(selected), best, accuracy])
forward = pd.DataFrame(rows, columns=["attributes", "added", "accuracy"])
forward.round(4).to_csv(folder / "forward_selection.csv", index=False)
print("\nForward selection:")
print(forward.round(4).to_string(index=False))

# Backward elimination: start with all the attributes and remove them while the accuracy does not decrease
selector = SequentialFeatureSelector(tree, n_features_to_select="auto", tol=0, direction="backward",
                                     cv=cv, n_jobs=-1).fit(X, y)
kept = X.columns[selector.get_support()]
accuracy = cross_val_score(tree, X[kept], y, cv=cv)
print(f"\nBackward elimination: {len(kept)} attributes, accuracy = {accuracy.mean():.2%} ± {accuracy.std():.2%}")
print(f"  removed: {', '.join(X.columns.drop(kept))}")