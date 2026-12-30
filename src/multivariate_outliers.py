"""
Multivariate outliers (Mahalanobis distance): figure of the possible outliers and
accuracy of the decision tree when it is trained with and without them.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, ttest_rel
from sklearn.tree import DecisionTreeClassifier

import common

X, y = common.load_data("complete")

# Squared Mahalanobis distance with the four numeric attributes
numeric = X[["age_years", "bmi", "ap_hi", "ap_lo"]]
difference = numeric - numeric.mean()
inverse = np.linalg.inv(np.cov(numeric, rowvar=False))
d2 = np.sum(difference.values @ inverse * difference.values, axis=1)
outlier = d2 > chi2.ppf(0.99, df=4)
print(f"Possible outliers: {outlier.sum()} ({outlier.mean():.1%})")

# Figure of the possible outliers
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, a, b in [(axes[0], "ap_hi", "ap_lo"), (axes[1], "bmi", "ap_hi")]:
    ax.scatter(X[a][~outlier], X[b][~outlier], s=4, color="lightgrey", label="Other patients")
    ax.scatter(X[a][outlier], X[b][outlier], s=6, color="firebrick", label="Possible multivariate outliers")
    ax.set_xlabel(a)
    ax.set_ylabel(b)
    ax.legend()
fig.tight_layout()
folder = common.ROOT / "data_preparation"
fig.savefig(folder / "multivariate_outliers.png", dpi=150)
plt.close(fig)

# Decision tree trained with and without the outliers, evaluated with all the patients of each fold
with_outliers, without_outliers = [], []
for train, validation in common.cv.split(X, y):
    tree = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree.fit(X.iloc[train], y.iloc[train])
    with_outliers.append(tree.score(X.iloc[validation], y.iloc[validation]))
    train = train[~outlier[train]]
    tree.fit(X.iloc[train], y.iloc[train])
    without_outliers.append(tree.score(X.iloc[validation], y.iloc[validation]))
print(f"Accuracy with the outliers: {np.mean(with_outliers):.2%}")
print(f"Accuracy without the outliers: {np.mean(without_outliers):.2%}")
print(f"Paired t-test: p = {ttest_rel(with_outliers, without_outliers).pvalue:.3f}")