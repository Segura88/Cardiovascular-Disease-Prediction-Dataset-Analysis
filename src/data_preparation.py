"""
Data preparation (Section 2 of the report), replicated in Python.
The same steps were done first in Altair AI Studio; at the end, the result is
compared with the file exported from Altair (data/cardio_clean_numeric.csv).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
data = pd.read_csv(ROOT / "data" / "cardio_train.csv", sep=";")
print(f"Original data: {len(data)} records")

# 2.1 Descriptive statistics
folder = ROOT / "data_preparation"
folder.mkdir(exist_ok=True)
data.describe().T.to_csv(folder / "descriptive_statistics.csv")

# 2.2.1 Missing values and duplicates (same values in every attribute except id)
print(f"Missing values: {data.isna().sum().sum()}")
duplicated = data.drop(columns="id").duplicated()
data = data[~duplicated]
print(f"Duplicates removed: {duplicated.sum()} -> {len(data)} records")
attributes = data.columns.drop(["id", "cardio"])
print(f"Pairs with the same attributes but a different diagnosis: {data.duplicated(subset=attributes).sum()}")

# 2.2.2 Impossible values
removed = data
data = data[data["ap_hi"].between(80, 250) & data["ap_lo"].between(40, 160) & (data["ap_lo"] < data["ap_hi"])]
print(f"Blood pressure filter: {len(removed) - len(data)} removed")
before = len(data)
data = data[data["height"].between(120, 220)]
print(f"Height filter: {before - len(data)} removed")
before = len(data)
data = data[data["weight"] >= 40]
print(f"Weight filter: {before - len(data)} removed -> {len(data)} records")

# 2.3.1 New attributes and 2.2.3 inconsistent combinations (BMI)
data = data.assign(age_years=data["age"] / 365.25,
                   bmi=data["weight"] / (data["height"] / 100) ** 2).drop(columns="age")
before = len(data)
data = data[data["bmi"].between(15, 60)]
print(f"BMI filter: {before - len(data)} removed -> {len(data)} records")

# 2.2.4 Removed records and class balance
original = pd.read_csv(ROOT / "data" / "cardio_train.csv", sep=";")
removed_ids = ~original["id"].isin(data["id"])
print(f"Total removed: {removed_ids.sum()} ({removed_ids.mean():.2%}), "
      f"{original.loc[removed_ids, 'cardio'].sum()} of them with the disease")
print(f"Healthy: {(data['cardio'] == 0).sum()}, disease: {(data['cardio'] == 1).sum()}")

# 2.3.2 Categorical encoding: gender 1 = woman, 2 = man -> Female = 1, Male = 0
data["gender"] = (data["gender"] == 1).astype(int)

# 2.2.5 Multivariate outliers: Mahalanobis distance with age, BMI and both pressures
X = data[["age_years", "bmi", "ap_hi", "ap_lo"]]
difference = X - X.mean()
inverse = np.linalg.inv(np.cov(X, rowvar=False))
d2 = np.sum(difference.values @ inverse * difference.values, axis=1)
outlier = d2 > chi2.ppf(0.99, df=4)
print(f"Mahalanobis: limit {chi2.ppf(0.99, df=4):.2f}, {outlier.sum()} possible outliers ({outlier.mean():.1%}); "
      f"disease {data['cardio'][outlier].mean():.1%} vs {data['cardio'][~outlier].mean():.1%} in the rest")

# Second check: average distance to the 10 nearest neighbours (normalized attributes)
X_scaled = StandardScaler().fit_transform(X)
distances, _ = NearestNeighbors(n_neighbors=11).fit(X_scaled).kneighbors(X_scaled)
isolated = data.iloc[np.argsort(distances[:, 1:].mean(axis=1))[::-1][:3]]
print("Most isolated patients:")
print(isolated[["bmi", "ap_hi", "ap_lo"]].round(1).to_string(index=False))

# 2.5.1 Correlation (Pearson) and correlation of each attribute with the class
data.drop(columns="id").corr().round(2).to_csv(folder / "correlation_matrix.csv")
with_class = data.drop(columns=["id", "cardio"]).corrwith(data["cardio"]).abs().sort_values(ascending=False)
print("Absolute correlation with cardio:")
print(with_class.round(2).to_string())

# 2.5.2 Linearity: straight line for weight -> BMI and ap_hi -> ap_lo, and a curve for the pressures
for x, y in [("weight", "bmi"), ("ap_hi", "ap_lo")]:
    line = LinearRegression().fit(data[[x]], data[y])
    print(f"{y} = {line.coef_[0]:.3f} * {x} + {line.intercept_:.2f}, R2 = {line.score(data[[x]], data[y]):.2f}")
curve_x = PolynomialFeatures(2).fit_transform(data[["ap_hi"]])
curve = LinearRegression().fit(curve_x, data["ap_lo"])
print(f"ap_lo with a second-degree curve: R2 = {curve.score(curve_x, data['ap_lo']):.3f}")

# Comparison with the file exported from Altair AI Studio
altair = pd.read_csv(ROOT / "data" / "cardio_clean_numeric.csv", sep=";")
altair = altair[data.columns].sort_values("id").reset_index(drop=True)
python = data.sort_values("id").reset_index(drop=True)
same = len(altair) == len(python) and np.allclose(altair.astype(float), python.astype(float))
print(f"Same records and values as the Altair file: {same}")
data.to_csv(folder / "cardio_clean_python.csv", sep=";", index=False)