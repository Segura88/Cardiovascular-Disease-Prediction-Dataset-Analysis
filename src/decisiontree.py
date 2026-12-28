import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import confusion_matrix

def compute_cv_cost(model, X, y, cv, cost_fn=5, cost_fp=1):
    costs = []

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        cost = cost_fn * fn + cost_fp * fp
        costs.append(cost)

    return np.mean(costs), np.std(costs)

# Load the transformed and normalized dataset
data_norm = pd.read_csv('data/processed/transformed_categorical_normalized_data.csv')
data_log = pd.read_csv('data/processed/transformed_numerical_normalized_data.csv')

# Define features and target variable
X = data_norm.drop(columns=['stroke'])
y = data_norm['stroke']

X_log = data_log.drop(columns=['stroke'])  
y_log = data_log['stroke']

#5-fold Stratified Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"accuracy": "accuracy","recall": "recall","f1": "f1","roc_auc": "roc_auc"}