#Equal for all the models

import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

# Folders
FOLDER = Path(__file__).parent.parent
RESULTS = FOLDER / "results"
for name in ["figures", "tables", "folds"]:
    (RESULTS / name).mkdir(parents=True, exist_ok=True)

# Data done same as in Altair
data = pd.read_csv(FOLDER / "data" / "cardio_train.csv", sep=";")

data = data.drop(columns="id").drop_duplicates()
data = data[data["ap_hi"].between(80, 250)]
data = data[data["ap_lo"].between(40, 160)]
data = data[data["ap_hi"] > data["ap_lo"]]
data = data[data["height"].between(120, 220)]
data = data[data["weight"] >= 40]

data["age_years"] = data["age"] / 365.25
data["bmi"] = data["weight"] / (data["height"] / 100) ** 2
data["male"] = (data["gender"] == 2).astype(int)
data = data[data["bmi"].between(15, 60)]            # left 68.507 patients