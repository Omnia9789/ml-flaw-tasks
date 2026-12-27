"""Disease detection from 3000 gene measurements on 120 samples."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METRIC = "ROC AUC"
TOLERANCE = 0.12
N_DATASETS = 8
N_FEATURES, N_INFORMATIVE = 3000, 10


def make(seed, null):
    rng = np.random.default_rng([3, seed])
    n_train, n_test = 120, 1000
    y = rng.integers(0, 2, n_train + n_test)
    X = rng.normal(size=(len(y), N_FEATURES))
    if not null:
        X[:, :N_INFORMATIVE] += 0.7 * y[:, None]
    X = X[:, rng.permutation(N_FEATURES)]
    frame = pd.DataFrame(X, columns=[f"g{i}" for i in range(N_FEATURES)])
    train = frame.iloc[:n_train].copy()
    train["y"] = y[:n_train]
    return train, frame.iloc[n_train:].reset_index(drop=True), y[n_train:]


def metric(y, pred):
    return roc_auc_score(y, pred)


def baseline(train, y_test):
    return 0.5


def useful(score, base):
    return score >= 0.70


def gap(estimate, actual):
    return abs(estimate - actual)
