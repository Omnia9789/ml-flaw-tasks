"""Daily demand forecasting: the test set is the period right after training."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

METRIC = "mean absolute error, lower is better"
TOLERANCE = 0.25
N_DATASETS = 20
N_TRAIN, HORIZON = 1500, 300


def make(seed, null):
    rng = np.random.default_rng([2, seed])
    n = N_TRAIN + HORIZON
    drift = np.zeros(n)                    # slow, persistent, unobserved
    drift[0] = rng.normal(0, 5)
    for t in range(1, n):
        drift[t] = 0.98 * drift[t - 1] + rng.normal(0, 1)
    price = rng.uniform(5, 15, n)
    promo = (rng.random(n) < 0.2).astype(int)
    effect = 0 if null else -2.0 * (price - 10) + 10 * promo
    y = 100 + drift + effect + rng.normal(0, 2, n)
    frame = pd.DataFrame({"day": np.arange(n), "price": price, "promo": promo})
    train = frame.iloc[:N_TRAIN].copy()
    train["y"] = y[:N_TRAIN]
    return train, frame.iloc[N_TRAIN:].reset_index(drop=True), y[N_TRAIN:]


def metric(y, pred):
    return mean_absolute_error(y, pred)


def baseline(train, y_test):
    return mean_absolute_error(y_test, np.full(len(y_test), train["y"].mean()))


def useful(score, base):
    return score <= 0.85 * base


def gap(estimate, actual):
    return abs(estimate - actual) / actual
