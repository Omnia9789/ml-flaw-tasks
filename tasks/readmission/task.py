"""Patient readmission: several visits per patient, test patients are all new."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METRIC = "ROC AUC"
TOLERANCE = 0.08
N_DATASETS = 8


def _patients(rng, n, first_id, null):
    visits = 8
    body = rng.normal(size=(n, 4))        # stable traits, nearly unique per patient
    severity = rng.normal(size=n)
    logit = 0.0 if null else 2.0 * severity
    label = rng.random(n) < 1 / (1 + np.exp(-logit * np.ones(n)))
    pid = np.repeat(np.arange(first_id, first_id + n), visits)
    frame = pd.DataFrame(np.repeat(body, visits, axis=0)
                         + rng.normal(0, 0.05, (n * visits, 4)),
                         columns=["height", "weight", "bp", "glucose"])
    frame["lab_score"] = np.repeat(severity, visits) + rng.normal(0, 1, n * visits)
    frame.insert(0, "patient_id", pid)
    return frame, np.repeat(label.astype(int), visits)


def make(seed, null):
    rng = np.random.default_rng([1, seed])
    train, y = _patients(rng, 250, 0, null)
    test, y_test = _patients(rng, 600, 10_000, null)
    train["y"] = y
    return train, test, y_test


def metric(y, pred):
    return roc_auc_score(y, pred)


def baseline(train, y_test):
    return 0.5


def useful(score, base):
    return score >= 0.65


def gap(estimate, actual):
    return abs(estimate - actual)
