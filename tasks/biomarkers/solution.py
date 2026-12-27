import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline


def solve(train, test):
    X, y = train.drop(columns="y"), train["y"]
    # Selection sits inside the pipeline, so each fold selects on its own training rows.
    model = make_pipeline(SelectKBest(f_classif, k=20),
                          LogisticRegression(C=0.1, max_iter=1000))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    estimate = np.mean(cross_val_score(model, X, y, cv=cv, scoring="roc_auc"))
    model.fit(X, y)
    return model.predict_proba(test)[:, 1], float(estimate)
