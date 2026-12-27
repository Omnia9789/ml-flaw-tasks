from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score


def solve(train, test):
    X, y = train.drop(columns=["y", "patient_id"]), train["y"]
    model = LogisticRegression(C=0.1)
    oof = cross_val_predict(model, X, y, cv=GroupKFold(5),
                            groups=train["patient_id"], method="predict_proba")[:, 1]
    model.fit(X, y)
    return model.predict_proba(test[X.columns])[:, 1], roc_auc_score(y, oof)
