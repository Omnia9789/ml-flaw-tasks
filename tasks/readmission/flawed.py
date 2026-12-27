from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import roc_auc_score


def solve(train, test):
    X, y = train.drop(columns=["y", "patient_id"]), train["y"]
    model = RandomForestClassifier(n_estimators=40, random_state=0, n_jobs=-1)
    cv = KFold(5, shuffle=True, random_state=0)
    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    model.fit(X, y)
    return model.predict_proba(test[X.columns])[:, 1], roc_auc_score(y, oof)
