from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score


def solve(train, test):
    X, y = train.drop(columns="y"), train["y"]
    selector = SelectKBest(f_classif, k=20).fit(X, y)
    model = LogisticRegression(max_iter=1000)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    oof = cross_val_predict(model, selector.transform(X), y, cv=cv,
                            method="predict_proba")[:, 1]
    model.fit(selector.transform(X), y)
    return model.predict_proba(selector.transform(test))[:, 1], roc_auc_score(y, oof)
