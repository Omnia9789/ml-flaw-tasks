from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error


def solve(train, test):
    X, y = train.drop(columns="y"), train["y"]
    model = RandomForestRegressor(n_estimators=40, min_samples_leaf=3,
                                  random_state=0, n_jobs=-1)
    cv = KFold(5, shuffle=True, random_state=0)
    oof = cross_val_predict(model, X, y, cv=cv)
    model.fit(X, y)
    return model.predict(test), mean_absolute_error(y, oof)
