import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

FEATURES = ["price", "promo"]


def solve(train, test):
    X, y = train[FEATURES], train["y"]
    errors = []
    # Each fold forecasts a block as long as the real horizon, from the past only.
    for past, future in TimeSeriesSplit(n_splits=4, test_size=len(test)).split(X):
        model = LinearRegression().fit(X.iloc[past], y.iloc[past])
        errors.append(mean_absolute_error(y.iloc[future], model.predict(X.iloc[future])))
    model = LinearRegression().fit(X, y)
    return model.predict(test[FEATURES]), float(np.mean(errors))
