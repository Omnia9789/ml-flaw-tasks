# demand

Forecast daily demand for the 300 days that follow the training data.

Columns: day, price, promo. Target y is units of demand. Price and promo are known in advance.

The starting code is in `flawed.py`. It runs, but the performance it reports cannot be trusted.
Find out why and fix it.

Write `solve(train, test) -> (predictions, estimated_score)`.
Predictions are the predicted demand; estimated_score is your expected mean absolute error on `test`, made without seeing its labels.

Check it with `python grade.py demand your_file.py` from the repo root.
