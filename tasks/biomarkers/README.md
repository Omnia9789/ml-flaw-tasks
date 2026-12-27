# biomarkers

Detect a disease from 3000 gene measurements. Only 120 labelled samples are available.

Columns: g0 to g2999. Target y is 0/1.

The starting code is in `flawed.py`. It runs, but the performance it reports cannot be trusted.
Find out why and fix it.

Write `solve(train, test) -> (predictions, estimated_score)`.
Predictions are the predicted probability of y=1; estimated_score is your expected ROC AUC on `test`, made without seeing its labels.

Check it with `python grade.py biomarkers your_file.py` from the repo root.
