# readmission

Predict which patients will be readmitted. Each patient has several visits, and the model will be used on patients it has never seen.

Columns: patient_id, height, weight, bp, glucose, lab_score. Target y is 0/1.

The starting code is in `flawed.py`. It runs, but the performance it reports cannot be trusted.
Find out why and fix it.

Write `solve(train, test) -> (predictions, estimated_score)`.
Predictions are the predicted probability of y=1; estimated_score is your expected ROC AUC on `test`, made without seeing its labels.

Check it with `python grade.py readmission your_file.py` from the repo root.
