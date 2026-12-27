# Answer key (do not show to the person or model being tested)

| Task | Planted flaw | Why it inflates the estimate | Fix |
|---|---|---|---|
| readmission | Group leakage: shuffled KFold over visits | The same patient is in train and validation, so the forest recognises them from stable traits | GroupKFold on patient_id |
| demand | Temporal leakage: shuffled KFold over days | Neighbouring days reveal the slow drift, which is unavailable 300 days ahead | Forward-chaining splits with the real horizon |
| biomarkers | Selection leakage: features chosen on all rows before CV | The validation labels helped pick the features | Put selection inside the Pipeline |
