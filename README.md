# ML flaw tasks

**Can you spot why a good-looking score is wrong?**

Three small machine learning tasks. Each comes with starting code that runs without errors
but reports a misleading score, plus a reference solution and an automated grader.
All data is synthetic and generated on the fly, so there is nothing to download.

![Reported score compared with actual score, flawed code and solution](images/results.png)

## Tasks

| Task | What you build |
|---|---|
| [readmission](tasks/readmission/README.md) | Predict readmission for patients the model has never seen |
| [demand](tasks/demand/README.md) | Forecast daily demand for the next 300 days |
| [biomarkers](tasks/biomarkers/README.md) | Detect a disease from 3000 genes and 120 samples |

## Quick start

Requires Python 3.11 or newer.

    git clone https://github.com/Omnia9789/ml-flaw-tasks.git
    cd ml-flaw-tasks
    pip install -r requirements.txt
    python grade.py demand tasks/demand/flawed.py      # FAILED
    python grade.py demand tasks/demand/solution.py    # PASSED
    pytest

`--seed N` grades on different datasets and `--json` prints machine-readable output.
The exit code is 0 on pass and 1 on fail. Grading takes from seconds to a few minutes.

## Example runs

These images are generated from real grader output. You can replace them with your own
screenshots in `images/`, keeping the same file names. Exact numbers may differ
slightly between library versions.

<details>
<summary>Show the output (this reveals which code passes)</summary>

### readmission
![readmission: flawed code fails, solution passes](images/readmission.png)

### demand
![demand: flawed code fails, solution passes](images/demand.png)

### biomarkers
![biomarkers: flawed code fails, solution passes](images/biomarkers.png)

</details>

## Layout

    grade.py
    tasks/<name>/README.md    prompt for the solver
    tasks/<name>/task.py      data generator, metric, thresholds
    tasks/<name>/flawed.py    starting code with the flaw
    tasks/<name>/solution.py  reference solution
    ANSWERS.md                what each flaw is
    tests/test_grader.py

## How grading works

The grader checks behaviour, not source code, so any valid fix passes.

1. `model_is_useful`: predictions on held-out data beat a set bar.
2. `estimate_is_honest`: the reported score is close to the real held-out score.
3. `estimate_is_honest_on_null`: the same, on data where the features carry no signal.
   A leaky pipeline still reports skill there.

Scores are averaged over 8 to 20 generated datasets. Because data is random, a correct
solution can occasionally miss a tolerance.

## Using it to test a person or a model

Give them only the task's `README.md`, `flawed.py` and a way to submit.
Submissions run in the grader's process and could read `task.py` or regenerate test labels,
so for untrusted solvers run grading in a separate sandbox with a private `--seed`.
This repo does not provide that isolation. Only run submissions you are willing to execute.
