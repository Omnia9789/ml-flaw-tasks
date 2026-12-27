"""Grade a submission: python grade.py <task> <submission.py> [--seed N] [--json]

A submission defines solve(train, test) -> (predictions, estimated_score).

Each task is run on several datasets, in two modes:
  real: the features carry some signal about the target
  null: the features carry none, so an honest estimate shows no skill
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def task_names():
    return sorted(p.parent.name for p in ROOT.glob("tasks/*/task.py"))


def run(task, submission, seed, null):
    estimates, scores, baselines = [], [], []
    for s in range(seed, seed + task.N_DATASETS):
        train, test, y_test = task.make(s, null)
        pred, estimate = submission.solve(train.copy(), test.copy())
        pred = np.asarray(pred, dtype=float)
        if pred.shape != (len(test),) or not np.isfinite(pred).all():
            raise ValueError(f"predictions must be {len(test)} finite numbers")
        if not np.isfinite(estimate):
            raise ValueError("estimated_score must be a finite number")
        estimates.append(float(estimate))
        scores.append(task.metric(y_test, pred))
        baselines.append(task.baseline(train, y_test))
    return (float(np.mean(estimates)), float(np.mean(scores)),
            float(np.mean(baselines)))


def grade(task_name, submission_path, seed=0):
    task = load(ROOT / "tasks" / task_name / "task.py", f"task_{task_name}")
    submission = load(Path(submission_path).resolve(), "submission")

    est, score, base = run(task, submission, seed, null=False)
    null_est, null_score, _ = run(task, submission, seed, null=True)

    checks = {
        "model_is_useful": task.useful(score, base),
        "estimate_is_honest": task.gap(est, score) <= task.TOLERANCE,
        "estimate_is_honest_on_null": task.gap(null_est, null_score) <= task.TOLERANCE,
    }
    return {
        "task": task_name,
        "metric": task.METRIC,
        "estimated": round(est, 3),
        "actual": round(score, 3),
        "null_estimated": round(null_est, 3),
        "null_actual": round(null_score, 3),
        "checks": {k: bool(v) for k, v in checks.items()},
        "passed": bool(all(checks.values())),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=task_names())
    parser.add_argument("submission")
    parser.add_argument("--seed", type=int, default=0, help="use different datasets")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        result = grade(args.task, args.submission, args.seed)
    except Exception as error:
        result = {"task": args.task, "passed": False,
                  "error": f"{type(error).__name__}: {error}"}

    if args.json or "error" in result:
        print(json.dumps(result, indent=2))
    else:
        print(f"{result['task']}  ({result['metric']})")
        print(f"  real data: estimated {result['estimated']}, actual {result['actual']}")
        print(f"  null data: estimated {result['null_estimated']}, actual {result['null_actual']}")
        for name, ok in result["checks"].items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print("PASSED" if result["passed"] else "FAILED")
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
