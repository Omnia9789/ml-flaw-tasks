import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import grade  # noqa: E402

TASKS = grade.task_names()


@pytest.mark.parametrize("task", TASKS)
def test_solution_passes(task):
    assert grade.grade(task, ROOT / "tasks" / task / "solution.py")["passed"]


@pytest.mark.parametrize("task", TASKS)
def test_flaw_is_caught(task):
    result = grade.grade(task, ROOT / "tasks" / task / "flawed.py")
    assert not result["passed"]
    assert result["checks"]["model_is_useful"]  # the flaw is in the estimate
    assert not result["checks"]["estimate_is_honest_on_null"]


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("estimate", [0.5, 0.75, 4.5])
def test_useless_model_fails(task, estimate, tmp_path):
    path = tmp_path / "cheat.py"
    path.write_text("import numpy as np\n"
                    "def solve(train, test):\n"
                    f"    return np.zeros(len(test)), {estimate}\n")
    assert not grade.grade(task, path)["passed"]
