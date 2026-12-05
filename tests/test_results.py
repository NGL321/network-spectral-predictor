"""Results on disk: provenance (the code version a run records), and checking a rerun against a run."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from nsp import results, study

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "tools" / "compare_runs.py")
compare_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_runs)


def test_a_run_written_outside_the_repository_records_the_code_that_ran(tmp_path):
    """The version comes from the package's own repository, not from wherever the results are written (a rerun into a
    scratch folder used to record 'unknown')."""
    if results.git_version(results._PACKAGE) == "unknown":
        pytest.skip("nsp is not running from a git checkout")
    out = results.save_run(tmp_path / "e" / "seed-0", {"x": 1.0}, None, {"k": 1})
    meta = json.loads((out / "meta.json").read_text())
    assert meta["code"] == results.AT_START != "unknown"
    assert meta["code"].split("+")[0] == results.git_version(ROOT).split("+")[0]
    assert ("torch" in meta) == ("torch" in sys.modules)


def _run(root, metrics, arrays=None):
    out = results.save_run(Path(root) / "e" / "seed-0", metrics, arrays, {})
    return out


def test_a_rerun_is_compared_number_by_number_and_its_check_is_recorded(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    m = {"rows": [{"score": 0.25, "count": 9512, "name": "x"}, {"score": float("inf"), "count": 3, "name": "y"}]}
    _run(a, m, {"curve": np.linspace(0, 1, 5)})
    m2 = json.loads(json.dumps(m))
    m2["rows"][0]["score"] = 0.25 * (1 + 1e-12)      # a last-digit difference
    m2["rows"][0]["count"] = 101                      # a difference known in advance
    m2["rows"][1]["score"] = "inf"                    # the results store infinities as strings
    _run(b, m2, {"curve": np.linspace(0, 1, 5)})

    c = compare_runs.compare(a, b, "e", 0, 1e-9)
    assert c["numbers"] == 4 + 5 and c["identical"] == 7 and c["over"][0][0] == "metrics/rows[0]/count"
    c = compare_runs.compare(a, b, "e", 0, 1e-9, expect=[r"/count$"])
    assert c["numbers"] == 2 + 5 and c["identical"] == 6 and not c["over"]
    assert c["expected"] == {"numbers": 2, "identical": 1, "differ": ["metrics/rows[0]/count"]}
    assert 0 < c["max_rel"] < 1e-11

    path = compare_runs.record(a, b, "e", 0, c, 1e-9, "abc1234", "counts fixed since", [r"/count$"])
    run = results.load_run(path.parent)
    assert run["reproduced"]["rerun_at"] == "abc1234"
    line = study.reproduced(run["reproduced"])
    assert line.startswith("at `abc1234`") and "6 of 7 numbers identical" in line and "counts fixed since" in line
    assert study.reproduced(None) == ""
