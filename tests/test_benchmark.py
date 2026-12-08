"""Benchmark command-line contracts, exercised through the actual script."""

# Imperative Shell: subprocess and temporary-file integration tests.
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.benchmark

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--selections", "nan"],
        ["--accuracy", "0"],
        ["--accuracy", "nan"],
        ["--batch-size", "0"],
        ["--source-gene-copies", "0"],
        ["--source-gene-copies", "3"],
        ["--sizes", "3"],
        ["--repeats", "0"],
        ["--seed", "-1"],
    ],
)
def test_invalid_benchmark_arguments(arguments):
    """Reject invalid CLI configuration with actionable parser errors."""
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--sizes",
            "16",
            "--repeats",
            "1",
            "--solve-max-m",
            "0",
            *arguments,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout


def test_benchmark_help_and_json_output():
    """Expose CLI help and a parseable report with numerical diagnostics."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--device" in result.stdout
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--sizes",
            "16",
            "--selections",
            "0",
            "--repeats",
            "1",
            "--solve-max-m",
            "0",
            "--device",
            "cpu",
            "--quiet",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    report = json.loads(result.stdout)
    assert report["runs"][0]["M"] == 16
    assert report["config"]["device"] == "cpu"


def test_banded_sweep_uses_requested_corner_size():
    """An explicit sweep baseline can exceed the default size-dependent corner."""
    output = subprocess.check_output(
        [
            sys.executable,
            str(SCRIPT.with_name("compare_banded.py")),
            "sweep",
            "--sizes",
            "16",
            "--corner",
            "5",
            "--generations",
            "1",
        ],
        text=True,
    )
    configurations = json.loads(output)["runs"][0]["configurations"]
    assert [case["geometry"]["corner_size"] for case in configurations] == [
        5,
        8,
        5,
        5,
        5,
    ]
