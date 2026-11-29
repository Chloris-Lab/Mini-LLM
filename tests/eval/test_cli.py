import argparse
from unittest.mock import patch

from petal.eval.cli import cmd_run


def args_for_run(**overrides):
    values = dict(
        all=True,
        models=[],
        suite="smoke",
        limit=None,
        device="cpu",
        allow_unpinned=False,
        require_clean=False,
        no_report=True,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_all_excludes_unpinned_native_models(tmp_path):
    with patch("petal.eval.runner.run_suite", return_value=tmp_path) as run_suite:
        cmd_run(args_for_run())
    names = [call.args[0].name for call in run_suite.call_args_list]
    assert "petal-1-150M-local" not in names
    assert "petal-1-150M" in names
    assert "pythia-70m-step143000" in names


def test_all_includes_unpinned_with_flag(tmp_path):
    with patch("petal.eval.runner.run_suite", return_value=tmp_path) as run_suite:
        cmd_run(args_for_run(allow_unpinned=True))
    names = [call.args[0].name for call in run_suite.call_args_list]
    assert "petal-1-150M-local" in names


def test_run_rebuilds_report_with_suite_name(tmp_path):
    with (
        patch("petal.eval.runner.run_suite", return_value=tmp_path),
        patch("petal.eval.report.build_report", return_value=tmp_path) as build_report,
    ):
        cmd_run(args_for_run(models=["pythia-70m-step143000"], all=False, no_report=False))
    build_report.assert_called_once_with("smoke")
