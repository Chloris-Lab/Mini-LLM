import argparse
from unittest.mock import patch

from mini_llm.eval.cli import cmd_run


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
    with patch("mini_llm.eval.runner.run_suite", return_value=tmp_path) as run_suite:
        cmd_run(args_for_run())
    names = [call.args[0].name for call in run_suite.call_args_list]
    assert "petal-1-150M-local" not in names
    assert "petal-1-150M" in names
    assert "pythia-70m-step143000" in names


def test_all_includes_unpinned_with_flag(tmp_path):
    with patch("mini_llm.eval.runner.run_suite", return_value=tmp_path) as run_suite:
        cmd_run(args_for_run(allow_unpinned=True))
    names = [call.args[0].name for call in run_suite.call_args_list]
    assert "petal-1-150M-local" in names
