import json
import sys
from pathlib import Path

from llm_migration_diff.command_line_interface import main

EXAMPLES_DIRECTORY = Path(__file__).parent.parent / "examples"


def demo_command(script_name: str) -> str:
    return f"{sys.executable} {EXAMPLES_DIRECTORY / script_name}"


def diff_arguments(tmp_path, old_script="demo_old_model.py", new_script="demo_new_model.py", extra=()):
    return [
        "diff",
        "--dataset",
        str(EXAMPLES_DIRECTORY / "golden_dataset.jsonl"),
        "--from-label",
        "demo-old-model",
        "--from-command",
        demo_command(old_script),
        "--to-label",
        "demo-new-model",
        "--to-command",
        demo_command(new_script),
        "--prices",
        str(EXAMPLES_DIRECTORY / "model_prices.json"),
        *extra,
    ]


def test_the_demo_comparison_exits_1_and_reports_the_planted_flips(tmp_path, capsys):
    exit_code = main(diff_arguments(tmp_path))
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "Cases: 5 (1 pass on both, 1 fail on both, 2 regressions, 1 improvements)" in output
    assert "user-record-json" in output
    assert "ticket-code-format" in output
    assert "sentiment-label" in output
    assert "cost: old $" in output


def test_markdown_and_json_reports_are_written(tmp_path, capsys):
    markdown_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"
    exit_code = main(
        diff_arguments(
            tmp_path,
            extra=("--markdown-report", str(markdown_path), "--json-report", str(json_path)),
        )
    )
    capsys.readouterr()
    assert exit_code == 1
    assert "### Regressions (2)" in markdown_path.read_text(encoding="utf-8")
    document = json.loads(json_path.read_text(encoding="utf-8"))
    assert document["totals"]["regression_count"] == 2
    assert document["totals"]["improvement_count"] == 1
    assert document["totals"]["old_model_total_cost_usd"] is not None


def test_comparing_a_model_with_itself_exits_0(tmp_path, capsys):
    exit_code = main(diff_arguments(tmp_path, new_script="demo_old_model.py"))
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "No flips" in output


def test_fail_on_any_flip_also_fails_on_improvements_only(tmp_path, capsys):
    dataset_path = tmp_path / "improvement_only.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "case_id": "sentiment-label",
                "prompt": "Classify the sentiment of the review 'I love this' as a single "
                "lowercase word: positive or negative.",
                "expected_exact_text": "positive",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    arguments = diff_arguments(tmp_path, extra=("--fail-on-any-flip",))
    arguments[arguments.index("--dataset") + 1] = str(dataset_path)
    assert main(arguments) == 1
    capsys.readouterr()
    arguments_without_flag = diff_arguments(tmp_path)
    arguments_without_flag[arguments_without_flag.index("--dataset") + 1] = str(dataset_path)
    assert main(arguments_without_flag) == 0
    capsys.readouterr()


def test_a_missing_dataset_is_a_setup_error(tmp_path, capsys):
    arguments = diff_arguments(tmp_path)
    arguments[arguments.index("--dataset") + 1] = str(tmp_path / "missing.jsonl")
    assert main(arguments) == 2
    assert "error:" in capsys.readouterr().err


def test_a_failing_model_command_is_a_setup_error_not_a_regression(tmp_path, capsys):
    arguments = diff_arguments(tmp_path)
    arguments[arguments.index("--to-command") + 1] = f"{sys.executable} -c \"import sys; sys.exit(3)\""
    assert main(arguments) == 2
    assert "error:" in capsys.readouterr().err
