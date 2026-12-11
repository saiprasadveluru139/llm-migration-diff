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


def _start_demo_http_server():
    import importlib.util
    import threading
    from http.server import HTTPServer

    specification = importlib.util.spec_from_file_location(
        "demo_http_model_server", EXAMPLES_DIRECTORY / "demo_http_model_server.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    server = HTTPServer(("127.0.0.1", 0), module.DemoModelRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_the_demo_comparison_over_http_endpoints_reports_the_same_flips(capsys):
    server = _start_demo_http_server()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        exit_code = main(
            [
                "diff",
                "--dataset",
                str(EXAMPLES_DIRECTORY / "golden_dataset.jsonl"),
                "--from-label",
                "demo-old-model",
                "--from-url",
                base_url,
                "--from-model",
                "demo-old-model",
                "--to-label",
                "demo-new-model",
                "--to-url",
                base_url,
                "--to-model",
                "demo-new-model",
                "--prices",
                str(EXAMPLES_DIRECTORY / "model_prices.json"),
            ]
        )
    finally:
        server.shutdown()
        server.server_close()
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "Cases: 5 (1 pass on both, 1 fail on both, 2 regressions, 1 improvements)" in output
    assert "user-record-json" in output


def test_giving_both_a_command_and_a_url_is_a_setup_error(tmp_path, capsys):
    arguments = diff_arguments(tmp_path, extra=("--from-url", "http://127.0.0.1:9/v1", "--from-model", "demo-old-model"))
    assert main(arguments) == 2
    assert "not both" in capsys.readouterr().err


def test_a_url_without_a_model_name_is_a_setup_error(tmp_path, capsys):
    arguments = diff_arguments(tmp_path)
    command_index = arguments.index("--from-command")
    arguments[command_index] = "--from-url"
    arguments[command_index + 1] = "http://127.0.0.1:9/v1"
    assert main(arguments) == 2
    assert "model name" in capsys.readouterr().err


def test_a_side_with_neither_command_nor_url_is_a_setup_error(tmp_path, capsys):
    arguments = diff_arguments(tmp_path)
    command_index = arguments.index("--from-command")
    del arguments[command_index : command_index + 2]
    assert main(arguments) == 2
    assert "give a command or an endpoint URL" in capsys.readouterr().err


def judge_diff_arguments(extra=()):
    return [
        "diff",
        "--dataset",
        str(EXAMPLES_DIRECTORY / "golden_dataset_with_judge.jsonl"),
        "--from-label",
        "demo-old-model",
        "--from-command",
        demo_command("demo_old_model.py"),
        "--to-label",
        "demo-new-model",
        "--to-command",
        demo_command("demo_new_model.py"),
        "--judge-label",
        "demo-judge-model",
        "--judge-command",
        demo_command("demo_judge_model.py"),
        *extra,
    ]


def test_the_judge_demo_reports_one_judge_regression(capsys):
    exit_code = main(judge_diff_arguments())
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "Cases: 2 (1 pass on both, 0 fail on both, 1 regressions, 0 improvements)" in output
    assert "[llm_judge]" in output
    assert "photosynthesis-for-a-child" in output
    assert "judge score 0.30 is below the minimum 0.70" in output


def test_the_judge_demo_against_the_old_model_alone_has_no_flips(capsys):
    arguments = judge_diff_arguments()
    arguments[arguments.index("--to-command") + 1] = demo_command("demo_old_model.py")
    assert main(arguments) == 0
    assert "No flips" in capsys.readouterr().out


def test_a_dataset_with_rubrics_but_no_judge_is_a_setup_error(capsys):
    arguments = judge_diff_arguments()
    judge_label_index = arguments.index("--judge-label")
    del arguments[judge_label_index : judge_label_index + 4]
    assert main(arguments) == 2
    assert "no judge was configured" in capsys.readouterr().err


def test_judge_options_without_a_judge_label_are_a_setup_error(capsys):
    arguments = judge_diff_arguments()
    label_index = arguments.index("--judge-label")
    del arguments[label_index : label_index + 2]
    assert main(arguments) == 2
    assert "--judge-label" in capsys.readouterr().err


def _tool_call_demo_arguments(tmp_path, new_script="demo_new_model_with_tools.py"):
    return [
        "diff",
        "--dataset",
        str(EXAMPLES_DIRECTORY / "golden_dataset_with_tool_calls.jsonl"),
        "--from-label",
        "demo-old-model",
        "--from-command",
        demo_command("demo_old_model_with_tools.py"),
        "--to-label",
        "demo-new-model",
        "--to-command",
        demo_command(new_script),
    ]


def test_the_tool_call_demo_reports_one_tool_call_regression(tmp_path, capsys):
    exit_code = main(_tool_call_demo_arguments(tmp_path))
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "Cases: 2 (1 pass on both, 0 fail on both, 1 regressions, 0 improvements)" in output
    assert "[tool_call]" in output
    assert "paris-weather-in-celsius" in output
    assert "fahrenheit" in output


def test_the_tool_call_demo_against_the_old_model_alone_has_no_flips(tmp_path, capsys):
    exit_code = main(
        _tool_call_demo_arguments(tmp_path, new_script="demo_old_model_with_tools.py")
    )
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "No flips" in output
