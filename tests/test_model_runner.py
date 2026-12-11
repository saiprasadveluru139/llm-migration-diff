import json
import sys

import pytest

from llm_migration_diff.model_runner import (
    ToolCall,
    CallableModelRunner,
    CommandModelRunner,
    ModelResponse,
    ModelRunnerError,
)


def test_callable_runner_accepts_plain_strings():
    runner = CallableModelRunner("fake", lambda prompt: f"answer to {prompt}")
    response = runner.run_prompt("question")
    assert response.response_text == "answer to question"
    assert response.input_token_count is None
    assert response.latency_milliseconds >= 0


def test_callable_runner_keeps_reported_usage_but_measures_its_own_latency():
    runner = CallableModelRunner(
        "fake",
        lambda prompt: ModelResponse(
            response_text="ok", input_token_count=11, output_token_count=3,
            latency_milliseconds=999999.0,
        ),
    )
    response = runner.run_prompt("question")
    assert response.input_token_count == 11
    assert response.output_token_count == 3
    assert response.latency_milliseconds < 999999.0


def test_callable_runner_wraps_exceptions():
    def broken(prompt):
        raise RuntimeError("provider is down")

    runner = CallableModelRunner("broken-model", broken)
    with pytest.raises(ModelRunnerError, match="provider is down"):
        runner.run_prompt("question")


def _command_for(script_body: str) -> str:
    return f'{sys.executable} -c "{script_body}"'


def test_command_runner_treats_plain_stdout_as_the_response():
    runner = CommandModelRunner(
        "echo-model",
        _command_for("import sys; print('echo: ' + sys.stdin.read())"),
    )
    response = runner.run_prompt("hello")
    assert response.response_text == "echo: hello"
    assert response.output_token_count is None


def test_command_runner_reads_the_json_envelope(tmp_path):
    envelope = json.dumps(
        {"response_text": "structured answer", "input_token_count": 9, "output_token_count": 4}
    )
    script_path = tmp_path / "envelope_model.py"
    script_path.write_text(
        "import sys\nsys.stdin.read()\nprint(" + repr(envelope) + ")\n", encoding="utf-8"
    )
    runner = CommandModelRunner("envelope-model", f"{sys.executable} {script_path}")
    response = runner.run_prompt("hello")
    assert response.response_text == "structured answer"
    assert response.input_token_count == 9
    assert response.output_token_count == 4


def test_command_runner_reports_a_nonzero_exit():
    runner = CommandModelRunner(
        "failing-model",
        _command_for("import sys; sys.stderr.write('bad key'); sys.exit(3)"),
    )
    with pytest.raises(ModelRunnerError, match="exited with code 3"):
        runner.run_prompt("hello")


def test_command_runner_reports_a_missing_command():
    runner = CommandModelRunner("missing-model", "definitely-not-a-real-command-xyz --flag")
    with pytest.raises(ModelRunnerError, match="command not found"):
        runner.run_prompt("hello")


def test_command_runner_reads_tool_calls_from_the_json_envelope(tmp_path):
    envelope = json.dumps(
        {
            "response_text": "Checking the weather now.",
            "tool_calls": [
                {"tool_name": "get_weather", "arguments": {"city": "Paris", "units": "celsius"}},
                {"tool_name": "get_time", "arguments": "city=Paris"},
                {"arguments": {"ignored": True}},
                "not-an-object",
            ],
        }
    )
    script_path = tmp_path / "tool_model.py"
    script_path.write_text(
        "import sys\nsys.stdin.read()\nprint(" + repr(envelope) + ")\n", encoding="utf-8"
    )
    runner = CommandModelRunner("tool-model", f"{sys.executable} {script_path}")
    response = runner.run_prompt("weather in Paris?")
    assert [tool_call.tool_name for tool_call in response.tool_calls] == [
        "get_weather",
        "get_time",
    ]
    assert '"city": "Paris"' in response.tool_calls[0].arguments_text
    assert response.tool_calls[1].arguments_text == "city=Paris"


def test_callable_runner_keeps_tool_calls_from_a_model_response():
    runner = CallableModelRunner(
        "fake",
        lambda prompt: ModelResponse(
            response_text="ok",
            tool_calls=(ToolCall(tool_name="search", arguments_text='{"query": "x"}'),),
        ),
    )
    response = runner.run_prompt("question")
    assert response.tool_calls[0].tool_name == "search"


def test_conversation_sends_transcripts_and_aggregates_turns():
    received_prompts = []

    def answer(prompt):
        received_prompts.append(prompt)
        return ModelResponse(
            response_text=f"answer {len(received_prompts)}",
            input_token_count=10,
            output_token_count=2,
        )

    runner = CallableModelRunner("fake", answer)
    response = runner.run_conversation(("first question", "second question"))
    assert received_prompts[0] == "User: first question"
    assert received_prompts[1] == "User: first question\nAssistant: answer 1\nUser: second question"
    assert response.response_text == "answer 2"
    assert response.response_texts_by_turn == ("answer 1", "answer 2")
    assert response.input_token_count == 20
    assert response.output_token_count == 4


def test_conversation_usage_is_unknown_when_any_turn_is_unknown():
    runner = CallableModelRunner("fake", lambda prompt: "plain answer")
    response = runner.run_conversation(("one", "two"))
    assert response.input_token_count is None
    assert response.response_texts_by_turn == ("plain answer", "plain answer")


def test_single_turn_conversation_is_a_plain_run_prompt():
    received_prompts = []
    runner = CallableModelRunner(
        "fake", lambda prompt: received_prompts.append(prompt) or "answer"
    )
    response = runner.run_conversation(("only question",))
    assert received_prompts == ["only question"]
    assert response.response_text == "answer"
