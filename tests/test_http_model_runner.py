import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_migration_diff.http_model_runner import HttpModelRunner
from llm_migration_diff.model_runner import ModelRunnerError


def _chat_completion_body(response_text="the answer", usage=None):
    document = {
        "choices": [{"message": {"role": "assistant", "content": response_text}}]
    }
    if usage is not None:
        document["usage"] = usage
    return json.dumps(document).encode("utf-8")


def _recording_transport(captured_requests, response_body, status_code=200):
    def transport(method, url, headers, request_body, timeout_seconds):
        captured_requests.append(
            {
                "method": method,
                "url": url,
                "headers": headers,
                "request_body": request_body,
                "timeout_seconds": timeout_seconds,
            }
        )
        return status_code, response_body

    return transport


def test_http_runner_posts_an_openai_compatible_chat_request():
    captured_requests = []
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1/",
        "model-name-1",
        transport=_recording_transport(
            captured_requests,
            _chat_completion_body(usage={"prompt_tokens": 12, "completion_tokens": 5}),
        ),
    )
    response = runner.run_prompt("What is the ticket code?")
    assert response.response_text == "the answer"
    assert response.input_token_count == 12
    assert response.output_token_count == 5
    assert response.latency_milliseconds >= 0
    (request,) = captured_requests
    assert request["method"] == "POST"
    assert request["url"] == "https://provider.example/v1/chat/completions"
    assert request["headers"]["Content-Type"] == "application/json"
    assert "Authorization" not in request["headers"]
    sent_body = json.loads(request["request_body"].decode("utf-8"))
    assert sent_body == {
        "model": "model-name-1",
        "messages": [{"role": "user", "content": "What is the ticket code?"}],
    }


def test_http_runner_sends_the_api_key_from_the_named_environment_variable(monkeypatch):
    monkeypatch.setenv("MIGRATION_DIFF_TEST_KEY", "test-key-value")
    captured_requests = []
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1",
        "model-name-1",
        api_key_environment_variable="MIGRATION_DIFF_TEST_KEY",
        transport=_recording_transport(captured_requests, _chat_completion_body()),
    )
    runner.run_prompt("hello")
    (request,) = captured_requests
    assert request["headers"]["Authorization"] == "Bearer test-key-value"


def test_http_runner_fails_before_calling_when_the_key_variable_is_unset(monkeypatch):
    monkeypatch.delenv("MIGRATION_DIFF_MISSING_KEY", raising=False)
    captured_requests = []
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1",
        "model-name-1",
        api_key_environment_variable="MIGRATION_DIFF_MISSING_KEY",
        transport=_recording_transport(captured_requests, _chat_completion_body()),
    )
    with pytest.raises(ModelRunnerError, match="MIGRATION_DIFF_MISSING_KEY"):
        runner.run_prompt("hello")
    assert captured_requests == []


def test_http_runner_reports_a_non_success_status_with_the_body_excerpt():
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1",
        "model-name-1",
        transport=_recording_transport(
            [], b'{"error": "unknown model"}', status_code=404
        ),
    )
    with pytest.raises(ModelRunnerError, match="HTTP 404"):
        runner.run_prompt("hello")


def test_http_runner_reports_a_response_with_no_choices():
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1",
        "model-name-1",
        transport=_recording_transport([], b"{}"),
    )
    with pytest.raises(ModelRunnerError, match="no choices"):
        runner.run_prompt("hello")


def test_http_runner_reports_a_non_json_response():
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1",
        "model-name-1",
        transport=_recording_transport([], b"not json at all"),
    )
    with pytest.raises(ModelRunnerError, match="not valid JSON"):
        runner.run_prompt("hello")


def test_http_runner_keeps_unknown_usage_unknown():
    runner = HttpModelRunner(
        "local-model",
        "http://localhost:11434/v1",
        "local-model-name",
        transport=_recording_transport([], _chat_completion_body()),
    )
    response = runner.run_prompt("hello")
    assert response.input_token_count is None
    assert response.output_token_count is None


def test_http_runner_joins_text_content_parts():
    body = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "first "},
                            {"type": "text", "text": "second"},
                        ]
                    }
                }
            ]
        }
    ).encode("utf-8")
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1",
        "model-name-1",
        transport=_recording_transport([], body),
    )
    assert runner.run_prompt("hello").response_text == "first second"


def test_http_runner_rejects_an_empty_endpoint_or_model_name():
    with pytest.raises(ModelRunnerError, match="endpoint base URL"):
        HttpModelRunner("broken", "  ", "model-name-1")
    with pytest.raises(ModelRunnerError, match="model name"):
        HttpModelRunner("broken", "https://provider.example/v1", " ")


class _FakeProviderHandler(BaseHTTPRequestHandler):
    received_authorization_headers = []

    def do_POST(self):
        request_length = int(self.headers.get("Content-Length", "0"))
        request_body = json.loads(self.rfile.read(request_length).decode("utf-8"))
        type(self).received_authorization_headers.append(
            self.headers.get("Authorization")
        )
        response_body = _chat_completion_body(
            response_text=f"answer from {request_body['model']}",
            usage={"prompt_tokens": 7, "completion_tokens": 3},
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def log_message(self, format_string, *arguments):
        pass


def test_http_runner_against_a_real_local_http_server():
    _FakeProviderHandler.received_authorization_headers = []
    server = HTTPServer(("127.0.0.1", 0), _FakeProviderHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        runner = HttpModelRunner(
            "local-server-model",
            f"http://127.0.0.1:{server.server_address[1]}/v1",
            "stand-in-model",
        )
        response = runner.run_prompt("hello")
    finally:
        server.shutdown()
        server.server_close()
    assert response.response_text == "answer from stand-in-model"
    assert response.input_token_count == 7
    assert response.output_token_count == 3
    assert _FakeProviderHandler.received_authorization_headers == [None]


def test_http_runner_reads_tool_calls_from_the_response_message():
    body = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Looking it up.",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Paris"}',
                                },
                            },
                            {"type": "function", "function": {"arguments": "{}"}},
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 3},
        }
    ).encode("utf-8")
    runner = HttpModelRunner(
        "hosted-model",
        "https://provider.example/v1",
        "model-name-1",
        transport=_recording_transport([], body),
    )
    response = runner.run_prompt("weather in Paris?")
    assert [tool_call.tool_name for tool_call in response.tool_calls] == ["get_weather"]
    assert response.tool_calls[0].arguments_text == '{"city": "Paris"}'


def test_http_conversation_sends_the_full_message_history_on_each_turn():
    captured_requests = []
    answers = iter(["first answer", "second answer"])

    def transport(method, url, headers, request_body, timeout_seconds):
        captured_requests.append(json.loads(request_body.decode("utf-8")))
        return 200, _chat_completion_body(
            response_text=next(answers), usage={"prompt_tokens": 5, "completion_tokens": 2}
        )

    runner = HttpModelRunner(
        "hosted-model", "https://provider.example/v1", "model-name-1", transport=transport
    )
    response = runner.run_conversation(("turn one", "turn two"))
    assert captured_requests[0]["messages"] == [{"role": "user", "content": "turn one"}]
    assert captured_requests[1]["messages"] == [
        {"role": "user", "content": "turn one"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "turn two"},
    ]
    assert response.response_text == "second answer"
    assert response.response_texts_by_turn == ("first answer", "second answer")
    assert response.input_token_count == 10
    assert response.output_token_count == 4
