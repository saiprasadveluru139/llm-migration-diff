"""HTTP model runner: invoke a model through an OpenAI-compatible endpoint.

Many model providers — and most local model servers — expose the same
HTTP shape: ``POST <base-url>/chat/completions`` with a JSON body of
``{"model": <name>, "messages": [{"role": "user", "content": <prompt>}]}``
and a JSON response whose first choice carries the answer text and whose
``usage`` object carries ``prompt_tokens`` / ``completion_tokens``.
:class:`HttpModelRunner` speaks exactly that shape, so a migration diff
can compare two hosted or local models directly, with no wrapper script
and no provider SDK.

The API key is read from an environment variable named by the caller —
never from a command-line argument, where it would land in shell history
and process listings. When no environment variable is named, no
``Authorization`` header is sent, which is what local servers expect.

The HTTP call itself goes through a small transport callable so tests can
substitute a fake; the default transport uses only the standard library.

Tool calls: when the response message carries ``tool_calls`` (the
OpenAI-compatible shape — each with a ``function`` object holding
``name`` and ``arguments``), they become the response's tool calls, with
structured arguments serialized to JSON text.

Conversations: ``run_conversation`` sends the real message history —
each request carries every earlier user turn and assistant answer, the
way a chat client would — and aggregates the turns the same way the
other runners do.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable

from .model_runner import (
    ModelResponse,
    ModelRunnerError,
    ToolCall,
    combine_turn_responses,
)

# A transport takes (method, url, headers, request_body_bytes,
# timeout_seconds) and returns (status_code, response_body_bytes).
HttpTransport = Callable[[str, str, dict, bytes, float], tuple[int, bytes]]


def _send_http_request_with_urllib(
    method: str,
    url: str,
    headers: dict,
    request_body: bytes,
    timeout_seconds: float,
) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data=request_body, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        # An HTTP error status still carries a body worth reporting; hand
        # both back and let the runner turn them into a runner error.
        return error.code, error.read()


class HttpModelRunner:
    """Run prompts against one model on an OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        model_label: str,
        endpoint_base_url: str,
        model_name: str,
        api_key_environment_variable: str | None = None,
        timeout_seconds: float = 120.0,
        transport: HttpTransport | None = None,
    ):
        if not endpoint_base_url.strip():
            raise ModelRunnerError(
                f"model '{model_label}': the endpoint base URL must not be empty"
            )
        if not model_name.strip():
            raise ModelRunnerError(
                f"model '{model_label}': the model name must not be empty"
            )
        self.model_label = model_label
        self.endpoint_base_url = endpoint_base_url.rstrip("/")
        self.model_name = model_name
        self.api_key_environment_variable = api_key_environment_variable
        self.timeout_seconds = timeout_seconds
        self._transport = transport or _send_http_request_with_urllib

    def run_prompt(self, prompt: str) -> ModelResponse:
        return self._run_messages([{"role": "user", "content": prompt}])

    def run_conversation(self, user_turns: tuple[str, ...]) -> ModelResponse:
        """Run a multi-turn conversation, sending the full history each turn."""
        if len(user_turns) == 1:
            return self.run_prompt(user_turns[0])
        messages: list[dict] = []
        turn_responses: list[ModelResponse] = []
        for user_turn in user_turns:
            messages.append({"role": "user", "content": user_turn})
            turn_response = self._run_messages(messages)
            turn_responses.append(turn_response)
            messages.append({"role": "assistant", "content": turn_response.response_text})
        return combine_turn_responses(turn_responses)

    def _run_messages(self, messages: list[dict]) -> ModelResponse:
        request_body = json.dumps(
            {
                "model": self.model_name,
                "messages": messages,
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self.api_key_environment_variable:
            api_key = os.environ.get(self.api_key_environment_variable)
            if not api_key:
                raise ModelRunnerError(
                    f"model '{self.model_label}': environment variable "
                    f"{self.api_key_environment_variable} is not set or is empty, "
                    "so no API key is available for the endpoint"
                )
            headers["Authorization"] = f"Bearer {api_key}"
        started_at = time.perf_counter()
        try:
            status_code, response_body = self._transport(
                "POST",
                f"{self.endpoint_base_url}/chat/completions",
                headers,
                request_body,
                self.timeout_seconds,
            )
        except ModelRunnerError:
            raise
        except Exception as error:  # noqa: BLE001 - surfaced as a runner error
            raise ModelRunnerError(
                f"model '{self.model_label}': the HTTP request to "
                f"{self.endpoint_base_url} failed: {error}"
            ) from error
        latency_milliseconds = (time.perf_counter() - started_at) * 1000.0
        if status_code < 200 or status_code >= 300:
            body_excerpt = response_body.decode("utf-8", errors="replace").strip()[:300]
            raise ModelRunnerError(
                f"model '{self.model_label}': the endpoint answered with HTTP "
                f"{status_code}" + (f" ({body_excerpt})" if body_excerpt else "")
            )
        return _parse_chat_completion_response(
            self.model_label, response_body, latency_milliseconds
        )


def _extract_response_text(model_label: str, first_choice: object) -> str:
    if not isinstance(first_choice, dict):
        raise ModelRunnerError(
            f"model '{model_label}': the endpoint's first choice is not a JSON object"
        )
    message = first_choice.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            # Some providers return content as a list of parts; join the
            # text parts in order.
            text_parts = [
                part["text"]
                for part in content
                if isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ]
            if text_parts:
                return "".join(text_parts)
    legacy_text = first_choice.get("text")
    if isinstance(legacy_text, str):
        return legacy_text
    raise ModelRunnerError(
        f"model '{model_label}': the endpoint's first choice carries no message "
        "content text"
    )


def _parse_chat_completion_response(
    model_label: str, response_body: bytes, latency_milliseconds: float
) -> ModelResponse:
    try:
        document = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelRunnerError(
            f"model '{model_label}': the endpoint's response is not valid JSON: {error}"
        ) from error
    if not isinstance(document, dict):
        raise ModelRunnerError(
            f"model '{model_label}': the endpoint's response is not a JSON object"
        )
    choices = document.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelRunnerError(
            f"model '{model_label}': the endpoint's response carries no choices"
        )
    response_text = _extract_response_text(model_label, choices[0])
    tool_calls = _extract_tool_calls(choices[0])
    usage = document.get("usage")
    input_token_count = None
    output_token_count = None
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        input_token_count = prompt_tokens if isinstance(prompt_tokens, int) else None
        output_token_count = (
            completion_tokens if isinstance(completion_tokens, int) else None
        )
    return ModelResponse(
        response_text=response_text,
        input_token_count=input_token_count,
        output_token_count=output_token_count,
        latency_milliseconds=latency_milliseconds,
        tool_calls=tool_calls,
    )


def _extract_tool_calls(first_choice: object) -> tuple[ToolCall, ...]:
    """Read the ``tool_calls`` of a chat completion's first choice message."""
    if not isinstance(first_choice, dict):
        return ()
    message = first_choice.get("message")
    if not isinstance(message, dict):
        return ()
    raw_tool_calls = message.get("tool_calls")
    if not isinstance(raw_tool_calls, list):
        return ()
    tool_calls: list[ToolCall] = []
    for raw_tool_call in raw_tool_calls:
        if not isinstance(raw_tool_call, dict):
            continue
        function = raw_tool_call.get("function")
        if not isinstance(function, dict):
            continue
        tool_name = function.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            arguments_text = arguments
        elif arguments is None:
            arguments_text = ""
        else:
            arguments_text = json.dumps(arguments, sort_keys=True)
        tool_calls.append(ToolCall(tool_name=tool_name, arguments_text=arguments_text))
    return tuple(tool_calls)
