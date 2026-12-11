"""Model runners: the two ways a model under comparison is invoked.

A runner takes a prompt and returns a :class:`ModelResponse` carrying the
response text plus whatever usage the model reported (input/output token
counts) and the wall-clock latency, which the runner always measures
itself.

- :class:`CallableModelRunner` wraps any Python callable — the way tests
  and embedding applications drive the differ.
- :class:`CommandModelRunner` runs a shell command per prompt: the prompt
  is written to the command's standard input and the response is read from
  its standard output. That keeps the tool provider-agnostic — any model
  that can be reached from a command line (a provider CLI, a small script
  wrapping an SDK, a local model server) can be compared with no code
  changes here.

Command protocol: if the command's standard output parses as a JSON object
with a ``response_text`` string field, that field is the response and the
optional integer fields ``input_token_count`` and ``output_token_count``
are taken as the usage. The envelope may also carry an optional
``tool_calls`` list — objects with a ``tool_name`` string and an
``arguments`` value (an object, serialized to JSON text, or a string,
kept as-is) — which becomes the response's tool calls. Otherwise the
whole standard output, trimmed, is the response and the token counts are
unknown (reported as such, never estimated).

Multi-turn conversations: every runner also offers
``run_conversation(user_turns)``, which runs a sequence of user turns and
returns one aggregated response whose text is the final turn's answer,
whose token counts and latency are the sums across turns (unknown when
any turn's usage is unknown), and whose tool calls are every turn's
calls in order. The callable and command runners are stateless, so each
turn after the first is sent as a plain-text transcript
(``User:``/``Assistant:`` lines) ending with the new user turn; the HTTP
runner instead sends the real message history (see
``http_model_runner``).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class ToolCall:
    """One tool call a model made: the tool's name and its arguments.

    ``arguments_text`` is the arguments as text — the JSON serialization
    when the model supplied structured arguments, or the raw string when
    it supplied a string — so scorers can search it without caring which
    shape the provider used.
    """

    tool_name: str
    arguments_text: str = ""


@dataclass(frozen=True)
class ModelResponse:
    """One model's answer to one prompt, with usage and measured latency.

    For a multi-turn conversation the response is the aggregate of all
    turns: ``response_text`` is the final turn's answer,
    ``response_texts_by_turn`` carries every turn's answer in order, and
    ``tool_calls`` carries every turn's tool calls in order.
    """

    response_text: str
    input_token_count: int | None = None
    output_token_count: int | None = None
    latency_milliseconds: float = 0.0
    tool_calls: tuple[ToolCall, ...] = ()
    response_texts_by_turn: tuple[str, ...] = field(default=())


def build_conversation_transcript_prompt(
    user_turns: tuple[str, ...], assistant_response_texts: tuple[str, ...]
) -> str:
    """Render the conversation so far as one stateless prompt.

    The transcript ends with the latest user turn, which is the one the
    model is being asked to answer. ``assistant_response_texts`` holds
    the answers to all but that last turn.
    """
    lines: list[str] = []
    for turn_index, user_turn in enumerate(user_turns):
        if turn_index > 0:
            lines.append(f"Assistant: {assistant_response_texts[turn_index - 1]}")
        lines.append(f"User: {user_turn}")
    return "\n".join(lines)


def combine_turn_responses(turn_responses: list[ModelResponse]) -> ModelResponse:
    """Aggregate the per-turn responses of one conversation into one.

    Token counts are summed only when every turn reported them; a single
    unknown turn makes the conversation total unknown, never estimated.
    """

    def summed_token_counts(attribute_name: str) -> int | None:
        values = [getattr(response, attribute_name) for response in turn_responses]
        if any(value is None for value in values):
            return None
        return sum(value for value in values if value is not None)

    return ModelResponse(
        response_text=turn_responses[-1].response_text,
        input_token_count=summed_token_counts("input_token_count"),
        output_token_count=summed_token_counts("output_token_count"),
        latency_milliseconds=sum(
            response.latency_milliseconds for response in turn_responses
        ),
        tool_calls=tuple(
            tool_call for response in turn_responses for tool_call in response.tool_calls
        ),
        response_texts_by_turn=tuple(
            response.response_text for response in turn_responses
        ),
    )


def run_conversation_through_single_prompts(run_prompt_function, user_turns) -> ModelResponse:
    """Run a conversation through a stateless ``run_prompt`` callable.

    Each turn is sent as a transcript prompt (see
    :func:`build_conversation_transcript_prompt`); a single-turn
    conversation is exactly ``run_prompt`` on that turn, unwrapped.
    """
    if len(user_turns) == 1:
        return run_prompt_function(user_turns[0])
    turn_responses: list[ModelResponse] = []
    for turn_index, user_turn in enumerate(user_turns):
        transcript_prompt = build_conversation_transcript_prompt(
            tuple(user_turns[: turn_index + 1]),
            tuple(response.response_text for response in turn_responses),
        )
        turn_responses.append(run_prompt_function(transcript_prompt))
    return combine_turn_responses(turn_responses)


class ModelRunnerError(RuntimeError):
    """Raised when a model runner cannot produce a response."""


class CallableModelRunner:
    """Adapt a Python callable ``prompt -> str | ModelResponse`` into a runner."""

    def __init__(self, model_label: str, callable_function: Callable[[str], object]):
        self.model_label = model_label
        self._callable_function = callable_function

    def run_conversation(self, user_turns: tuple[str, ...]) -> ModelResponse:
        """Run a multi-turn conversation, one transcript prompt per turn."""
        return run_conversation_through_single_prompts(self.run_prompt, user_turns)

    def run_prompt(self, prompt: str) -> ModelResponse:
        started_at = time.perf_counter()
        try:
            result = self._callable_function(prompt)
        except Exception as error:  # noqa: BLE001 - surfaced as a runner error
            raise ModelRunnerError(
                f"model '{self.model_label}' raised an error: {error}"
            ) from error
        latency_milliseconds = (time.perf_counter() - started_at) * 1000.0
        if isinstance(result, ModelResponse):
            return ModelResponse(
                response_text=result.response_text,
                input_token_count=result.input_token_count,
                output_token_count=result.output_token_count,
                latency_milliseconds=latency_milliseconds,
                tool_calls=result.tool_calls,
                response_texts_by_turn=result.response_texts_by_turn,
            )
        if isinstance(result, str):
            return ModelResponse(
                response_text=result, latency_milliseconds=latency_milliseconds
            )
        raise ModelRunnerError(
            f"model '{self.model_label}' returned an unsupported result type: "
            f"{type(result).__name__} (expected str or ModelResponse)"
        )


class CommandModelRunner:
    """Run a shell command once per prompt, prompt on stdin, response on stdout."""

    def __init__(self, model_label: str, command: str, timeout_seconds: float = 120.0):
        if not command.strip():
            raise ModelRunnerError(f"model '{model_label}': the command must not be empty")
        self.model_label = model_label
        self.command = command
        self.timeout_seconds = timeout_seconds

    def run_conversation(self, user_turns: tuple[str, ...]) -> ModelResponse:
        """Run a multi-turn conversation, one transcript prompt per turn."""
        return run_conversation_through_single_prompts(self.run_prompt, user_turns)

    def run_prompt(self, prompt: str) -> ModelResponse:
        started_at = time.perf_counter()
        try:
            completed_process = subprocess.run(
                shlex.split(self.command),
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError as error:
            raise ModelRunnerError(
                f"model '{self.model_label}': command not found ({error.filename})"
            ) from error
        except subprocess.TimeoutExpired as error:
            raise ModelRunnerError(
                f"model '{self.model_label}': command timed out after "
                f"{self.timeout_seconds} seconds"
            ) from error
        latency_milliseconds = (time.perf_counter() - started_at) * 1000.0
        if completed_process.returncode != 0:
            error_output = completed_process.stderr.strip()
            raise ModelRunnerError(
                f"model '{self.model_label}': command exited with code "
                f"{completed_process.returncode}"
                + (f" ({error_output})" if error_output else "")
            )
        return _parse_command_output(completed_process.stdout, latency_milliseconds)


def _parse_command_output(raw_output: str, latency_milliseconds: float) -> ModelResponse:
    stripped_output = raw_output.strip()
    try:
        parsed_output = json.loads(stripped_output)
    except json.JSONDecodeError:
        parsed_output = None
    if isinstance(parsed_output, dict) and isinstance(parsed_output.get("response_text"), str):
        input_token_count = parsed_output.get("input_token_count")
        output_token_count = parsed_output.get("output_token_count")
        return ModelResponse(
            response_text=parsed_output["response_text"],
            input_token_count=input_token_count if isinstance(input_token_count, int) else None,
            output_token_count=output_token_count if isinstance(output_token_count, int) else None,
            latency_milliseconds=latency_milliseconds,
            tool_calls=parse_tool_calls_from_envelope(parsed_output.get("tool_calls")),
        )
    return ModelResponse(
        response_text=stripped_output, latency_milliseconds=latency_milliseconds
    )


def parse_tool_calls_from_envelope(raw_tool_calls: object) -> tuple[ToolCall, ...]:
    """Read the optional ``tool_calls`` list of a command JSON envelope.

    Entries that are not objects with a string ``tool_name`` are ignored:
    a malformed tool-call entry must not hide the response itself.
    """
    if not isinstance(raw_tool_calls, list):
        return ()
    tool_calls: list[ToolCall] = []
    for raw_tool_call in raw_tool_calls:
        if not isinstance(raw_tool_call, dict):
            continue
        tool_name = raw_tool_call.get("tool_name")
        if not isinstance(tool_name, str) or not tool_name:
            continue
        arguments = raw_tool_call.get("arguments")
        if isinstance(arguments, str):
            arguments_text = arguments
        elif arguments is None:
            arguments_text = ""
        else:
            arguments_text = json.dumps(arguments, sort_keys=True)
        tool_calls.append(ToolCall(tool_name=tool_name, arguments_text=arguments_text))
    return tuple(tool_calls)
