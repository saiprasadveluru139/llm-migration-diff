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
are taken as the usage. Otherwise the whole standard output, trimmed, is
the response and the token counts are unknown (reported as such, never
estimated).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ModelResponse:
    """One model's answer to one prompt, with usage and measured latency."""

    response_text: str
    input_token_count: int | None = None
    output_token_count: int | None = None
    latency_milliseconds: float = 0.0


class ModelRunnerError(RuntimeError):
    """Raised when a model runner cannot produce a response."""


class CallableModelRunner:
    """Adapt a Python callable ``prompt -> str | ModelResponse`` into a runner."""

    def __init__(self, model_label: str, callable_function: Callable[[str], object]):
        self.model_label = model_label
        self._callable_function = callable_function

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
        )
    return ModelResponse(
        response_text=stripped_output, latency_milliseconds=latency_milliseconds
    )
