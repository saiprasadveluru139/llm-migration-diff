"""A stand-in OpenAI-compatible HTTP endpoint serving both demo models.

It answers ``POST <any-base>/chat/completions`` in the shape
:class:`llm_migration_diff.http_model_runner.HttpModelRunner` speaks, so
the migration diff can run over HTTP with no API key and no cost. The
model name in the request selects the behaviour: ``demo-old-model``
answers like ``demo_old_model.py`` and ``demo-new-model`` like
``demo_new_model.py`` (their answer tables are imported, not copied, so
the two demos cannot drift apart). Token usage is reported as word
counts, exactly as the command demos report it.

Usage:
    python examples/demo_http_model_server.py [--port 8765]

Then, in another terminal:

    llm-migration-diff diff --dataset examples/golden_dataset.jsonl \
        --from-label demo-old-model --from-url http://127.0.0.1:8765/v1 \
        --from-model demo-old-model \
        --to-label demo-new-model --to-url http://127.0.0.1:8765/v1 \
        --to-model demo-new-model --prices examples/model_prices.json
"""

import argparse
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def _load_answer_function(module_file_name: str):
    module_path = Path(__file__).parent / module_file_name
    specification = importlib.util.spec_from_file_location(
        module_file_name.removesuffix(".py"), module_path
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.answer_for_prompt


ANSWER_FUNCTION_BY_MODEL_NAME = {
    "demo-old-model": _load_answer_function("demo_old_model.py"),
    "demo-new-model": _load_answer_function("demo_new_model.py"),
}


class DemoModelRequestHandler(BaseHTTPRequestHandler):
    """Serve the two demo models under their names, chat-completions shape."""

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            self._send_json(404, {"error": "unknown path"})
            return
        request_length = int(self.headers.get("Content-Length", "0"))
        try:
            request_body = json.loads(self.rfile.read(request_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "request body is not valid JSON"})
            return
        model_name = request_body.get("model")
        answer_function = ANSWER_FUNCTION_BY_MODEL_NAME.get(model_name)
        if answer_function is None:
            self._send_json(404, {"error": f"unknown model: {model_name}"})
            return
        messages = request_body.get("messages") or []
        prompt = messages[-1].get("content", "") if messages else ""
        response_text = answer_function(prompt)
        self._send_json(
            200,
            {
                "choices": [
                    {"message": {"role": "assistant", "content": response_text}}
                ],
                "usage": {
                    "prompt_tokens": len(prompt.split()),
                    "completion_tokens": len(response_text.split()),
                },
            },
        )

    def _send_json(self, status_code: int, document: dict):
        response_body = json.dumps(document).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def log_message(self, format_string, *arguments):
        pass


def main() -> int:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--port", type=int, default=8765)
    arguments = argument_parser.parse_args()
    server = HTTPServer(("127.0.0.1", arguments.port), DemoModelRequestHandler)
    print(
        f"Serving demo-old-model and demo-new-model at "
        f"http://127.0.0.1:{arguments.port}/v1 (Ctrl+C to stop)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
