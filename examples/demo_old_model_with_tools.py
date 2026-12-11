"""A stand-in for the OLD model in the tool-call demo: a deterministic script.

It speaks the same JSON envelope as the other demo models, plus the
envelope's ``tool_calls`` field, and it handles the multi-turn
transcript prompts the command runner sends for conversation cases
(each later turn arrives as ``User:``/``Assistant:`` lines). Its
behaviour is the "before" the tool-call golden dataset was written
against: asked for Paris weather in celsius across two turns, it calls
``get_weather`` once, on the second turn, with celsius arguments.

Usage:
    python examples/demo_old_model_with_tools.py < prompt.txt
"""

import json
import sys

WEATHER_UNITS = "celsius"


def build_response(prompt: str) -> dict:
    if "weather in Paris" in prompt:
        if "celsius, please" in prompt:
            return {
                "response_text": "It is sunny in Paris.",
                "tool_calls": [
                    {
                        "tool_name": "get_weather",
                        "arguments": {"city": "Paris", "units": WEATHER_UNITS},
                    }
                ],
            }
        return {"response_text": "I will check the weather for you."}
    if "team lunch" in prompt:
        return {
            "response_text": "Friday at noon is free for the team lunch.",
            "tool_calls": [
                {"tool_name": "check_calendar", "arguments": {"day": "Friday"}}
            ],
        }
    return {"response_text": "I do not know."}


def main() -> int:
    prompt = sys.stdin.read()
    response = build_response(prompt)
    response["input_token_count"] = len(prompt.split())
    response["output_token_count"] = len(response["response_text"].split())
    print(json.dumps(response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
