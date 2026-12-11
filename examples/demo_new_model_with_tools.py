"""A stand-in for the NEW model in the tool-call demo: same protocol.

Compared with the old model it answers the weather conversation with
the same sunny text — but it calls ``get_weather`` with fahrenheit
arguments even though the user asked for celsius. Every text check
passes; only the tool-call check catches the change. That is the shape
of a tool-use migration regression: the words look right, the action
the model took is wrong.

Usage:
    python examples/demo_new_model_with_tools.py < prompt.txt
"""

import json
import sys

WEATHER_UNITS = "fahrenheit"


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
