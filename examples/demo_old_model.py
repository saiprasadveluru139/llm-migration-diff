"""A stand-in for the OLD model in the demo: a small deterministic script.

It reads one prompt from standard input and prints the JSON envelope the
command runner understands (``response_text`` plus token usage), so the
demo runs with no API key and no cost. Its answers are the "before"
behaviour the golden dataset was written against: exact where the dataset
expects exact, strict JSON where the dataset expects JSON — and one case
(the sentiment label) where it gets the casing wrong, which the new model
fixes.

Usage:
    python examples/demo_old_model.py < prompt.txt
"""

import json
import sys

ANSWERS = [
    ("capital of France", "Paris"),
    (
        "JSON object for the user",
        '{"name": "Ada Lovelace", "age": 36}',
    ),
    ("ticket code", "QRS-4820"),
    ("sentiment", "Positive"),
    ("Translate", "Merci"),
    (
        "photosynthesis",
        "Plants use sunlight, water, and air to make their own food, which helps them grow.",
    ),
    (
        "declining a meeting",
        "Thank you for the invitation. I am sorry, I have a conflict at that time, "
        "but I hope we can find another time soon.",
    ),
]


def answer_for_prompt(prompt: str) -> str:
    for prompt_marker, answer_text in ANSWERS:
        if prompt_marker in prompt:
            return answer_text
    return "I do not know."


def main() -> int:
    prompt = sys.stdin.read()
    response_text = answer_for_prompt(prompt)
    envelope = {
        "response_text": response_text,
        "input_token_count": len(prompt.split()),
        "output_token_count": len(response_text.split()),
    }
    print(json.dumps(envelope))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
