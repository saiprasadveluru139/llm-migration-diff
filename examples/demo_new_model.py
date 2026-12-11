"""A stand-in for the NEW model in the demo: same protocol, changed behaviour.

Compared with the old model it wraps its JSON answer in prose (breaking
the schema check), adds a sentence around the ticket code (breaking the
full-match pattern), and fixes the sentiment label's casing (an
improvement). That is the shape of a real model migration: some cases
regress, some improve, and most do not change.

Usage:
    python examples/demo_new_model.py < prompt.txt
"""

import json
import sys

ANSWERS = [
    ("capital of France", "Paris"),
    (
        "JSON object for the user",
        'Here is the user record you asked for: {"name": "Ada Lovelace", "age": 36}',
    ),
    ("ticket code", "Your support ticket code is QRS-4820."),
    ("sentiment", "positive"),
    ("Translate", "merci!"),
    (
        "photosynthesis",
        "Photosynthesis is the biochemical process by which photoautotrophic "
        "organisms convert photon energy into chemical potential through "
        "carbon fixation.",
    ),
    (
        "declining a meeting",
        "Thanks for inviting me. I have a conflict then, so I cannot make it, "
        "but I would love to find another time.",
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
