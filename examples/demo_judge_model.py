"""A stand-in for the JUDGE model in the demo: a small deterministic script.

It reads one judge prompt from standard input (the format
``llm_migration_diff.llm_judge`` builds: rubric, original prompt, and the
candidate response between the candidate-response markers) and prints the
JSON verdict the judge protocol requires — ``{"score": ..., "reason":
...}`` — as plain output, with no API key and no cost.

This stand-in judges by a deliberately simple, visible rule: a response
written in plain short words scores 0.9, and a response carrying long
technical words (over 12 letters) or running long scores 0.3. That rule
is enough to show the judge flow end to end on
``golden_dataset_with_judge.jsonl`` — the new stand-in model's
photosynthesis answer is accurate but written in dense technical
language a ten-year-old would not follow, so the judge flips it. A real
judge would be a real model invoked the same way, by command or by HTTP
endpoint.

Usage:
    python examples/demo_judge_model.py < judge_prompt.txt
"""

import json
import re
import sys

CANDIDATE_RESPONSE_START_MARKER = "<<<CANDIDATE RESPONSE"
CANDIDATE_RESPONSE_END_MARKER = "CANDIDATE RESPONSE>>>"


def extract_candidate_response_text(judge_prompt: str) -> str:
    start_index = judge_prompt.find(CANDIDATE_RESPONSE_START_MARKER)
    end_index = judge_prompt.find(CANDIDATE_RESPONSE_END_MARKER)
    if start_index == -1 or end_index == -1 or end_index <= start_index:
        return ""
    candidate_section = judge_prompt[start_index:end_index]
    return candidate_section.split("\n", 1)[1].strip() if "\n" in candidate_section else ""


def main() -> int:
    judge_prompt = sys.stdin.read()
    candidate_response_text = extract_candidate_response_text(judge_prompt)
    words = re.findall(r"[A-Za-z']+", candidate_response_text)
    longest_word_length = max((len(word) for word in words), default=0)
    if longest_word_length > 12 or len(words) > 30:
        verdict = {
            "score": 0.3,
            "reason": "uses long technical words or runs long, so it is not plain and simple",
        }
    else:
        verdict = {"score": 0.9, "reason": "plain short words, easy to follow"}
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
