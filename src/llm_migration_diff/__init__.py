"""llm-migration-diff: compare an old and a new model over one golden dataset.

The package runs every case in a JSON Lines dataset against two models,
scores each response with deterministic scorers (exact text, regular
expression, required/forbidden substrings, and a JSON Schema subset) and,
for cases that declare a rubric, an optional LLM judge, and
reports only the cases whose verdict flipped, together with token, latency,
and cost deltas.
"""

__version__ = "0.3.0"
