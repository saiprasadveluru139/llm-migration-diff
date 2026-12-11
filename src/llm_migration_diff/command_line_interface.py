"""Command line interface: the ``diff`` command.

Usage:

    llm-migration-diff diff --dataset golden.jsonl \
        --from-label old-model --from-command "python old_model.py" \
        --to-label new-model --to-command "python new_model.py" \
        [--prices model_prices.json] \
        [--markdown-report report.md] [--json-report report.json] \
        [--fail-on-any-flip]

Each model command is run once per case with the case's prompt on its
standard input; see ``model_runner`` for the response protocol (plain text,
or a JSON envelope carrying token usage).

Exit codes: 0 when there are no regressions (and, with
``--fail-on-any-flip``, no flips at all), 1 when regressions were found,
2 for setup errors (an unreadable dataset, a bad prices file, or a model
command that failed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import DatasetError, load_dataset
from .differ import ModelPricing, run_migration_diff
from .model_runner import CommandModelRunner, ModelRunnerError
from .report_formatting import (
    format_report_as_json,
    format_report_as_markdown,
    format_report_as_text,
)


class PricesError(ValueError):
    """Raised when a prices file cannot be read as model pricing."""


def load_prices(prices_file_path: str | Path) -> dict[str, ModelPricing]:
    """Load per-model pricing from a JSON file keyed by model label.

    Each entry is an object with ``input_price_per_million_tokens`` and
    ``output_price_per_million_tokens`` numbers, in US dollars.
    """
    path = Path(prices_file_path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise PricesError(f"cannot read prices file {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise PricesError(f"prices file {path} is not valid JSON: {error}") from error
    if not isinstance(document, dict):
        raise PricesError(f"prices file {path} must contain a JSON object keyed by model label")
    pricing_by_label: dict[str, ModelPricing] = {}
    for model_label, entry in document.items():
        if not isinstance(entry, dict):
            raise PricesError(f"prices for '{model_label}' must be a JSON object")
        input_price = entry.get("input_price_per_million_tokens")
        output_price = entry.get("output_price_per_million_tokens")
        if not isinstance(input_price, (int, float)) or not isinstance(output_price, (int, float)):
            raise PricesError(
                f"prices for '{model_label}' must carry numeric "
                "'input_price_per_million_tokens' and 'output_price_per_million_tokens'"
            )
        pricing_by_label[model_label] = ModelPricing(
            input_price_per_million_tokens=float(input_price),
            output_price_per_million_tokens=float(output_price),
        )
    return pricing_by_label


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-migration-diff",
        description=(
            "Run one golden dataset against an old and a new model and report "
            "only the cases whose verdict flipped, plus token, latency, and "
            "cost deltas."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    diff_parser = subparsers.add_parser("diff", help="compare two models over a dataset")
    diff_parser.add_argument("--dataset", required=True, help="path to the golden dataset (JSON Lines)")
    diff_parser.add_argument("--from-label", required=True, help="label for the old (current) model")
    diff_parser.add_argument(
        "--from-command",
        required=True,
        help="command that answers one prompt: prompt on stdin, response on stdout",
    )
    diff_parser.add_argument("--to-label", required=True, help="label for the new (candidate) model")
    diff_parser.add_argument(
        "--to-command",
        required=True,
        help="command that answers one prompt: prompt on stdin, response on stdout",
    )
    diff_parser.add_argument(
        "--prices",
        help="optional JSON file of per-model prices, keyed by the --from-label/--to-label values",
    )
    diff_parser.add_argument("--markdown-report", help="also write the report as Markdown to this path")
    diff_parser.add_argument("--json-report", help="also write the report as JSON to this path")
    diff_parser.add_argument(
        "--fail-on-any-flip",
        action="store_true",
        help="exit 1 when any case flips, including improvements (default: only regressions fail)",
    )
    diff_parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="per-case timeout for each model command (default: 120)",
    )
    return parser


def _run_diff(arguments: argparse.Namespace) -> int:
    try:
        cases = load_dataset(arguments.dataset)
    except DatasetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    pricing_by_label: dict[str, ModelPricing] = {}
    if arguments.prices:
        try:
            pricing_by_label = load_prices(arguments.prices)
        except PricesError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    old_model_runner = CommandModelRunner(
        arguments.from_label, arguments.from_command, timeout_seconds=arguments.timeout_seconds
    )
    new_model_runner = CommandModelRunner(
        arguments.to_label, arguments.to_command, timeout_seconds=arguments.timeout_seconds
    )
    try:
        report = run_migration_diff(
            cases,
            old_model_runner,
            new_model_runner,
            old_model_pricing=pricing_by_label.get(arguments.from_label),
            new_model_pricing=pricing_by_label.get(arguments.to_label),
        )
    except ModelRunnerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(format_report_as_text(report), end="")
    if arguments.markdown_report:
        Path(arguments.markdown_report).write_text(
            format_report_as_markdown(report), encoding="utf-8"
        )
    if arguments.json_report:
        Path(arguments.json_report).write_text(format_report_as_json(report), encoding="utf-8")
    if report.regressions:
        return 1
    if arguments.fail_on_any_flip and report.improvements:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "diff":
        return _run_diff(arguments)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
