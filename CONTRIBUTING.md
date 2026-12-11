# Contributing

Thanks for considering a contribution.

## Ground rules

- **Deterministic first.** The migration gate must be reproducible: the
  same dataset against the same recorded behaviour gives the same report.
  New scorers should be deterministic; anything probabilistic needs a
  fixed seed and a clear label in the report.
- **Never invent usage.** Token counts and costs come only from what a
  model command reports and the prices the user supplies. Unknown stays
  `unknown` in every report form.
- **Readable names.** Class, field, function, and variable names are full
  descriptive words a new reader understands without a glossary — no
  cryptic abbreviations or single-letter names in public code.
- **A model failure is not a regression.** Runner errors abort the run as
  setup errors; only scored responses can flip a case.

## Development setup

```bash
pip install -e ".[dev]"
pytest
```

All tests must pass before a change is proposed. Add tests with every
behaviour change, and update the README and CHANGELOG when the dataset
format, the command protocol, or the report shape changes — those three
are the public contract.

## Reporting issues

Please include the dataset line for the case involved (with any secrets
removed), the exact command you ran, and the report output. For a wrong
verdict, the two raw responses are the most useful thing you can attach.
