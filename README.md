# llm-migration-diff

Run one golden dataset against an old and a new model and report only what
flipped — the cases that passed on the old model and fail on the new one,
the cases that improved, and the token, latency, and cost deltas between
the two runs.

A migration report, not an eval platform: one command, one dataset file,
one answer to "what breaks if we swap this model?"

Full documentation is being written alongside the first release.
