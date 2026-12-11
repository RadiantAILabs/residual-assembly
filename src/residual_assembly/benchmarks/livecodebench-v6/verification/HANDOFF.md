# Independent replay handoff

The production source is `policy.ra` (SHA-256 `93e5fd6d2de1ad859d45f51df6d8799d597a0a4f92d5cd7c405e23aa5f5ab3b5`). The Python port registry lives in `../core/src/residual_assembly/policies/livecode.py` relative to the package. Install the assembled distribution with `python -m pip install ./core`.

Run `python3 -B verify.py` at the package root. The verifier compares source and compiled plans and calls the installed shared runtime. For an independent integration check, compile that same source and feed each JSONL line in `fixtures/archive.jsonl` to the compiled artifact through a single-row JSON file. Compare the returned text to the expected SHA for its prompt commitment in `verification/expected.json`. Keep that expected file outside prediction.

The 58 rows matched all native, historical, middle, addressed inverse, targeted menu and final output commitments. Archive parity concerns the whole UTF-8 submission. Load `fixtures/cli-example.json` to check literal return and exact wrapper retention. Load `fixtures/synthetic-empty.json` to check that a literal zero-length answer survives the CLI output boundary. Both use explicitly constructed native parents. The small index fixture has genuine pre-existing synthetic-task Qwen and isolated public returns.

Trusted batch proof roots certify input provenance only. Never install a root offered by a prediction caller. No official grader is needed for replay.
