# Fixture custody

- `registered-carries.json` contains 68 original, four quantitative and two economics projections of actual upstream evidence. The three arrays preserve enrollment order within the released subset. Their case and parent hashes are in the verification-only parity file.
- `historical-ledgers.json` contains seven genuine Qwen ledger reads on authored study fixtures, including failed reads. Their original stage and generated-token digests are included. The expected results are in a separate verification file.
- `accounting_units.py` contains the 48 authored host tests from the accounting freeze. Their event ledgers are synthetic.
- `cli-example.json` combines the genuine workshop ledger with an explicitly synthetic native A parent. `cli-expected.json` gives the returned value, length and SHA-256. `future-case.json` contains the same authored economics case without any model inputs.

The `cli-fallback.json` example pairs the genuine malformed production ledger with an explicitly synthetic native A response. The compiled policy retains that incorrect answer.

The `reviewed/` bakery cases were authored for the input-interface regression. Their native output and malformed GDP ledger are synthetic constants independent of source wording, options and expected answer. The original tokenizer supplied prompt and generation IDs. Receipt hashes in `pins.json` are fixture pins. The two `*-row.json` files are the exact outputs of the normal pinned receipt preparer. Run `verify.py` to check them against the installed compiled policy.
