# LongBench v2 policies

Install the integrated core from the standalone distribution root with `python -m pip install ./core`. For a source checkout, install the sibling `residual-assembly-core` package. See the distribution’s top-level README for the pinned Qwen environment. Both programs declare `policy longbench`. Run the examples below from the LongBench benchmark directory.

From this directory, these commands exercise the two entrypoints on a fresh, weight-free native-passthrough fixture.

```sh
ra-compile scoped.ra -o /tmp/longbench-scoped.tqc
ra-run /tmp/longbench-scoped.tqc --prompt-file tests/bypass.json
ra-compile qwen-choice.ra -o /tmp/longbench-qwen.tqc
ra-run /tmp/longbench-qwen.tqc --prompt-file tests/bypass.json
```

Both CLI results have the same exact JSON `value` of `"  Filed.\nAnswer: \\boxed{\\text{A}}\n\t"`. The fixture explicitly supplies the lower-stage native response bound to the original prompt digest. Both leading spaces, the nested box, newline and final tab survive execution. The upstream Gym scorer separately parses this string as A.

The input packet is `{"row": ...}`. A row accepts the original `{"id": "...", "benchmark": "longbench2", "prompt": "..."}` or the lossless fields `document`, `question`, and `options`. Options are four strings in original order or a mapping with keys A through D. The optional ID supplies the original native sampler seed. An ID-less input uses the prompt SHA-256 as its seed identity. Input fields are allowlisted. Routes inspect question, document, options and computed operands.

Use `--model /path/to/posttrained-checkpoint` or `QWEN_MODEL` for model-dependent operations. For example, run the compiled Qwen program on `tests/passage.json` or either program on `tests/game.json`. The CPU writer and game reader require the pinned posttrained Qwen3.5-4B snapshot. Full-context native sampling requires CUDA. An explicit `native_observation` with `prompt_sha256` and `prediction` supplies that raw lower-stage response when applicable. Missing live dependencies fail at the stage that needs them.

## Computations and source interfaces

**Shared game incumbent.** Four distinct `player_N` options, an extremum question, a recognized per-round quantity and a game object admit the compiled `measure.ra` relation read. It scores the three fixed measure notes and generates the continuation. The search VM parses that field and dereferences the chosen address. Wins use move equality against each round winner. Payout uses the player’s utility series. Contributions use the player’s round records with the total-token field present. Record lengths, IDs and response multisets must agree. The compiled `sum-records.ra` consumes each complete player series, including unoffered players. The original integer interpreter tokenizes signed records, adds them and proposes decimal token IDs. The posttrained model supplies the actual emitted IDs. Every emission must match the write and parse as a signed decimal followed by LF.

The original question controls highest or lowest, first or second distinct rank, and all-player versus offered-player scope. Words `following`, `listed`, and `these` restrict ranking to the offers. A second-rank request requires one leader. Exactly one offered player must occupy the requested rank. An invalid measure, incompatible game record, failed decimal write or ambiguous offered rank carries the native string. Both policies test game returns first. Every game option matches `player_\d+`, so its frozen lexical representation has at most two tokens, `player` and a number. The passage gate requires a run of at least three. The two successful branches are disjoint for arbitrary inputs. The tests exercise a named software manual containing a valid game and live tied and incompatible variants.

**Shared passage gate.** The original prompt splits supply the complete document, question and four original options. The frozen two-source structural filter, genre/ordinary-topic filters, exclusions and named-subject matcher operate on those fields. The longest qualifying capitalized question name must occur twice. The parser uses ASCII lexical runs, decimals, lowercase conversion and the original stop list. Each individual occurrence yields a 48- and a 24-token radius at original character offsets. The anonymous host score ranks pairs of longest contiguous runs lexicographically. A unique maximum with wide score ≥3 activates the branch.

**Scoped deterministic.** The two original TARDIS 0.5 programs run compiled CPU int64 scans on equality lanes. An equality contributes −200, a mismatch zero. Distinct alignment masks preserve passage boundaries, and tile width and height are bounded by 200. The run-length state feeds the minimum scan. Every native state is compared with the scalar interpreter, and the final pairs with independent tuple search. The original option position of the unique qualifying maximum is boxed. The supervised checkpoint contributes zero forwards on this passage path.

**Unscoped Qwen.** The original fast tokenizer builds the 64-token grid at stride 8 plus the tail. The union of option content words ranks windows. Two round-trip-stable excerpts are selected in document order with the frozen disjoint/overlap/repeat rule. The comparison constructs both the named and full-document views and checks equal writer positions, up to 1,024. The released writer uses the full-document view. `writer.ra` executes two host-addressed reads and a collect. The original evidence handoff delivers the exact excerpt bytes to the write instruction, followed by the original question and A–D options. A physical eager CPU BF16 read of the posttrained tied head supplies four final-position logits at token IDs 32 through 35. A unique maximum returns its original letter. A top tie carries the original incumbent. The native game and writer use the same verified posttrained release. The grid target's historical Base ABI names its integer ISA.

**Native and grading.** The lower-stage native result is the pilot's final channel. Live sampling uses the posttrained chat template with thinking enabled, CUDA BF16 SDPA, 1,024-token prefill chunks, temperature 1, top-k 20, top-p .95, presence penalty 1.5, and a 32,768-token generation budget. It removes generated EOS and applies the original `</think>` channel split and leading-whitespace rule exactly once. A supplied or archived prediction is already in the final channel and passes through byte for byte. Accepted option indices serialize as `Answer: \boxed{L}`. The external evaluator calls Gym's `_parse_answer_letter_strict_boxed(text.strip(), set("ABCD"))[0]` on the returned string, preserving the native string independently. An unboxed or malformed response can score incorrect.

`longbench.PORTS` declares the exact typed operations. `game-totals.ra` guards measure and integer reads. `native-bypass.ra` exits on an active passage gate before even opening the native adapter. The top-level programs return inherited bytes before a passage model call on every off-gate row. The injectable lower-layer provider exposes `native(original_prompt)`, search `read(prompt, notes, mode, eligible, scorer, *, value_limit)`, `machine().run(record_plan, operand_text)`, and `scores(writer_prompt)` in A–D order. The archive implementation replaces only the integer machine’s final decimal emission. New-input operation requires no row roster, historical index, grading key or stored winner.

## Running archive parity in custody

Use an existing installation of the policy core, Python 3.12, OpenSSL 3 and the pinned offline tokenizer. The tested runtime used Torch 2.10.0+cu126, Transformers 5.21.0 and tokenizers 0.23.3. The exact native and game observations, observed BF16 heads, trained-row witnesses, checkpoint files and grade streams stay with their custodian. The verifier emits aggregate JSON only.

```sh
python archive_parity.py --locations /path/to/locations.json --model /path/to/posttrained-checkpoint
```

Each entry in `locations.json` can be absolute or relative to the map. This example names movable artifacts.

```json
{
  "prompts": "inputs/longbench2.jsonl.gz",
  "native": "native-shards",
  "game": "game-totals/run/output.json",
  "physical": "qwen-public",
  "primary": "passage-audit",
  "keys": "grader/longbench2.keys.json",
  "exact": "grader/qwen-exact-streams.jsonl"
}
```

The inputs and raw native shards are bound by independent pilot SHA-256 pins. For each row the harness checks the public row digest, chat prompt, tokenization, original seed, sampler and checkpoint. It re-decodes prior native generation tokens for 154 rows. Protected row 79 passes its pinned original native prediction through both real policies opaquely in authorized Azure custody. Its exact bytes and official parse are checked there. The public receipt contains only aggregate counts. Running this harness requires custody of those materials, including the protected carrier.

Game evidence supplies historical Yes/No scores and generated continuation tokens at the exact measure prompt. The replay binds document, question, choices and each player operand before re-running the compiled integer machine with recorded emitted tokens. The writer verifier checks the independent Ed25519 geometry and physical certificates, both views on all six triggers, all 12 observed heads and 72 trained-row dot products. Only four observed BF16 scores from the matching unscoped prompt and input-token digest reach the policy. Grading keys, expected final byte streams and exact comparison records are opened after both executions complete. No model regeneration is needed for the archive.

Run `python tests/test_policy.py` for the safe synthetic regressions. Run `python tests/live_smoke.py` with `QWEN_MODEL` pointing at the pinned snapshot on an already-provisioned CPU to test fresh physical game and writer operations. `run.py` prints only the final JSON string for one input. The full-context CUDA native sampler was checked against the archived lower-stage observations and code; this release verification did not perform a new CUDA sample.

For an active, weight-free scoped grid example with Torch installed, pass `tests/passage.json` to the compiled `scoped.ra` with no model argument. Its result is `Answer: \boxed{C}`. The same safe example on the live unscoped writer measured A–D logits of 16.5, 15.625, 23.875 and 15.375 on the pinned CPU configuration. The live game fixture totals 4, 8, 2, −3 and 15 in player order. Player 4 is outside the offered-player scope, so both programs return option B.

Run `python verify_release.py` to check this edition against its file inventory. To authenticate the original packaging inventory as well, supply the external `--signed-summary FILE --key-sha256 FINGERPRINT`. The archival signature covers the historical paths and bytes. Source and plan identities are in `receipts/source-pins.json`, the external input pins in `receipts/archive-pins.json`, and the fresh fixture outputs in `receipts/fresh-cli.json`.
