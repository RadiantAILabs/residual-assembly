# GPQA residual assembly

The compiled policy reproduces **19/26** on the exposed development cohort. The native read scored 17/26. The option-blind, forward/reverse guard repaired one native answer. The common runner-up rule repaired one more. The disjoint twelve-question physics transfer scored **10/12** in all three arms. The earlier, disjoint three-question physics study recorded **3/3** for native and strongest prior. It has no three-rotation measurements. Its replay uses `prior.ra`.

## Run

From the integrated distribution ZIP root, install the core with `python -m pip install ./core`. The GPQA binding is included. This two-subtree handoff supplies the suite overlay for that distribution. Replay requires Python 3.11+ for the supplied preparation and verification commands. From the benchmark package directory, run

```sh
ra-compile policy.ra -o policy.tqc
ra-run policy.tqc --prompt-file fixtures/cli-example.json
python3 -B verify.py --core
```

The CLI returns JSON with `value` and the host execution trace. The harmless, **synthetic** example returns the nine UTF-8 bytes `Answer: B`. Its separate expected bytes and digest are in `fixtures/cli-expected.json`. Add `--full-policy-trace` for full intermediate values. Without an integrated core, `python3 -B verify.py` runs the two exact pinned GPQA plans through their shipped pure-Python ports. `python3 -B verify.py --predict fixtures/cli-example.json` accepts one wrapped row. The standalone runner is restricted by the SHA-256 of each plan and its source.

## Production inputs and outputs

Pass exactly `{"row": ...}`. Historical case IDs occur only in verification provenance. The policy takes a native reading, conditional individual Qwen search-stage readings and three rotated score vectors. Use `python3 prepare.py --rotation-sha256 "$ROTATION_RECEIPT_SHA256" captured.json > row.json` to project a benign, locally held capture. The default preserves the literal native output. Add `--opaque` for digest-only native custody. A native passthrough returns its original literal bytes, or `sha256:<64 lower-case hex>` in opaque mode. Any changed answer is literal `Answer: X`. A digest addresses bytes after the choice has been made. No model or grader is loaded by this command or by the policy.

The original 26 decision archive serialized each arm as a single letter. Its exact historical letter vector is checked separately from rendered answers. On physics12 the verifier also reproduces the UTF-8 output digests for the long, unchanged incumbents and the full pregrade seal. `verification/replay.json` contains the compiled run. Only marked synthetic fixtures carry literal text. Neither original question text nor original generations are included in the replay inputs.

## Stages

1. Project native `Answer:` payloads in textual order with the released extractor. Use the last valid marker. Apply the original decision-phrase regex only to native reasoning before the closing thinking boundary. On a parsed four-option prompt, exactly one distinct rival opens the guard. Bind the sorted two original letters to note addresses B,C.
2. The two search programs ground a condition in the question. For the first read, compare Yes minus No per note and break an exact tie in note order. The unread mask then leaves one rival. The forward writer receives first, rival. The reverse writer receives rival, first. Each vote needs a grounded condition, the full bound note spans, and a writer payload naming one original candidate.
3. Qwen makes the independent long prediction with only the question as its note. Its nonblank generation is appended to the question for a separate option matcher. Recompute the match address from its two Yes/No score pairs. Use its original option letter if both writers emitted that letter. Otherwise keep the native. An agreeing writer that endorses the existing native still preserves the native bytes.
4. Rank displayed indices by descending log-sum-exp letter scores, preserving display order on ties. Map through ABCD, BCDA, CDAB. All three firsts must equal the **post-guard incumbent** and all three seconds must agree. Emit the common second or keep the exact prior. The historical positional/schema abstention has zero views. A truncated panel or incompatible permutation is an invalid input. The original attention bias was log(4) at layer 27. The top-vote reader's separate gap cutoff plays no role in this assembly.

The native answer, question-only prediction, relation logits, generated writer tokens, and rotated logits are evaluated Qwen stage outputs. Native parsing, source-span checks, note routing, guard agreement, sorting, tie handling and serialization are host operations. The Qwen search programs are in `upstream/programs`; individual archive sources and byte slices are indexed in `upstream/SOURCES.json`. All 26 development outcomes had been exposed before the exact stack was measured.

## New benign case, local checkpoint

`produce.py` takes an ordinary user-supplied four-option physics prompt in the format of `fixtures/synthetic-case.json`. It obtains the native draw, constructs the two notes when indicated, executes the four frozen search programs as needed, and measures the three rotations. It passes the individual captures to the same `prepare()` used for replay. The case ID binds the call receipts. Supply the native RNG seed explicitly. The original collectors used a deterministic seed per record. The producer supports a new seed without selecting an output by record ID.

With the integrated core and a local, pinned Qwen3.5-4B checkpoint, the commands are

```sh
python3 produce.py --check fixtures/synthetic-case.json
python3 produce.py fixtures/synthetic-case.json --checkpoint "$QWEN_MODEL" --seed 7 --rank-device cpu > row.json
ra-run policy.tqc --prompt-file row.json
```

The first command parses the case and compiles the four search programs with zero model calls. The second is an optional **fresh inference** command. It requires local BF16 CUDA for the sampled native, CPU for the search programs and the requested CPU or CUDA device for the rotation reads. The measured physics12 rotations used CPU. Use CPython 3.12.16, torch 2.10.0+cu126, transformers 5.21.0, tokenizers 0.23.3, safetensors 0.8.0, and revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Provide the nine files listed in `upstream/rank/posttrained-files.sha256` plus a `REVISION` file. The producer checks their digests before loading the checkpoint. It uses local files only.

The CUDA producer defaults to `--eos-mode historical-config`. The original and both prospective GPQA copies of `score-panel.py` share SHA-256 `09bb06729ad804691c9f2634f4f478c36f0fcc5d43200bb2813e4a36eb6c98b2`. They stop when the model emits its configured EOS (248044) or reaches 32,768 decisions. The tokenizer’s separate chat terminator (248046) can remain in that stream. The optional `--eos-mode model-and-tokenizer` treats either ID as a stop. The producer records the effective IDs in its native receipt. Both conventions and the final-token length boundary were checked without a fresh GPU draw. All reported benchmark scores come from archived captures.

## Inspect or reproduce an individual result

```sh
python3 verify.py --fixture physics12 7 > row.json
ra-run policy.tqc --prompt-file row.json --full-policy-trace
python3 -B test_policy.py
GPQA_TEST_CORE=1 python3 -B test_policy.py
```

Physics12 row 7 is a real fallback. The three tops are C/C/C and the seconds are A/D/D. The native C's bytes survive. Development row 24 changes D to B from the rank panel. Development row 25 changes A to D in the earlier guard, and its disparate seconds preserve D. Indices in these commands select examples for inspection and never enter prediction. [Input schema](SCHEMA.md) · [Verification report](verification/REPORT.md)

For a no-model capture import using the detached synthetic recorder pin, run

```sh
python3 prepare.py --rotation-sha256 "$(cat fixtures/synthetic-rotations.sha256)" fixtures/synthetic-capture.json > row.json
ra-run policy.tqc --prompt-file row.json
```

Public scoring receipts contain panel-level aggregates and commitments. The archived per-row grades were checked separately in custody. The distributed verifier validates the complete emitted decision sequence that received each reported grade.
