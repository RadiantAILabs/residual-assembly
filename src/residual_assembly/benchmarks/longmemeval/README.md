# LongMemEval Oracle policy

`longmem.ra` accepts one public Oracle question and returns a Unicode answer. Any preserved native answer retains its exact final-channel whitespace. The first admitted historical measurement can return before native generation. An empty native answer opens the second, user-only reader.

## Run the portable fixture

From the assembled `winning-policies/` root, follow the top-level README and install the integrated core with `python -m pip install ./core`. In a source checkout, the corresponding package is the sibling `residual-assembly-core`. Use Python 3.11+ for the verification scripts. Run the following commands from `longmemeval/` with the installed `ra-compile` and `ra-run` on PATH.

```sh
ra-compile longmem.ra -o /tmp/longmem.tqc
ra-run /tmp/longmem.tqc --prompt-file tests/native.json
```

Read the top-level JSON `value`. This weight-free fixture supplies an authored decoded native stream. Its exact value as a JSON string is `"Linen.  \n"`, with SHA-256 `ef72d20ef7012448ededecf4645cda850f754b37317a7a083125ff501bab7abb` over its UTF-8 bytes. The plain Python policy and compiler need no tensor library on this path.

For the real CPU historical read on a novel fictional bag, install the core's Qwen dependencies and use the pinned local checkpoint.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ra-run /tmp/longmem.tqc --model "$CHECKPOINT" --prompt-file tests/historical.json
```

The historical fixture has no native-stream operand. The source-supported historical branch returned `8 pounds` on the pinned CPU. Two additional fixtures use an explicit synthetic incomplete native stream and real local model calls after the empty guard. `tests/current.json` returned `8 pounds` and `tests/ambiguous.json` returned the zero-byte string. The standard CLI uses `--model` or `QWEN_MODEL` when it reaches a live call. Native generation requires CUDA BF16, and the reader uses CPU BF16. The historical archive run needs only the tokenizer.

The positive current-value example also runs without weights using two digest-bound observations from that genuine CPU fixture. The reader's original parsed value has a terminal period. The host returns the source measurement without the sentence punctuation. To repeat the live or recorded fixture check, run one of the following.

```sh
python tests/replay_current.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python tests/live_smoke.py --model "$CHECKPOINT"
```

## Public input and model boundaries

The CLI envelope is `{"row": {...}}`. Required fields are `question`, `question_date`, `haystack_dates`, `haystack_sessions` and `seed`. A session is a list of objects containing `role` (`user` or `assistant`) and `content`. Dates are source strings, with one date for each session. Give a uint32 sampling seed. The archive projector derives the historical seed from the first four bytes of SHA-256 of the original prefixed ID, big-endian. IDs do not enter runtime packets or guards.

The public projection retains every session and turn in Oracle order. Gym's native renderer takes the last 50 sessions, stably sorts by date and serializes each turn in the frozen role/content key order. The prior-state packet comes from this native prompt. The empty reader takes all user turns in original Oracle order, retaining their one-based session/turn coordinates and dates. Assistant turns remain in native history. Grading attributes such as `has_answer` are excluded at the input projector.

An optional `native_stream` has exactly two fields, `decoded` and `input_sha256`. The stream is the lower-stage decoded generation after any terminal EOS token is removed, before answer-channel extraction. Compute the digest as SHA-256 of compact, ASCII-escaped JSON of `["Qwen3.5-4B/851bf6e8/oracle-native-v1", rendered_native_prompt, seed]`. The public helper is `_longmem.operations.native_binding(oracle(row))`. Retain the complete decoded stream, including the reasoning-channel boundary. The native receiver returns the portion after the first `</think>` with Python `.lstrip()`, or an empty string if the boundary is missing. The empty-answer guard alone applies `.strip()`; a deferral returns the original final-channel string.

The live adapter verifies checkpoint revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` and nine SHA-256 member pins for post-trained Qwen3.5-4B. Give a local model directory with its historical `REVISION` file. The native branch uses the thinking chat template, CUDA SDPA BF16, 1,024-token prefill chunks, temperature 1, top-k 20, top-p .95, presence penalty 1.5, a 32,768-token cap and the supplied seed. Both model and chat-tokenizer EOS IDs stop decoding, as in the frozen worker copy of `score_panel.py`. All 500 recorded native streams ended at the tokenizer EOS. A missing model, missing CUDA on native sampling, or a mismatched model raises an error at the relevant call.

## Policy and source interfaces

The whole program and the three files in `programs/` are executable source for the common compiler. The three identical copies under the core's private package let installed ports compile their dependencies with no checkout-relative paths. `gated-scalar.ra` takes `{"packet": null}` or `{"packet":{"question":...,"notes":{"A":...}}}` and returns null or a language-level field. The two `qwen.search` programs take `{"question":...,"notes":{"A":...}}` directly and use the core search runtime. They also form the live read bodies under the whole policy.

| Operation | Source used |
| --- | --- |
| Historical prior evidence | `temporal-reader/prepare-state.py:packet` with the original trigger, exclusions, two-sentence user chunks, inverse document-frequency score, stable rank and eight-note ceiling. The port drops the corpus identifier. |
| Historical measurement admission | `current-core/tied-20261210/release/temporal-reader/prepare-scalar.py` and its `scalar.py:eligible`. The guarded program returns before the model call when the earlier public packet or the question guard fails. |
| Scalar model | `historical-scalar.ra` grounds the requested target and version, reads a fact by relation, collects the selected note and checks the claim. The historical program returns its fact only on support. |
| Scalar receiver | `temporal-reader/source_quote.py:quoted_value` and the scalar branch of `tied-20261210/release/temporal-reader/score-state.py`. Require a grounded quote, positive address lead, `scalar_value` grammar and case-folded occurrence within the user body. The packaged overlay carries only these inference operations from the scorer. |
| Directed user read | `memory_empty/study/entry.py:reader`, the byte-identical span/speaker `repair.ra` and `memory_empty/study/witness.py:scope`. The program reads from unread user notes for up to 40 continuation tokens, collects evidence, and returns the parsed field. |
| Sole witness and current relation | `witness.py:witness, resolve` supplies the occurrence count, source/phrase or unit binding, original offsets, subject and assertion checks. The original entry's claim template sends all dated user turns to `read_claim`. A unique Yes from the three logits accepts the exact source bytes. |
| Native decode and format | The pilot's Gym `build_history_string`, `run-context.py`, worker `score_panel.predict`, `engine.Engine` and `profiles.final_text` supply the projection, one-draw generator and receiver. |

The registered signatures are in `core/src/residual_assembly/policies/longmem.py`. The explicit lower-stage adapter scope for tests is `_longmem.operations.supplied_reads(provider)`. Its methods are `generate_native(prompt, seed) -> decoded`, `search("historical-scalar.ra", packet) -> field`, `user_read(packet, ordered_users) -> read`, and `claim_scores(claim, ordered_history) -> {Yes, No, Unknown}`. In the repository these bindings live under the sibling `residual-assembly-core/src/residual_assembly/policies`. The live provider invokes `NativeSearch`, the common `qwen.search` interpreter, and `read_claim`. The grounded scalar field has status, address, selected address, lead, fact artifact and returned value. The current witness consumes status, address, lead and parsed value from the user read. Policy source owns the guards and final selection. The archive provider lives solely in the benchmark harness.

The standalone gated-scalar fixture is weight-free. Compile `programs/gated-scalar.ra` and run its plan with `--prompt-file tests/gated-scalar-packet.json` to obtain JSON null. The two standalone search programs call the real model. Compile `programs/historical-scalar.ra` or `programs/user-span.ra` and run its plan with `--model "$CHECKPOINT"` and `--prompt-file tests/historical-scalar-packet.json` or `tests/user-span-packet.json`, respectively. The synthetic direct returns were `8 pounds` and `8 pounds.`. The whole policy resolves the current measurement against the original source after this field is read.

## Verify archive decisions

Set `PILOT` to a local copy of the pilot benchmarks tree and `OVERNIGHT` to the local overnight evidence tree. Authentic originals remain external dependencies. A Python environment with the installed core, Transformers 5.21.0, the pinned local tokenizer, and jq can run the verifier without model weights or network access.

```sh
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python archive_parity.py \
  --pilot "$PILOT" --overnight "$OVERNIGHT" --tokenizer "$TOKENIZER"
python -m unittest discover -s tests
```

The verifier checks the pinned Oracle and frozen native public input, the 51 native shards via their pinned manifest, all prompt and input-token digests, and the recorded sampling settings. It projects each public row and its native generation tokens in memory. For four matching scalar packet digests it drives the original search interpreter with recorded ground and relation token streams, candidate logits and prompt-bound check logits. The interpreter regenerates the source fields, branch, evidence and receiver inputs. For the sparse empty read, the original receipt retained a parsed-field digest, source pointers, address lead and stop information. The harness recovers that field from its independent read binding, verifies the model prompt, source role and turn coordinates, recomputes collection, checks the current-claim prompt and reclassifies the recorded scores. A mismatch or missing tape raises an error. Raw rows, predictions, traces and weights are absent from the release.

The verifier compares expected answers only after execution. It checks 500 native UTF-8 strings, the two accepted scalar replacements and the complete final byte vector. Each panel hash covers frames of big-endian original index (4 bytes), UTF-8 byte length (8 bytes), then answer bytes. The archive fixture loader checks the expected population size. The installed policy accepts one row of any supported history size.

## Historical evaluation

In the sole empty-read archive case the genuine addressed read selected C, the third user turn and original session 1, turn 5. Its field was `55-inch`, address lead 3.875, with one address token and six continuation tokens. The source receiver found character and UTF-8 offsets [38, 45). The final claim logits were Yes 23.5, No 21.875, Unknown 22.375. The other 499 predecessors survived byte for byte, including all 300 archival split rows. This repair was found on exposed development data.

The official judge runs outside the policy. The historical evaluator applies `.strip()` to a separate prediction copy, chooses the question-type or abstention Gym rubric and marks an empty answer incorrect directly. Otherwise it sends the rubric-formatted question, reference and answer to the external judge and checks its response using the original substring rule. The sources and evaluator receipts are pinned. The original grade response returned the deployment alias. The frozen grading wrapper withheld an aggregate because the response lacked its required dated model name. The independent audit corroborated GPT-5-mini 2025-08-07 from deployment metadata and reconstructed 468/500, after 466/500 native and 467/500 historical-scalar. Packaging made zero judge calls.

`source-pins.json` identifies historical files by relative source root and SHA-256. `receipts/` contains the release test summary, signature and verification key. The lane handoff includes `FINISHED.md` and `SHA256SUMS` for its payload. To verify the signed test report from this directory, run the following.

```sh
openssl pkeyutl -verify -pubin -inkey receipts/release-public.pem -rawin \
  -in receipts/test-summary.json -sigfile receipts/test-summary.ed25519
```
