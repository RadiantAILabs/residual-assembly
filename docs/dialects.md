# TARDIS instruction reference

For new programs, start with the [readable .ra bindings](readable-bindings.md).

Each `.tq` file begins with a version declaration. Each version accepts a particular program shape. Select the version by the operation you want to perform. The [feature reference](features.md) covers the readable generation syntax, external memory, two counters, diagnostics, and Python operators.

| Declaration | Program shape | Compilable example |
|---|---|---|
| `TARDIS 0.1` | Single-token word reversal with optional head interventions | [Model-addressed reversal](../tests/fixtures/dialects/model-reverse.tq) |
| `TARDIS 0.2` | Bind source spans and generate through a selected read | [Copy source](../tests/fixtures/dialects/copy-source.tq) |
| `TARDIS 0.3` | Add scheduled activation edits, cache and boundary controls to a source-span program | [Compose interventions](../tests/fixtures/dialects/compose.tq) |
| `TARDIS 0.4` | Find the preceding word for a specified anchor occurrence | [Lookup with functions](../tests/fixtures/dialects/lookup-functions.tq) |
| `TARDIS 0.5` | Run a stack expression at each grid cell | [Dungeon Game](../tests/fixtures/dialects/dungeon.tq) |
| `TARDIS 0.6` | Apply typed transformations to ASCII records | [Reverse the words](../examples/reverse-records.tq) |
| `TARDIS 0.7` | Operate on external memory using latent payloads and snapshot reads | [Rotate](../examples/challenges/rotate-ring.tq) · [Collect](../examples/challenges/collect-once.tq) |

All versions accept blank lines and `#` comments. Use `FUNC NAME PARAM` … `END_FUNC` to define a reusable instruction sequence, reference an operand as `$PARAM`, and invoke it with `CALL NAME ARG`. Definitions can omit parameters and can call previously defined functions. Names and parameters are uppercase identifiers. The compiler substitutes whole operands, expands calls, and checks the expanded program against its dialect. [Function expansion](../src/residual_assembly/language/functions.py)

## 0.1 Word reversal

`FOR EACH SOURCE` opens a fixed loop. The optional addressed sequence is `ADDRESS A FROM L27H1` or `ADDRESS A FROM REVERSE_CURSOR`, then `READ L27H1 AT A` and `WRITE L27H1 GAIN 1` or `1.5`. Omitting this sequence preserves the native read. An optional `SUPPRESS L27H5 IF LEXICAL_CONFLICT ONCE` mutes head 5 on at most one decision if a fitted word-bias difference exceeds the native logit gap. Finish with `CHOOSE GREEDY`, `EMIT`, `END`, `EMIT NATIVE`. The runner constructs a reversal prompt with two demonstrations, takes one decision per source word and a final native decision. Pass alphabetic words that each encode to one token with a leading space. [Runner](../src/residual_assembly/runtime/qrun.py)

## 0.2 Source-span generation

Declare `INPUT binding`, then `GENERATE UNTIL stop`. The binding selects eligible positions once from the original input using character spans and tokenizer offsets.

| Binding | Input recognized and selected span |
|---|---|
| `QUERIED_WORD` | The word ending a query of the form `word ->` or `The first letter of word is` |
| `OPERANDS` | Both single digits in a trailing `2 + 7 =` expression |
| `LIST` | The list text in a trailing `List: …` line followed by a line containing `Copy:` |
| `DATA_DIGITS`, `DATA_WORDS`, `DATA_LAST_WORD` | Two single digits separated by a space on line one, lowercase space-separated words on line two. Select the digits, the word list, or its last word. |
| `MIXED_WORDS` | Lowercase words and unsigned digit strings separated by single spaces. Select positions overlapping words. |

Use `ADDRESS A FROM L27H1`, `FORWARD_CURSOR`, or `REVERSE_CURSOR` (each after `ADDRESS A FROM`). The model-addressed form selects the unique attention maximum within the bound source. A tie or an exhausted cursor leaves the native mixture in place for that decision. Follow with `READ L27H1 AT A`, `WRITE L27H1 GAIN 1`, `CHOOSE GREEDY`, `EMIT`, `END`.

| Stop | Condition and maximum output decisions |
|---|---|
| `FIRST_SYMBOL` | First non-whitespace output, up to 4 decisions |
| `DECIMAL_LINE` | Newline, up to 8 decisions |
| `COPIED_LINE` | Newline, up to the number of bound positions plus 8 |
| `DATA_LINE` | Newline, up to 16 decisions |

EOS can end any of these loops earlier. Stop names describe termination policies; the decoder always scores the full vocabulary. [Bindings and decode loop](../src/residual_assembly/backends/qwen35/transfer_runtime.py)

## 0.3 Scheduled interventions

Start with the 0.2 loop. Insert optional instructions in the order below. Within each residual stage the operations compose in source order. B12 refers to the output after the first twelve blocks (zero-based index 11), on the last position of the first decision. POST27 acts at zero-based block 27 after attention, on the last position of each decision. [Plan validation and artifact manifests](../src/residual_assembly/compiler/operator_plan.py) · [Hook implementations](../src/residual_assembly/backends/qwen35/operators/operator_hooks.py)

| Position in the loop | Instruction | Effect |
|---|---|---|
| Before B12 | `PREFILL CACHE CLEAN` | With B12 edits, run a second prefill. Use edited logits for the decision and retain the cache from the pass with B12 disabled. |
| B12 | `B12 SUBTRACT PCA f`, `B12 REDIRECT PCA f` | Subtract a fraction of the centered residual’s fitted PCA component, using either the original basis or the fitted redirect basis for the subtraction. Fraction ranges from 0 to 1. |
| B12 | `B12 ADD FORMAT GAIN g`, `B12 ADD SHARED GAIN g` | Add a scaled fitted format or shared direction. |
| B12 | `B12 ADD TASK task SHARED s SPECIFIC t` | Combine the fitted shared and task-specific components with separate gains. |
| B12 | `B12 ADD SIGNAL task direction GAIN g` | Add a scaled fitted signal. Directions are `RIGHT`, `WRONG`, and `SHARED`. Both task instructions accept `COPY`, `REVERSE`, `FIRST-LETTER`, or `ADDITION`. |
| B12 or POST27 | `B12 SCALE g`, `POST27 SCALE g`, `B12 RESTORE RMS`, `POST27 RESTORE RMS` | Scale the current residual, or restore its RMS to the stage’s native reference. |
| After the addressed write | `POST27 H1 GAIN g` | Scale the difference from the native residual. On the initial addressed residual, gain 0 restores native and gain 1 keeps the addressed read. |
| Before greedy selection | `OBSERVE BOUNDARY` | Record how the final residual scores the best EOS/newline token against the best continuation. |
| After optional observation | `SUPPRESS BOUNDARY UNTIL SOURCE_END`, `SUPPRESS BOUNDARY UNTIL STEPS n` | During line generation, veto a boundary winner until the source-length or nonnegative step threshold. The regular loop cap still applies. |

The plan lists the fitted banks required by its instructions and the runtime checks their SHA-256 hashes before use. The [feature reference](features.md#inspect-a-generation-decision) describes the traces.

## 0.4 Occurrence lookup

Declare `INPUT WORD_INTEGER_RECORDS`. The sequence `MATCH_WORD ARG_ANCHOR`, `VCOUNT THROUGH SOURCE`, `SELECT_OCCURRENCE ARG_ORDINAL`, `PRECEDING_WORD` selects the closest earlier word before the requested one-based occurrence. Spaces and unsigned integers can separate words. The installed lookup rejects invalid input, a missing occurrence, or a selected occurrence without a predecessor. `READ SOURCE_EMBEDDINGS`, `WRITE FINAL_RESIDUAL`, and `CHOOSE GREEDY` copy the selected token pieces through the vocabulary readout. End with `RETURN LF` for a newline embedding write, or `RELEASE` to let Qwen continue freely until a stopping condition. [Runtime and trace fields](../src/residual_assembly/backends/qwen35/occurrence.py)

```sh
printf '3 red 26465312 hat red 8572356 star red 2042' > lookup.txt
ra-compile tests/fixtures/dialects/lookup-functions.tq -o lookup.tqc
ra-run lookup.tqc --model "$QWEN_MODEL" --prompt-file lookup.txt --anchor red --ordinal 2
```

Here the second `red` selects `hat`. The trace reports the selected token range, number of matches, per-piece copy agreement, and stopping reason.

## 0.5 Grid scan

`INPUT SIGNED_GRID` accepts rectangular space-separated integer rows, at most 200 × 200, with cell magnitudes up to 1000. `SCAN FROM BOTTOM_RIGHT EXIT n` visits anti-diagonals in reverse order. The two successor slots just past the goal receive the exit value. Other out-of-grid reads see the maximum signed int64 value.

Push `CELL`, `RIGHT`, `DOWN`, or `CONST n`. Use `MIN`, `MAX`, or `SUB` to combine the last two entries (for subtraction, left minus right). `STORE` requires exactly one value on the stack. Finish with `END`, `READ TOP_LEFT`, `WRITE DECIMAL`, and `RETURN LF`. The result includes the computed grid in `state`, the proposed `write_ids`, and the emitted tokens and text. [Path sum and peak examples](../examples/challenges/README.md#cross-the-same-terrain-under-two-scoring-rules)

## 0.6 Record transforms

`INPUT ASCII_RECORDS` accepts lowercase ASCII words and decimal integers with optional leading minus, separated by spaces, tabs, or newlines. At least one record is required. The compiler checks the type between successive instructions.

| Input | Instruction | Result |
|---|---|---|
| Records | `WORDS` or `INTEGERS` | All matching records in source order |
| Word list | `REVERSE` | Word list in reverse order |
| Word list | `LAST` | Final word. An empty selection is an error. |
| Word list | `JOIN SPACE` | Characters with one space between adjacent words |
| Word | `FIRST CHARACTER` | One character |
| Integer list | `SUM` | Integer sum, including zero for an empty selection |
| Characters or integer | `WRITE CHARACTERS` or `WRITE DECIMAL`, respectively | A sequence of token embedding writes followed by LF |

End the program with `RETURN LF`. The backend returns proposed token IDs alongside Qwen’s emitted IDs and decoded text. [Two programs on identical mixed input](../README.md#one-input-two-programs)

## 0.7 External latent memory

Declare `INPUT SLOTS` or `INPUT REQUESTS`. The JSON input supplies the corresponding lowercase array of address strings. Optional `put` pairs initialize the bank in order, so a later delivery to the same slot replaces the earlier one. CLI deliveries contain single-token strings. Optional `depth` sets the number of address digits (default 1). Pass a matching depth when resuming a bank with `--load-bank FILE`. Use `--save-bank FILE` to persist the final tensor after success.

| Instruction | Effect |
|---|---|
| `FOR key IN SLOTS` … `END` | Visit each address in the declared input list. Use `IN REQUESTS` for that input. The loop variable is local. |
| `READ key INTO entry` | Snapshot the selected key, latent payload, and presence. `LAST(SLOTS)` or `LAST(REQUESTS)` may also serve as an address. |
| `BIND carry FROM entry.VALUE` | Keep the payload as a vector. `BIND carry FROM old` assigns an existing payload binding. |
| `WRITE key FROM carry` | Use the Qwen-routed write to store the vector and mark the slot occupied. |
| `CLEAR key` | Use the Qwen-routed clear to mark the slot empty. |
| `EMIT entry` | Append the snapshot to the ordered output. Its presence reflects the moment of the read, even if the slot has since been cleared. |

The CLI prints a JSON array of emitted entries. Only emitted payloads need a vocabulary readout. The Python executor returns the final bank and undecoded entries for tensor comparisons. [Executor](../src/residual_assembly/backends/qwen35/memory_runtime.py)
