# Readable source over TARDIS

Write an `.ra` program for the operation you want. For programs with TARDIS bindings, the compiler lowers the source to matching dialect instructions. Grid ticks compile directly to a compact Qwen gate plan. The plan determines what Qwen computes, which controls the runtime supplies, and which inputs the program accepts.

| Target | Lowering | Source |
|---|---|---|
| `qwen.reversal` | 0.1 single-token word reversal | [Attend to a source word](../examples/bindings/model-reverse.ra) |
| `qwen.spans` | 0.2 source-span generation, or 0.3 when the loop has additional controls | [Copy](../examples/bindings/copy-source.ra) · [Compose residual edits](../examples/bindings/compose.ra) |
| `qwen.compose` | Named greedy generations with token, final residual and attention-addressed prompt inputs | [Pass tokens and a vector](../examples/composition/handoff.ra) · [Read a prompt address](../examples/composition/attention-read.ra) |
| `qwen.compose` with `input` | Typed computation graphs, gate recombination, state readout and guarded generation | [0.2.0 catalog](graphs.md) · [Compare two depots](../examples/graphs/depots.ra) |
| `qwen.lookup` | 0.4 occurrence lookup with two runtime arguments | [Predecessor lookup](../examples/bindings/lookup-functions.ra) |
| `qwen.residual_lookup` | Compiled v3 learned predecessor on a complete question | [Original-prompt predecessor](../examples/lookup/residual-predecessor-v3.ra) |
| `qwen.grid` | 0.5 integer scan or a compiled register update per tick | [Dungeon Game](../examples/bindings/dungeon.ra) · [Snake](../examples/snake/snake.ra) |
| `qwen.records` | 0.6 typed record transformations | [Reverse words](../examples/reverse-records.ra) · [Sum integers](../examples/sum-records.ra) |
| `qwen.memory` | 0.7 address loops and latent read, write, clear, and emit | [Rotate a ring](../examples/challenges/rotate-ring.ra) · [Collect once](../examples/challenges/collect-once.ra) |
| `qwen.evidence` | One host operation on explicit operands, or the staged semantic writer with a deployment | [Selected sentences](../examples/evidence/selected-sentences.ra) · [Semantic writer](../examples/evidence/semantic-writer.ra) |
| `qwen.search` | An ordered plan of request groundings, note reads and a return | [Stage cue](../examples/search/stage-cue.ra) · [Read syntax and data flow](search.md) |
| `qwen.policy` | Typed, explicit benchmark operation calls, guarded returns and selection | [Policy programs and JSON inputs](policy.md) |

```sh
ra-compile examples/reverse-records.ra --inspect
ra-compile examples/reverse-records.ra -o reverse.tqc
ra-run reverse.tqc --model "$QWEN_MODEL" --prompt-file examples/mixed-records.txt
```

### Reversal and source spans

Both targets use `for each output token:` with four-space indentation and a final `emit greedy`. In a reversal loop, `read attention` picks the unique model address, and `read reverse` uses the reverse cursor. Omit the read to preserve the native mixture. An addressed read accepts `gain 1` or `gain 1.5`. Insert `suppress conflict once` immediately before emission for the fitted head-5 suppression rule. Supply input with `--words`.

For source spans, declare `source = input.data_words` and `stop at data_line` before the loop. Choose any 0.2 binding and stop policy using its lowercase name. The loop requires one of `read attention`, `read forward`, or `read reverse`. Supply the input with `--prompt-file`. [Input formats and stop policies](dialects.md#02-source-span-generation)

To add 0.3 controls, place these lines in execution order inside the loop:

1. Optional `retain clean prefill`.
2. Ordered `prefill …` edits. The suffix is any B12 instruction without the site prefix, such as `subtract pca 0.5`, `add signal copy right gain 1`, or `restore rms`. These run on the first decision.
3. The addressed read, followed by optional `after attention …` edits. Suffixes are `h1 gain G`, `scale G`, and `restore rms`.
4. Optional `observe boundary` and `suppress boundary until source_end` or `suppress boundary until steps N`, then `emit greedy`.

### Lookup, grids, and records

- **Lookup.** `word = predecessor(anchor, ordinal)` binds the word preceding the specified one-based occurrence, skipping integer records. `emit word line` requests LF after the selected pieces. `emit word release` releases decoding. Pass `--anchor`, `--ordinal`, and `--prompt-file`.
- **Grid.** `scan from bottom_right exit N:` takes an integer boundary value. Its indented `store EXPR` defines the recurrence. Expressions accept `cell`, `right`, `down`, signed integer constants, parentheses, subtraction, and two-argument `min` and `max`. The scan returns the top-left value as a decimal line.
- **Records.** Begin with `emit input.words` or `emit input.integers` and chain operations with dots. Word lists accept `reverse`, `last`, and `join_space`. A single word accepts `first_character`. Integer lists accept `sum`. Finish with `as characters` or `as decimal` to match the result type.

Raw TARDIS remains available for low-level source and compile-time `FUNC` definitions. The existing [explicit block and head syntax](language.md#explicit-head-bindings) uses the separate `qwen.generate` target. The [two-counter target](features.md#two-counters) also uses `ra-compile` and `ra-run`, lowering directly to numbered counter instructions.

### Original-request predecessor

The caller supplies one complete UTF-8 request, including the newline after the final answer cue. Three installed templates accept a direct question, a worked prompt or a paraphrased question. The tested documents contain space-separated lowercase ASCII words and unsigned integers. The host extracts the document extent, named word and `first` or `second` from the question and renders the canonical worked prompt with the same operands and document. [Exact templates](../src/residual_assembly/backends/qwen35/lookup_request.py) · [Direct input](../examples/lookup/direct.txt)

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ra-compile examples/lookup/residual-predecessor-v3.ra --inspect
ra-compile examples/lookup/residual-predecessor-v3.ra -o /tmp/predecessor.tqc
ra-run /tmp/predecessor.tqc --model "$QWEN_MODEL" --prompt-file examples/lookup/direct.txt
```

The trained operand readout selects a query site from canonical Qwen attention at blocks 3, 7, 11, 15, 19, 23 and 27. The identity readout combines final-position and query-site attention with an embedding digit bit and a learned ordinal sign. Following the frozen runner, the backend rounds identity scores to five decimals, restricts their softmax to the document extent and groups continuation mass with its word start. It selects a start supported by a later match for `first` or an earlier match for `second`. Learned spacing, digit and LF predicates provide token tags. A calibrated relative pointer ranks starts strictly before the selected occurrence.

The host maps the chosen start and contiguous continuation tags back to original input positions by their half-open document character offsets. Leading spaces can belong to a token. Qwen prefills the complete original request. On decision *i* the backend reads piece *i* after block 0, applies the checkpoint's final normalization, and mixes it into the native normalized answer state at gain 0.5 in float32. The tied vocabulary head reads the result in BF16. Its unrestricted greedy winner feeds the next cached forward. After the last piece, decoding continues with the native state. The first visible LF, tokenizer EOS or 16th decision ends execution, including when the model stops during a word.

The result records original and canonical inputs, learned scores, selected prompt positions, document character and token coordinates, the consumed prefix, and the actual source and emitted token IDs with the top five vocabulary scores per decision. `raw_decode` retains special tokens, `text` follows the frozen tokenizer's special-token skipping, and `first_line` preserves spaces before LF. `cost` includes observed forward shapes, threads and elapsed time. Each invocation performs a canonical prefill, an original prefill and one cached forward per subsequent decision. All calibrated readouts ship in the wheel. The CPU BF16 deployment uses the local Qwen3.5-4B-Base checkpoint selected by `--model` and the `qwen` extra.

On the frozen Score and Tailor panels, all 32 lists per family had the correct physical source pieces and naturally terminated answer on all three forms (192 original prompts). Under the qualification's first-line whitespace comparison, the corresponding unmodified model completed 0 and 3 lists, and the earlier same-source writer completed 25 and 28. The qualification covers these 64 lists and the three installed grammars.

### External latent memory

Choose one input list, `slots` or `requests`. Use `for key in slots:` (or `requests`) with a four-space body. Each iteration receives one address, including repeated addresses. `slots.last` or `requests.last` addresses the final key and requires a nonempty list. Loops can follow one another. A binding created inside a loop is local to its body; assignments to an existing outer binding carry into the next iteration.

`entry = read(key)` takes a snapshot. `value = entry.value` or `value = read(key).value` binds its latent vector. `write(key, value)` stores it and sets presence. `clear(key)` empties the slot. `emit entry` and `emit read(key)` return the key, decoded value, and presence bit. A payload binding can be reassigned with `carry = old`. The compiled plan and input provide loop order and requested addresses. Frozen Qwen routes each read, write, and clear. [Input format, instructions, and persistence](dialects.md#07-external-latent-memory)

### Grid ticks

Use `target qwen.grid` with `scan from bottom_right` for a rectangular integer recurrence. Use `on tick:` to update the 15×17 arcade register layout once per steering input. Each indented assignment binds a new register. References to the input registers `heading`, `head`, `ages`, `length`, `requested`, and `food` read the state for the current turn. The executor commits `next_heading`, `next_head`, `next_ages`, and `next_length` together and decodes the `dead`, `win`, and `grow` flags in priority order.

- `&`, `|`, `^`, `~`, and `choose(condition, yes, no)` operate on Boolean wires. `any_bit` reduces a board or direction to one bit.
- `opposite` permutes the four direction wires. `shift` selects a zero-padded neighbor board using direction bits. `spread` broadcasts an eight-bit word across the board.
- `bits_set` ORs the age planes per cell. `high_bits_set` does the same above the lowest bit. `all_bits` ANDs the bits of a word.
- `increment_if` and `decrement_if` propagate carry or borrow across eight bit planes. Both use the same compiled Qwen gates as the movement and collision rules.

The scan backend uses installed integer operators and a pretrained checkpoint for decimal readout. The tick backend constructs a compact Qwen3.5 Boolean logic unit locally by default. Supply `--model` to execute the same plan using a pretrained attention head. [Source, replay input, and browser commands](../examples/snake/README.md#compile-a-turn-program)
