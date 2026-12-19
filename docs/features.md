# Residual Assembly feature reference

See the [0.2.0 capability catalog and comparison with 0.1.0](graphs.md) for typed `qwen.compose` graphs, all 20 experimental operations and runnable checks.

Look up the operands, execution owner and postcondition for an instruction in the [operation contracts](operation-contracts.md). Use the [native handoff bindings](native-handoffs.md) to run Qwen's own forward or decoder between operations.

A deployment can also register a trusted stage handler on an existing compiled program with `ra-run --handoff MODULE:FACTORY`. The handler receives the original request, the reached instruction and its live artifacts. A typed projection feeds the next step on that same run. Standard output keeps the program's result. Standard error includes the handler name and projection receipts. A handler can call a compiled native subprogram. Those calls have their own forward cost and execute outside the invoking handler's scope. Register a child handler explicitly to observe the subprogram. The following example asks Qwen to propose a claim after the search has chosen its evidence, then resumes verification with the same reader.

```sh
ra-compile examples/handoffs/check-read.ra -o /tmp/check-read.tqc
PYTHONPATH=examples/handoffs ra-run /tmp/check-read.tqc --model "$QWEN_MODEL" \
  --prompt-file examples/handoffs/lamp.json --handoff check_read:claim_handler
```

The [interpreter handoff guide](interpreter-handoffs.md), [generation stage guide](generation-stage-handoffs.md) and [structured stage guide](structured-handoffs.md) list the observed values, projection rules and execution owners for each target.

Use the [readable .ra bindings](readable-bindings.md) to target reversal, source spans, occurrence lookup, grid scans, and record pipelines.

Use this page to choose an interface in the core distribution. The declaration at the top of a program determines which instructions it can use. For the meaning of a site, value, resource, or effect, see the [language reference](language.md). For checkpoint and dependency requirements, see [installation](../README.md#install).

| I want to… | Start here | What computes the result |
|---|---|---|
| Control what one head reads on each output token | [Generation syntax](language.md#generation-target) | A runtime cursor addresses an input token. Qwen gates and projects its contextual value and chooses the output. |
| Reverse single-token words, bind source spans, steer residuals, or delay a line ending | [TARDIS 0.1–0.3](dialects.md) | Depending on the plan, attention or a cursor supplies the address. Fitted controls can edit activations before greedy decoding. |
| Find the word preceding a particular occurrence | [TARDIS 0.4](dialects.md#04-occurrence-lookup) | An installed tensor lookup finds the span. The executor writes source embeddings and Qwen scores the vocabulary. |
| Scan a grid or transform mixed word/integer records | [TARDIS 0.5–0.6](dialects.md#05-grid-scan) | Installed operations compute the result. The model decodes the sequence of residual writes. |
| Store and retrieve vectors across calls | [External latent memory](#external-latent-memory) | Qwen selects the opcode and address. A tensor bank holds the payloads. |
| Pass selected sentences into a semantic writer | [Evidence operations](evidence.md) | The host constructs exact original-document references. The deployment provides native sentence observations, quote and field reads, and free joint generation. |
| Follow a request through several lettered notes | [Ground and read notes](search.md) | Qwen generates fields and scores addresses. The program supplies the questions, operands and choice of read. |
| Check a claim, retry a read, or write from selected reports | [Evidence flow](evidence-flow.md) | Qwen judges the selected evidence and generates the answer. The host applies the branches and carries exact source slices into the writer. |
| Pass tokens, a prediction state, or an attention-addressed token between generations | [Generation composition](generation-composition.md) | Qwen produces the artifacts. The program names them and specifies their consumer. |
| Run a program with increments, conditional jumps, and halt | [Two counters](#two-counters) | Frozen Qwen digit operations compute updates and branch bits over external digit buffers. |
| Use fitted classifiers, source selection, or multi-head writes directly | [Python operators](#python-operators) | PyTorch modules apply the supplied fit or head gains to model tensors. |
| Compile or play Snake | [Snake arcade](#snake-arcade) | The 15×17 arcade runs a `qwen.grid` tick program on a compact Qwen gate unit. |

## Compile, inspect, and run

For the selected-sentence operation, the deployed semantic writer, and the two-generation examples, follow the [evidence and composition quickstart](evidence-quickstart.md).

For generation and TARDIS source, use `ra-compile SOURCE --inspect` to print a resolved JSON plan, or `ra-compile SOURCE -o PLAN` to save it. Loading validates the plan against its target. The Python equivalents are `compile_program(path)`, `build_plan(config)`, and `load_plan(path)`. Compilation needs only the base package. [Compiler API](../src/residual_assembly/compiler/__init__.py)

Run a saved plan with `ra-run PLAN --model "$QWEN_MODEL"`. Supply `--words` for TARDIS 0.1, or `--prompt-file FILE` for generation and TARDIS 0.2–0.7. Occurrence lookup also takes `--anchor WORD --ordinal N`. The plan determines whether the file holds literal data or a formatted prompt. The readable generation target preserves every UTF-8 input byte after decoding, including trailing newlines. Counter plans take `--counters A B` and an optional `--cap N`. [CLI dispatch](../src/residual_assembly/runtime/qexec.py)

## Inspect a generation decision

| Question | Where to look |
|---|---|
| Which site did the program bind? | Inspect the plan. The readable target resolves a default read to block 27 head 1 and lists any explicit sites and head scales. |
| Did the output match the address? | On source-span and readable generation runs, compare the original token at `steps[].source_token_position` with `steps[].emitted`. A missing selection leaves the native read in place. |
| Why did a newline or EOS win? | TARDIS 0.3 `OBSERVE BOUNDARY` records the strongest boundary and continuation, their logits, the reconstructed margin, signed contributions, and the final normalized hidden vector. Suppression records whether the decoder vetoed the native winner. |
| Which cache did the next token consume? | Add `--cache-trace DIR` to a readable generation or 0.2/0.3 run. Use a fresh directory. The manifest identifies consumed, decision, and retained caches, including a separate clean prefill when applicable. It records tensor shapes, dtypes, norms, and SHA-256 hashes for attention and recurrent state. Add `--cache-tensors` to save exact safetensors snapshots. |
| How much did an edit change the read or logits? | In Python, `execute_prompt(..., trace_scores=True)` adds the mixture change when measured, winner margin, logit hash, and available operator witnesses to the steps. Passing `config=None` runs the dense path. |

[Generation walkthrough](qwen35.md#follow-one-output-token) · [Decision trace implementation](../src/residual_assembly/backends/qwen35/transfer_runtime.py) · [Cache manifest](../src/residual_assembly/backends/qwen35/cache_trace.py)

## External latent memory

Each slot stores a CPU float32 vector of model width (2,560) plus a presence bit. Addresses use the alphabet `D I J K M`. At address depth *d*, the bank has 5ᵈ slots and each key has exactly *d* symbols. Block 19 head 12 selects one opcode and one address digit per batched comparison. Ambiguous routing raises an error. A read preserves the bank, a write stores the payload and sets presence, and a clear restores the empty row. Each returns the addressed value **after** the operation. [Memory contract](../src/residual_assembly/language/operators/memory.py) · [Backend](../src/residual_assembly/backends/qwen35/latent_memory.py)

### Writing a persistent slot

Persistent register writes are available through `target qwen.memory`, TARDIS 0.7, JSONL, and Python. Compiled programs take an ordered address list and optional initial writes as JSON data via `--prompt-file`. Use `--load-bank` and `--save-bank` to carry a tensor bank between programs. [Compiled examples](../examples/challenges/README.md#rotate-a-ring-of-latent-values)

The JSONL interface accepts `{"op":"B","key":"DI","payload":"8"}` at depth two. Use `A` to read, `B` to write, and `C` to clear. CLI payloads must tokenize to one piece. The Python interface accepts latent vectors directly. Create a bank with `memory.empty_bank()`, then thread the returned bank through `bank, value, present = memory.advance(bank, opcode, key, payload)`. The payload argument is used on writes. Consult presence to distinguish an empty slot from a stored minus sign.

```sh
printf '%s\n' '{"op":"B","key":"DI","payload":"8"}' |
  python -m residual_assembly.backends.qwen35.latent_memory "$QWEN_MODEL" --depth 2 --save-bank bank.pt
printf '%s\n' '{"op":"A","key":"DI"}' '{"op":"C","key":"DI"}' |
  python -m residual_assembly.backends.qwen35.latent_memory "$QWEN_MODEL" --depth 2 --load-bank bank.pt
```

The second command reads and then clears the slot in its working bank. To persist those changes, also pass `--save-bank bank.pt` on that invocation. For examples of moving a vector without decoding it and using presence to implement collect-once semantics, see the [latent memory challenges](../examples/challenges/README.md#rotate-a-ring-of-latent-values).

### Collect each mailbox once

This program collects each requested mailbox once. The read takes a snapshot, so the program can emit the original value and presence bit after clearing the slot. A repeated request then reports an empty mailbox. [Readable source](../examples/challenges/collect-once.ra) · [TARDIS instructions](../examples/challenges/collect-once.tq)

```text
target qwen.memory
for slot in requests:
    entry = read(slot)
    clear(slot)
    emit entry
```

```sh
ra-compile examples/challenges/collect-once.ra -o collect.tqc
ra-run collect.tqc --model "$QWEN_MODEL" --prompt-file examples/challenges/collect-once.json
```

## Two counters

Start with `target qwen.counters` and declare two distinct registers with `counters a, b`. Use labels for instruction destinations. `inc a` increments and falls through. `inc a -> loop` jumps after incrementing. `take a else done` jumps to `done` when empty and otherwise decrements and falls through. `take a else done -> loop` selects an explicit success destination. Use `take N from a else done` for a positive literal count. It consumes items one at a time and jumps to `done` on the first empty take. An optional `-> label` runs after all N takes succeed. The compiler emits one conditional decrement per item, so counted and expanded forms have the same runtime cost. Include exactly one `halt`. The equivalent numbered JSON instructions are `["inc", register, next]`, `["decjz", register, zero, positive]`, and `["halt"]`. [Named source](../examples/challenges/complete-pairs.ra) · [JSON source](../examples/transfer.json)

```sh
ra-compile examples/challenges/complete-pairs.ra -o pairs.tqc
ra-run pairs.tqc --model "$QWEN_MODEL" --counters 3 0 --cap 10
```

The initial values are unsigned decimal strings. JSONL trace rows report the clock, both padded counter words, one-hot instruction state, and halt bit. A cap stops observation after the given number of machine steps, so inspect `halted` on the final row. The universality argument applies to the two-counter executor given deterministic behavior on all 40 digit transitions, growable digit buffers and arbitrarily many clock steps. [Proof, costs, and storage assumptions](two-counter-proof.md)

### Run the register and counter examples

From the checkout root, run the register operations, counter transfer and core test suite.

```sh
python -m residual_assembly.backends.qwen35.latent_memory "$QWEN_MODEL" < examples/registers.jsonl
python -m residual_assembly.backends.qwen35.counter_machine "$QWEN_MODEL" examples/transfer.json 2 9
python -m unittest discover -s tests
```

## Python operators

These lower-level interfaces expose fitted decisions and activation edits for custom runners. Their inputs are tensors from the relevant model site.

| API | Input and effect |
|---|---|
| `DigitReadout` | Scores RMS-normalized embeddings with the packaged fit. `logits` returns scores and the forward call thresholds at zero. [Digit predicate](../src/residual_assembly/backends/qwen35/operators/digits.py) |
| `WordBoundary`, `CachedWordBoundary` | Tag positions as outside, word start, or continuation. The first uses a lexical fit. The cached version combines spacing and digit bits, with a linear or quadratic spacing fit. Supply the boundary fit file. [Word boundaries](../src/residual_assembly/backends/qwen35/operators/boundaries.py) |
| `SourceSelector` | Takes 112 first-decision attention rows per example and one Boolean digit flag per position. Returns anchor and predecessor indices and an ordinal estimate. A tied or nonfinite peak yields index −1. [Source selector](../src/residual_assembly/backends/qwen35/operators/addressing.py) |
| `signed_read`, `joint_read`, `GatedWriter` | Move a native mixture toward an addressed value by a signed gain, independently per query head for a joint read. A negative source index preserves the lane’s mixture. The writer accepts caller-supplied gains and gate offsets for 16 heads at blocks 27 and 31. [Reads](../src/residual_assembly/backends/qwen35/operators/addressing.py) · [Writer](../src/residual_assembly/backends/qwen35/operators/writes.py) |
| Occurrence `Machine.run` | Compares batch lanes with roles `dense`, `native_gain`, `count_head`, `copy_native`, or `copy_return`. These expose native decoding, first-decision amplification or span-restricted attention, and embedding copy with either native or explicit return. [Occurrence runtime](../src/residual_assembly/backends/qwen35/occurrence.py) |

## Snake arcade

Run `python examples/snake/play.py` for the 15×17 arcade. Its compact logic unit applies Boolean gates to external board registers, with timed movement, steering, collisions, growth, and random food. Pass `--model PATH` to run the gates on a frozen Qwen3.5-4B-Base checkpoint, `--program PATH` to play a saved tick plan and `--port PORT` to choose the local port. [Play instructions and implementation details](../examples/snake/README.md)

## Research results and reproduction

The separate `residual-assembly` research checkout indexes experimental operations in `programs/OPERATIONS.md`, per-operation benchmarks in `programs/operation-benchmark/README.md`, and reproduction commands in `REPRODUCING.md`. Use those records for measured reliability, prompt-transfer experiments, arithmetic task switching, and control ablations. The tables above describe interfaces shipped in `residual-assembly-core`.
