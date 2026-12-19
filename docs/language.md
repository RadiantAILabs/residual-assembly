# Residual Assembly language reference

See the [0.2.0 capability catalog and comparison with 0.1.0](graphs.md) for typed `qwen.compose` graphs, all 20 experimental operations and runnable checks.

The [readable .ra bindings](readable-bindings.md) target all seven TARDIS dialects.

A program specifies the values an operation reads, the state it can change, and the order of execution. A **target** defines the supported operations and resources. Its **backend** implements them for a particular model. A read through an attention head, a lookup in an external bank, and a read of a counter digit use different resources and have different costs.

| Program or input | Entry point | Execution |
|---|---|---|
| `target qwen.generate` source (`.ra`) | `ra-compile`, then `ra-run` | Read an input token through one head, or deliver ordered word spans with the fitted writer |
| [`target qwen.compose` source](generation-composition.md) | `ra-compile`, then `ra-run` | Connect separate frozen generations with emitted IDs, attention-addressed prompt IDs and final normalized residuals |
| [`target qwen.search` source](search.md) | `ra-compile`, then `ra-run --model PATH --prompt-file INPUT.json` | Bind request phrases with `ground`, select a note and generate a field with `read`, then `return` a named artifact |
| Versioned TARDIS source (`.tq`) | `ra-compile`, then `ra-run` | The dialect and plan determine the target, operands, and stopping rule |
| `target qwen.counters` source (`.ra`) | `ra-compile`, then `ra-run --counters A B` | Frozen digit operations on ordered external buffers |
| `target qwen.memory` or TARDIS 0.7 | `ra-compile`, then `ra-run --prompt-file INPUT.json` | Address a bank with read, write, and clear. Values remain latent until emitted. |
| External register requests (JSONL) | `residual_assembly.backends.qwen35.latent_memory` | Read, write, or clear a model-selected slot in a caller-owned bank |

The compiler selects a target from the source declaration. The counter backend also accepts numbered JSON instructions directly. [Setup and commands](../README.md) · [Feature reference](features.md) · [TARDIS instructions](dialects.md)

## Generation target

```text
target qwen.generate
source = input.tokens.reversed()

for each output token:
    value = read(source.next())
    emit greedy using value
```

1. **Bind the source.** `input.tokens` traverses the literal UTF-8 input in tokenizer order. `input.tokens.reversed()` traverses the same positions backwards. Spaces and trailing newlines are part of the input. The runtime owns the cursor.
2. **Read a value.** On each decision, the target takes the contextual value at the current position and routes it through block 27, head 1. This replaces the head’s usual mixture at the prediction position. Native gating, output projection, and later blocks still run.
3. **Emit a token.** The decoder takes the full-vocabulary argmax. One decision uses one model forward. Generation ends when the cursor exhausts the source or Qwen emits EOS. Empty input produces zero decisions.

The execution trace records the source position and emitted token ID for each decision. Inspect the complementary, static information with `ra-compile SOURCE --inspect`. It prints the same versioned JSON plan that `ra-compile SOURCE -o PLAN` saves, including the cursor owner, physical read site, intervention order, decoder, and termination rule. [Runnable source](../examples/read-backwards.ra)

### Explicit head bindings

The loop accepts one bound read followed by optional site interventions and one greedy emission of the bound value. Use four spaces per indentation level.

```text
    value = read(source.next()) using block[27].head[1]
    at block[27]:
        head[5].output *= 0.5
    emit greedy using value
```

`using` selects the head that performs the read. `at` names the block where the indented edits apply. In this target, full-attention sites are zero-based blocks 3, 7, 11, 15, 19, 23, 27, and 31. Head indices range from 0 through 15.

`head[5].output *= 0.5` scales the gated output of head 5 at the last sequence position before output projection. A gain of zero mutes that contribution. Qwen visits blocks in model order. Repeated scales at the same site apply in source order. The decoder can choose the same token under different head scales.

### Literal word permutations

Use the stable explicit return when the program owns the end of the output line. This program reverses the words in a mixed list. [Admission and contract](operation-stability.md#stable-literal-return)

```text
target qwen.generate
source = input.word_spans.permuted(mixed_reversal)
prompt = aligned(input)

for each output token:
    value = read(source.next()) using fitted
    emit greedy using value

on source exhausted: return lf
```

Pass the raw data file to `--prompt-file`. Each record is a lowercase ASCII word (`[a-z]+`) or, for mixed reversal, an unsigned digit string (`[0-9]+`). Use exactly one ASCII space between records and no leading space, trailing space or final newline. Supply at least one word. The program chooses the permutation.

| Operand | Host source schedule |
|---|---|
| [pair_swap](../examples/literal/pair-swap.ra) | Swap neighbors within each adjacent pair. Requires an even number of words. |
| [deinterleave](../examples/literal/deinterleave.ra) | Visit the words at one-based odd positions, then those at even positions. |
| [mixed_reversal](../examples/literal/mixed-reversal-return.ra) | Skip digit records and visit the words in reverse order. |

```sh
printf '%s' '166 log key hill 217 leaf rain jar 268 log rug' > input.txt
ra-compile examples/literal/mixed-reversal-return.ra --inspect
ra-compile examples/literal/mixed-reversal-return.ra -o reverse.tqc
ra-run reverse.tqc --model "$QWEN_MODEL" --prompt-file input.txt
```

`aligned(input)` supplies the operation’s fixed instruction and two worked examples, followed by `Input: `, the caller’s exact bytes, and a newline plus `Output:`. The host tokenizes that complete prompt once to locate word spans. It permutes word **occurrences** and traverses each occurrence’s token pieces in their original order. The trace gives the complete `prompt` and `input_ids`. In `words`, `chars` are half-open intervals relative to the data and `positions` are zero-based absolute prompt token indices. `data_start` locates the data in prompt characters.

For each scheduled piece the host supplies its position. Qwen computes the contextual values and native attention. At blocks 27 and 31 the fitted writer moves each of 16 query-head mixtures toward its addressed V by a signed per-head gain and adds a per-head offset to the pre-sigmoid gate at the prediction position. The native projection, remaining model computation and full-vocabulary greedy decoder produce the token. The bank contains 64 fixed scalars. The prompt, source positions and controls are sufficient to run the program.

This binding runs one list on the CPU in BF16 with eager Qwen3.5-4B-Base attention. The two selected modules use the fitted attention implementation for the addressed decision. Independent model instances can run concurrently. A single list costs one body forward for the fixed prompt stem, then one cached body forward and vocabulary projection per emitted token, including the first decision on the remaining prompt. The decoder feeds back each winner. A generated EOS or any decoded LF ends the run, even during an addressed read. With `on source exhausted: release`, both interventions release after the last piece and decoding continues natively, up to `max(12, source_pieces + 4)` total decisions. Inspect `steps[].source_token_position` (null after release), `source_token` and `emitted` to distinguish the requested read from Qwen’s choice. `text` preserves the full decoded output, `line` holds the text through the first boundary (excluding it), and `stop` records `LF`, `EOS` or `cap`.

With `on source exhausted: return lf`, at the first decision after the scheduled pieces, the runtime supplies Qwen's LF embedding at its final normalization layer. The full vocabulary head chooses the token. If LF loses, subsequent decisions run with the interventions released. Early LF or EOS still ends the run. [Mixed reversal program](../examples/literal/mixed-reversal-return.ra)

The stable conditional literal-copy form `using block[27].head[1] gain 1.5 then fitted on mismatch` first tries the specified attention head. If its vocabulary winner differs from the addressed input token, the program repeats that decision with the fitted writer at blocks 27 and 31, from the original prefix and cache. Each retry adds one body forward and vocabulary projection. Only the accepted pass advances the stream. This predicate requires a literal source ID. A semantic implication needs a different test. [Pair swap program](../examples/literal/pair-swap-retry.ra) · [Trace checks](composition-contracts.md)


## Terms used in a plan

| Term | Meaning |
|---|---|
| **Operator** | A named transformation with an input, result, and effect contract. An **operation** applies it to particular operands. |
| **Primitive** | An operator exposed directly by a target. It can require multiple tensor operations or model forwards. |
| **Instruction** | A source or plan command that invokes an operator or directs control flow. |
| **Function** | A named composition that can be called with arguments. |
| **Site** | A location such as a block, sublayer, head, and hook point. The execution **phase** determines when the site is active. |
| **Control** | A fixed parameter or artifact used to observe or change model computation. Examples include a head gain and a fitted readout. A **control bank** groups these artifacts. |
| **Execution plan** | A compiled description of the operations, operands, bindings, and execution policy for an executor. |

## Values, resources, and effects

A **value** is an operand or result. A **resource** has identity and a lifetime across operations. An **effect** changes a resource’s state. A residual delta is a value. Applying it at a site changes that activation and can affect later computations.

| Resource | Values and lifetime |
|---|---|
| Source sequence | Token IDs, positions, spans, masks, and address weights belong to a particular sequence. One printed word can span several tokens. |
| Model activation | Residual vectors, head values, deltas, and scores belong to a site in one forward. Reading a head value and projecting it into the residual are distinct operations. |
| Model cache | Attention keys and values, and recurrent state where applicable, carry information across decisions for a sequence. Retention, restoration, and replay affect later decisions. |
| Register | A cursor, flag, instruction label, or other declared value persists for its specified lifetime. Its target defines initialization, advancement, and reset. |
| External memory | Addressable slots or streamed words persist under a storage contract that defines ownership, capacity or growth, and presence. |
| Output history | Emitted token IDs accumulate over a sequence. Retraction requires a tentative buffer and a compatible cache policy. |
| Target and control artifacts | A checkpoint, tokenizer, precision setting, and fitted tensors can be shared across invocations. |

Qualify addresses by their space and writes by their destination. A source-token position, memory slot, and instruction label select different things. A residual write changes a forward, a memory write persists a payload, and emission appends a token. A **score** becomes a **predicate** only after a specified decision rule. A **presence** bit distinguishes an empty memory slot from a slot containing a marker as its payload.

## Operation families

| Family | Observable behavior |
|---|---|
| Observe and classify | Read a state, compute scores, and optionally derive tags, bits, or masks. |
| Filter and address | Use eligibility and scores to return weights, a position, a span, or absence. Hard selection needs a rule for ties and empty inputs. |
| Read | Retrieve a contextual value, source embedding, or external payload from a declared resource. |
| Project, write, and modulate | Convert a value into the destination space, then add, replace, scale, or suppress at a site. The contract identifies the reference for a gain and the composition order. |
| Score, choose, and emit | Map a residual to vocabulary logits, select one token, and append it to history. |
| Store and clear | Update a slot or register and define which value the operation returns. |
| Move and branch | Update an address or instruction label from specified operands. |
| Return and halt | End a function, sequence, or run under the declared condition. A safety cap records truncation. |

Count **forwards**, **output decisions**, and **machine steps** separately. A forward evaluates the model once. An output decision chooses a token. A machine step updates the abstract program state. These counts coincide only for targets whose implementation makes them coincide.

## Operator contracts and evidence

An operator contract gives the types, resource, effects, execution site and phase, decision and failure rules, and cost. Document which component makes each data-dependent decision. Possible sources include a pretrained model, fitted control, installed tensor operation, host code, and decoder policy. **Assistant-free** execution requires no interactive assistant during a run. Supplied addresses, reference labels, and task-specific host computation still belong in the description.

For example, the register backend reads a float32 payload and a presence bit. At depth one, Qwen block 19 head 12 selects a register code and opcode from eight ten-token records evaluated in one batch. The binding requires one selected address and instruction. The tensor port returns the designated value and preserves the contents of the bank on read. The caller owns storage. [Python contracts](../src/residual_assembly/language/operators/memory.py) · [Qwen binding](../src/residual_assembly/backends/qwen35/latent_memory.py)

### Two more executable forms

The TARDIS 0.4 occurrence program defines a function that copies the selected source pieces.

```text
FUNC COPY_SELECTED
    READ SOURCE_EMBEDDINGS
    WRITE FINAL_RESIDUAL
    CHOOSE GREEDY
END_FUNC
```

The caller supplies a selection through an installed occurrence operator. The function reads the corresponding embeddings, writes to the final residual, and invokes greedy decoding. The enclosing program requests LF. [Complete source](../tests/fixtures/dialects/lookup-functions.tq)

The two-counter executor accepts named counter source or numbered JSON instructions. Its `decjz` instruction takes a register and two destinations. Frozen Qwen digit operations compute the zero test, movement, and next-label bits while the host streams the external buffers. One source instruction can require many forwards. [Named counter example](../examples/challenges/complete-pairs.ra) · [Numbered program](../examples/transfer.json) · [Storage assumptions and universality proof](two-counter-proof.md)
