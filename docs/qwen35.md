# Qwen3.5 backend

To follow a `for each output token` program from source to logits, start with [execute_prompt](../src/residual_assembly/backends/qwen35/transfer_runtime.py). To understand the universality claim, start with the [decimal cell](../src/residual_assembly/backends/qwen35/qwen_decimal.py). These paths use the frozen checkpoint in different ways.

## Follow one output token

Consider `read(source.next())` on the literal input `oak hat`, using a reversed token cursor.

1. **Address.** The runtime tokenizes the input once and records its source positions. The cursor selects the last source token on the first decision. A different address mode lets the head’s attention scores select a unique peak among the eligible positions. [Source binding and address selection](../src/residual_assembly/backends/qwen35/transfer_runtime.py)
2. **Read.** By default, the runtime intervenes at block 27, query head 1. At the last query position it replaces that head’s attention mixture with the value vector at the selected source position. Several query heads share a value head, so the read explicitly maps between their indices. Qwen applies its learned gate and output projection. A program can also scale an individual head immediately before the projection. [Attention hooks](../src/residual_assembly/backends/qwen35/transfer_runtime.py)
3. **Emit.** The remaining layers and vocabulary projection score tokens. Greedy decoding picks the winner. If the program suppresses line endings, a winning boundary token gives way to the highest-scoring continuation until release. The boundary trace reports both scores and the residual coordinates contributing most to their difference. [Boundary readout](../src/residual_assembly/backends/qwen35/boundary.py)
4. **Continue.** The next forward consumes the emitted token and retained cache. With a clean-prefill plan, the first decision can use logits from an edited prefill and retain state from a second prefill with the block-12 intervention disabled. The cache manifest identifies the state each decision produced, retained, and consumed. [Cache trace format and hashes](../src/residual_assembly/backends/qwen35/cache_trace.py)

An address identifies what one head reads. To check whether Qwen copied the addressed token, use `source_token_position` from each step to index the original token IDs, then compare that ID with the step’s `emitted` ID. The remaining network can favor a different token. [Runnable example](../examples/read-backwards.ra)

## Program one output decision

```text
target qwen.generate
source = input.tokens.reversed()

for each output token:
    value = read(source.next())
    emit greedy using value
```

Run the program on the literal input `oak hat` with the following commands.

```sh
ra-compile examples/read-backwards.ra --inspect
ra-compile examples/read-backwards.ra -o read.tqc
printf 'oak hat' > input.txt
ra-run read.tqc --model "$QWEN_MODEL" --prompt-file input.txt
```

In the JSON result, `text` holds the decoded output. Each entry in `steps` gives the original `source_token_position` and the `emitted` token ID. The runtime advances the cursor, and Qwen makes the output decision. [Runnable source](../examples/read-backwards.ra)

To inspect an intervention, replace the loop body with the following lines. The first line spells out the default read binding. The second and third halve head 5’s gated contribution at the prediction position, before output projection.

```text
    value = read(source.next()) using block[27].head[1]
    at block[27]:
        head[5].output *= 0.5
    emit greedy using value
```

The same `--inspect` command shows the selected read site and output scale after the edit. [Generation target and termination rules](language.md#generation-target)

## Find an operation

| Path | What the runtime supplies | What Qwen supplies |
|---|---|---|
| [Generation interventions](../src/residual_assembly/backends/qwen35/operators/operator_hooks.py) | Ordered residual edits, fitted direction banks, optional RMS restoration | Activations at the intervention sites and downstream token scores |
| [Occurrence lookup](../src/residual_assembly/backends/qwen35/occurrence.py) | A tokenizer-derived spelling table and an installed predecessor lookup for the requested occurrence. The selected mode determines whether to route a read, copy, or emit a return. | Contextual attention values and the vocabulary readout |
| [Record programs](../src/residual_assembly/backends/qwen35/record_runtime.py) and [grid programs](../src/residual_assembly/backends/qwen35/board_runtime.py) | Record predicates and transforms or a grid scan, followed by a residual write of each result token’s embedding | Greedy decoding of the resulting residual |
| [External memory](../src/residual_assembly/backends/qwen35/latent_memory.py) | A caller-owned tensor bank with a payload and presence bit per slot. The [memory port](../src/residual_assembly/backends/qwen35/memory_port.py) applies the routing weights. | Block 19 head 12 selects the opcode and address symbols |
| [Two-counter machine](../src/residual_assembly/backends/qwen35/counter_machine.py) | Growable digit buffers, fixed program wiring and a clock | Decimal digit updates and carry/borrow bits, which compose into zero tests and branch decisions |

The two-counter argument depends on all 40 digit transitions and arbitrarily many steps with growable external storage. It applies to that executor under those assumptions. [Proof and execution cost](two-counter-proof.md)
