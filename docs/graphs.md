# RA 0.2.0 capability catalog

## What changed since 0.1.0?

In 0.1.0 a programmer could already run native Qwen, capture tensors, and write Python hooks. In 0.2.0 the programmer can express the following graphs directly in a `.ra` file. The compiler checks the connections and records the resolved operands before a model loads.

| Capability | 0.1.0 | 0.2.0 addition |
|---|---|---|
| Compose computations | Native calls, named artifacts, generation stages and host handlers | Connect arithmetic predictions directly to later operand slots |
| Recombine a gate | A custom hook implements the row routing | Split a gate, route each half independently and run either implementation |
| Compare alternative prompts | Capture states and implement a custom readout | Contrast, steer, rotate label scores, average and select a label |
| End generation | Native stopping and target-specific controls | Test the generated suffix, return early or run a second program step |
| Inspect a program | Existing target-specific plans | Typed inputs, source-order schedule, implicit bindings and emitted value in `ra.composition/4` |

| Operation contracts | [0.1.0](../CHANGELOG.md#010--2026-12-13) at `5b71b5a` | 0.2.0 |
|---|---:|---:|
| Stable | 3 | 3 |
| Experimental | 1 | 21 |
| No stability designation | 356 | 356 |
| Total | 360 | 380 |

All 360 earlier catalog entries are unchanged. The 20 additions below are experimental. The three stable contracts retain their original scope and `stable_since`. Existing programs keep their plan formats. Use the 0.2.0 runtime for graph plans. See the [full catalog](operation-contracts.md) for inherited operations.

## Run a graph

From the checkout root, follow the [installation instructions](../README.md#install). Inspection requires only the base package. Live execution requires the Qwen extras and a local Qwen3.5-4B-Base checkpoint.

```sh
ra-compile examples/graphs/depots.ra --inspect
ra-compile examples/graphs/depots.ra -o /tmp/depots.tqc
ra-run /tmp/depots.tqc --model "$QWEN_MODEL" --prompt-file examples/graphs/depots.json
python -m residual_assembly.contracts graph --json
python -m residual_assembly.contracts graph --check
```

Each row below uses its catalog ID. Run one check with `python -m residual_assembly.contracts graph.cycle --check`, substituting the desired ID. The [tests](../tests/test_graphs.py) use a tiny Qwen model to inspect tensors and control flow. Run with the Qwen extras to exercise those checks.

Start with `target qwen.compose` and declare inputs first. Supply one JSON object containing exactly the named fields. A `digit` is an integer from 0 through 9. A `text` is a nonempty string. Each `let` introduces fresh names. Calls take positional arguments and read earlier names. End with `emit` of a prediction, decision, state or response. The CLI returns the reached `steps`, the `emitted` name and its `output`. Only a satisfied guard can skip later steps. Graphs run one request at a time.

## A. Computational composition

[Depots](../examples/graphs/depots.ra) uses three model forwards. With [this request](../examples/graphs/depots.json), A has 7 available and B has 3. The expected output text is `A`.

```text
target qwen.compose
input digit stock_a, held_a, stock_b, held_b
let available_a = subtract(stock_a, held_a)
let available_b = subtract(stock_b, held_b)
let answer = greater(available_a, available_b)
emit answer
```

```text
stock_a, held_a ── subtract ── soft_bind ──┐
                                            greater ── answer
stock_b, held_b ── subtract ── soft_bind ──┘
```

| Contract | Source | Result and owner |
|---|---|---|
| `graph.bind` | `bind(digit)` | Host reads the tied digit embedding. |
| `graph.soft_bind` | `soft_bind(prediction)` | Host applies softmax over ten digit logits and mixes their embeddings. |
| `graph.add` | `add(a, b)` | Qwen predicts the next token for a sum. |
| `graph.subtract` | `subtract(a, b)` | Qwen predicts the next token for a minus b. |
| `graph.greater` | `greater(a, b)` | Qwen compares A and B and supplies the decision logits. |

The compiler resolves digits to `bind`, predictions to `soft_bind` and existing vectors to identity. The host replaces two placeholder embeddings in fixed prompts. Qwen performs the numerical steps. An intermediate prediction stays in activation space. Emitting a prediction or comparison takes the unrestricted greedy token. Keep intermediate quantities within one nonnegative digit and avoid ties. The compiler cannot guarantee the numerical result or detect overflow. [Ledger](../examples/graphs/ledger.ra) chains two additions into a subtraction.

## B. Computational recombination

The [gate example](../examples/graphs/gate.ra) splits layer 31 at column 1280. If the first three pre-activation sums are as shown below, cycling the right part produces the second column.

```text
original       cycle(right, [0, 1, 2])
A(x) + B(x)    A(x) + D(x)
C(x) + D(x)    C(x) + F(x)
E(x) + F(x)    E(x) + B(x)
```

| Contract | Source | Result and owner |
|---|---|---|
| `graph.split` | `let l, r = split(layer, column)` | Host creates two identity row maps for complementary column ranges. |
| `graph.swap` | `swap(r, i, j)` | Exchange the sources of two distinct rows. |
| `graph.cycle` | `cycle(r, [i, j, k])` | Each destination reads the next listed source with wraparound. |
| `graph.permute` | `permute(r, [2, 0, 1])` | Route the first N rows by a bijection of 0 through N−1. |
| `graph.combine` | `combine(l, r)` | Pair left and right descendants of the same split, in order. |
| `graph.materialize` | `materialize(gate)` | Host copies routed row halves into a temporary matrix. |
| `graph.forward` | `forward(text)` or `forward(text, gate)` | Qwen returns the final normalized state at the last position. |

Routes compose on the current map and preserve unlisted rows. Use layers 0–31, split columns 1–2559 and row indices 0–9215. The hook replaces the last position's gate output before SiLU for that call only. The checkpoint remains frozen. The [matrix variant](../examples/graphs/matrix.ra) trades memory for a single replacement projection. Separate FP32 partial products and a materialized matrix can round differently. Both paths incur hook overhead. The three-row example illustrates the mechanism. Reproducing the calibrated research intervention requires its actual row selection.

## C. State operations and readout

| Contract | Source | Host calculation |
|---|---|---|
| `graph.contrast` | `contrast(a, b)` | Half the difference, (a − b) / 2. |
| `graph.steer` | `steer(a, b, gain)` | a + gain × (a − b). |
| `graph.align` | `align(a, ids, rotation)` | Apply a minimum-norm state correction to rotate selected scores right. |
| `graph.mean` | `mean(a, b)` | Elementwise FP32 average. |
| `graph.choose` | `choose(a, ids)` | Return the highest scoring listed token, breaking ties by list order. |

Compare [contrast](../examples/graphs/contrast.ra) with [alignment followed by averaging](../examples/graphs/aligned.ra). Supply at least two distinct vocabulary IDs as a literal list. Check them against the checkpoint tokenizer, including leading spaces. Rotation ranges from zero through list length minus one. An impossible rotation raises an error. Other vocabulary scores may also change. Emitting a state directly uses the full output head.

## D. Structured generation and fallback

| Contract | Source | Behavior |
|---|---|---|
| `graph.stop_when` | `stop_when("json")` or `stop_when("math")` | Host constructs a suffix test. |
| `graph.generate` | `generate(request, limit, rule)` or `generate(prefix, request, gain, limit, rule)` | Qwen decodes greedily. The paired form steers prefix plus request against request alone at each step. |
| `graph.return_if_satisfied` | `return_if_satisfied(response)` | Return a complete response immediately. Otherwise continue to the fallback. |

The [SQL example](../examples/graphs/sql.ra) requires one parseable JSON object. The [math example](../examples/graphs/math.ra) requires four nonempty tagged lines in order, `[STEP 1]`, `[STEP 2]`, `[CHECK]`, `[RESULT]`, with a final newline. Only the generated suffix counts. EOS or a positive token limit can end decoding before completion. Inspect `output.satisfied` even after the [fallback](../examples/graphs/fallback.ra). The host checks structure only. It neither verifies correctness nor teaches Qwen to emit EOS.

## Evidence and scope

On 2026-12-19 UTC we compiled and ran all nine [programs](../examples/graphs) on frozen Qwen3.5-4B-Base in BF16 on CPU. Each program ran once on the listed fixture.

| Program | Request | Observed output |
|---|---|---|
| `depots.ra` | `depots.json` | `A` after two subtractions and a comparison |
| `ledger.ra` | `ledger.json` | `1` after two additions and a subtraction |
| `gate.ra`, `matrix.ra` | `gate.json` | Both emitted `6` |
| `contrast.ra`, `aligned.ra` | `contrast.json` | Both chose `A` |
| `math.ra` | `math.json` | Four lines ending in `[RESULT] 378`, boundary reached in 69 tokens |
| `sql.ra` | `sql.json` | One JSON object, boundary reached in 49 tokens |
| `fallback.ra` | `sql.json` | First attempt missed the boundary. The paired fallback reached it in 49 tokens. |

The [specialization results](specialization.md) describe the original research implementations. These examples exercise individual mechanisms. Their smoke checks do not establish benchmark accuracy, discovery of new algorithms, or an advantage over equally budgeted text-only composition.
