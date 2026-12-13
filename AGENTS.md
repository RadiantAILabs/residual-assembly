# Coding in Residual Assembly

Use `.ra` for readable source beginning with `target qwen.*` and `.tq` for source beginning with `TARDIS`, including benchmark programs. Start with a `target qwen.*` declaration and the closest working example below. Each target has its own grammar, input format, and stopping rule. Check the binding before borrowing an instruction from another target. [Readable bindings](docs/readable-bindings.md) · [Language reference](docs/language.md)

## Choose a target

| Target | Use it for | Example |
|---|---|---|
| `qwen.generate` | Traverse literal input tokens and route a contextual read on each output decision. Use an explicit block and head when the task calls for site control. | [Read backwards](examples/read-backwards.ra) |
| `qwen.compose` | Pass tokens, live tensors or native outputs between operations. Use a native forward for logits or hidden states, and native generation for text. | [Stock Qwen](examples/native/stock.ra) · [Cached continuation](examples/native/resume.ra) |
| `qwen.spans` | Read from selected source spans, apply scheduled residual edits, or control line endings. | [Compose interventions](examples/bindings/compose.ra) |
| `qwen.reversal` | Run the prompted single-token word reversal protocol. | [Model-addressed reversal](examples/bindings/model-reverse.ra) |
| `qwen.lookup` | Find the preceding word for a specified anchor and one-based occurrence. | [Predecessor lookup](examples/bindings/lookup-functions.ra) |
| `qwen.search` | Ground fields in a request and pass them to successive reads of lettered notes. | [Stage cue](examples/search/stage-cue.ra) · [Unread final note](examples/search/stage-cue-unread.ra) |
| `qwen.policy` | Compose typed benchmark operations, branch on their evidence and return a decision. | [Published programs and verification](docs/benchmarks.md) |
| `qwen.records` | Filter and transform mixed ASCII words and integers. | [Reverse words](examples/reverse-records.ra) |
| `qwen.grid` | Scan integer cells or update the arcade registers on each tick. | [Minimum path sum](examples/challenges/min-path-sum.ra) · [Snake](examples/snake/snake.ra) |
| `qwen.counters` | Increment, conditionally decrement, branch, and halt on two unsigned counters. | [Count pairs](examples/challenges/complete-pairs.ra) |
| `qwen.memory` | Read, write, and clear latent payloads in an external bank. | [Rotate slots](examples/challenges/rotate-ring.ra) · [Collect once](examples/challenges/collect-once.ra) |

## Write and run a program

State what the caller supplies, what one step does, and what counts as a result. Keep the problem data separate from the program. For a data-only task, put the literal data in the input fixture and keep instructions and expected answers outside it. If the algorithm needs an unavailable operation, identify that gap before adding a host-side computation.

Prefer an existing expression or instruction when it captures the intended behavior. For example, `take 2 from items else done` consumes items one at a time and jumps on the first empty take. For memory operations, keep payloads as vectors between reads and writes. Preserve the presence bit when the caller needs to distinguish a stored marker from an empty slot.

Run commands from the checkout root. Install the compiler with `python -m pip install -e .`. For live runs use `python -m pip install -e '.[qwen]'` and set `QWEN_MODEL` to a local Qwen3.5-4B-Base checkpoint. [Tested environment](README.md#install)

```sh
ra-compile examples/challenges/collect-once.ra --inspect
ra-compile examples/challenges/collect-once.ra -o /tmp/collect-once.tqc
ra-run /tmp/collect-once.tqc --model "$QWEN_MODEL" --prompt-file examples/challenges/collect-once.json
```

For this fixture the reads return `8`, `4`, empty, empty, with presence bits `true, true, false, false`. The repeated mailbox tests whether clearing persists. Other targets take different arguments, including `--words`, `--anchor` with `--ordinal`, or `--counters A B`. [CLI and trace guide](docs/features.md)

## Verify behavior and explain the result

- Inspect the compiled plan to confirm the selected target, operands, and controls. For equivalent `.ra` and TARDIS `.tq` examples, compare their plans on the same inputs. [Dialect reference](docs/dialects.md)
- Exercise an input that distinguishes the intended operation from an accidental success. For generation, compare the addressed input token with the emitted token. For counters, check the final values and `halted`. For memory, check emitted snapshots and the final bank, including presence and exact payload values.
- Say who performed each data-dependent step. For example, the grid backend computes the recurrence and Qwen decodes the result. For external memory, the caller supplies the requested keys, Qwen routes each opcode and address, and the tensor port applies the update. Report whether you inspected a plan, ran a reference, or executed a live checkpoint. [Qwen backend guide](docs/qwen35.md)

## When extending the implementation

Follow an existing target through the [compiler](src/residual_assembly/compiler), [CLI dispatch](src/residual_assembly/runtime/qexec.py), and [Qwen backend](src/residual_assembly/backends/qwen35). Reuse the dialect validator and executor when adding readable syntax for an existing operation. Keep compiler imports usable with the base installation. For a new operation, document its operands, state effects, and execution owner alongside a runnable example.

When composing operations, include a failing trajectory and a passing control. Verify the actual consumer input, the first divergent decision and the final free-running result. Keep evaluator references out of generation. [Composition checks](docs/composition-contracts.md)

Record observable language changes in the [changelog](CHANGELOG.md). When admitting an operation, set its `stable_since` to the language version in which the admission ships. Declare new operations experimental in the catalog. Promote a scoped contract using the [stable-operation rules](docs/operation-stability.md).

Give each new operation a falsifiable postcondition and a runnable check in the [contract catalog](docs/operation-contracts.md). At an execution handoff, preserve the original request and identify the artifact, cache or tensor the next instruction receives. Compare native passthrough against stock Qwen at the same precision and forward geometry. Report behavioral reliability with its tested input family and denominator. [Native handoffs](docs/native-handoffs.md) · [Scoring reliability](docs/operation-reliability.md)

Run `python -m unittest discover -s tests` for the core suite. To include live memory conformance, set `RA_MEMORY_CHECKPOINT="$QWEN_MODEL"` on that command in the Qwen environment. Check the reported skips before describing coverage. [Test suite](tests)
