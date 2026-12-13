# Stable and experimental operations

A stable RA operation is a compatibility promise for one named contract on its declared binding. An experimental operation is available to run and measure while its interface, implementation or evidence may change. Stability covers what an instruction does with its operands. Reliability measures how often its caller gets the intended result on a specified input family.

## Admission rules

| Rule | What the contract must establish |
|---|---|
| **Inputs and result** | Name the operation ID, source spelling, target, checkpoint or runtime, operand types, valid domain, return value and observable postcondition. Specify errors, early exits, misses and exhaustion. A caller must be able to tell success from failure. |
| **Causal order** | Name the producer of each operand and the point when its value is available. A read may use supplied input, earlier emissions, existing memory, or activations already reached in that forward. A later layer or future output cannot steer an earlier layer of the same pass. A completed proposal may steer a new, separately counted pass. State whether the operation needs the complete input or can consume a stream. |
| **Ownership and evaluation** | Identify what the host, tokenizer, installed tensor operation, fitted control and frozen model each compute. Keep reference answers, gold addresses, post-hoc failure locations and evaluator judgments outside runtime. An input-derived address is admissible when the host's role in deriving it is explicit. A claim about a learned Qwen decision requires observing Qwen making that decision. |
| **Effects, handoffs and compute** | List reads and writes to the residual, emitted stream, cache and external memory. Say when an output or state change commits and what the next instruction receives. Document native release or passthrough at applicable handoffs. Count prefills, model forwards, output decisions, candidate branches and retries as applicable. Give a bound or a termination rule. |
| **Conformance and evidence** | Provide runnable source, an inspectable compiled plan, and tests through the supported runtime. Include a passing case and a case that would expose a bypass, wrong source, premature stop or other plausible error. For a composition, check the producer, the actual consumer operand and the final free-running outcome. Compare a proposed repair with its control on matched inputs and report repairs, regressions and compute. Record the model, input family, denominator and evidence type. |
| **Compatibility** | Record the accepted scope and evidence with the operation. Preserve that behavior for existing source and compiled plans. An incompatible change to observable semantics needs a distinct binding or plan version and a migration note. Additional checkpoints and input domains need evidence for their own claims. |

For a statistical promise such as “at least 99% correct,” freeze the population, endpoint, budget and sampling rule before evaluation. Use the existing reliability protocol, including its confidence bound for every family in the claim. An exhaustive check can establish a deterministic claim over a finite domain. A fixed-panel count supports the reported observations. A stable instruction may expose a model decision that sometimes misses if the miss and its handling are part of its public semantics. [Reliability protocol](operation-reliability.md) · [Composition checks](composition-contracts.md)

## Recording a decision

New operations enter the contract catalog with `stability="experimental"`. To promote an operation, record its binding, decision and evidence, exercise the admission rules, then mark that operation `stable` and link its runnable example. An operation listed before this policy may have `stability: null`, meaning it has no recorded admission decision. The existing `status` field describes implementation or dispatch. The catalog JSON includes `stability` and `stable_since`. Promotion records the first language version that carries the compatibility promise. Keep that version on later compatible revisions and add an entry to the [language changelog](../CHANGELOG.md).

```sh
python -m residual_assembly.contracts literal.return_lf
python -m residual_assembly.contracts literal.return_lf --check
python -m residual_assembly.contracts literal.return_lf --evidence
```

## Stable literal return

**Stable.** In the `qwen.generate` literal word loop on Qwen3.5-4B-Base, use `on source exhausted: return lf` when the program owns the end of the output line. The host binds the source schedule from the complete input. At its first exhausted decision the operation supplies the checkpoint's single-token LF embedding to the final normalization layer. The unrestricted vocabulary head chooses the token. There is one boundary forward, inside the normal decision cap. Early LF or EOS ends the run before this instruction is reached. If the model chooses a nonterminal alternative, subsequent decisions run with the writer released. An explicit `release` continues directly with native decoding. [Runnable example](../examples/literal/mixed-reversal-return.ra) · [Binding and budget](language.md#literal-word-permutations)

The fixed panel contained 64 mixed reversals, 64 pair swaps and 64 deinterleaves. Return produced 192/192 exact terminated lines against 188/192 with release. All 1,536 content tokens were identical. Tests also exercise a losing LF proposal, early EOS and a substituted boundary vector. The accepted contract is the one-shot write and decoder behavior at a **known** endpoint. Learning when an open-ended answer is complete requires separate evidence. [Measurements](../src/residual_assembly/contracts/qualification.py) · [Runtime tests](../tests/test_literal_policies.py)

## Stable conditional literal writer

Use `literal.retry_fitted` when the program needs to try a single-head copy and inspect whether it delivered the addressed input token. On the Qwen3.5-4B-Base BF16 CPU literal binding, block 27 head 1 produces a proposal with gain 1.5. The host compares that completed pass's full-vocabulary winner with the token at the **current input address**. On agreement the runtime accepts the proposal and its cache. On disagreement it discards the fork and runs the fitted blocks 27 and 31 from the same original input and cache. The second winner can also miss. The program emits once and advances only the accepted cache.

Count one stem prefill, one body forward per emitted token and one additional forward per mismatch. Candidate logits become available after the primary forward. The standalone single-head proposal remains experimental. On the fixed 32-list panel, single head solved 7, retry solved 32 and always fitted solved 32. Retry took 396 body forwards against 344 for always fitted. Prefer the fitted writer directly when the goal is accurate copying at lower compute on these inputs. The retry compares literal IDs; an inferred answer needs a different acceptance predicate. [Runnable pair swap](../examples/literal/pair-swap-retry.ra) · [Contract tests](../tests/test_literal_policies.py)

## Stable relation-directed read

Use `search.read.relation` for the stock Qwen3.5-4B-Base CPU BF16 form `read value = "question" using facts by "relation"`. The host expands the relation with already bound facts. For each eligible note Qwen scores Yes and No. The host selects the largest logit difference, with ties resolved in eligible order, even if all scores are negative. The value generation receives the full read prompt and the selected label token. A successful read binds the generated value with its source address. An empty candidate pool yields `empty`; an unparseable value yields `invalid` and retains any selected address in history. A well-formed answer can cite the wrong note or make an unsupported claim.

For **k** eligible notes, selection uses one shared prefix forward and ⌈k/4⌉ candidate-batch forwards. The writer uses up to 18 output decisions by default, or its explicit `for N tokens` limit. An empty pool incurs no scorer or writer forwards. Caller-provided native handoff overrides appear separately in the trace. This contract covers the relation mode; programs supply the sequence of reads and the requested relations. [Runnable stage cue](../examples/search/stage-cue.ra) · [Search reference](search.md) · [Scorer and receiver tests](../tests/test_search_runtime.py)

On eight stage-manager packets the final source and cue were correct on 8/8, and all three citations plus the cue on 7/8. A direct final read had 2/8 correct cues and 1/8 fully grounded chains. Across those final reads the direct control used 116 body forwards; the directed form used 16 scorer forwards plus 110 writer forwards. The remaining failure began at the first source. These counts describe the fixed panel. [Recorded endpoints](../src/residual_assembly/contracts/qualification.py) · [Checking the actual handoff](composition-contracts.md)
