# Passing artifacts between Qwen generations

The caller supplies one nonempty UTF-8 prompt and a local Qwen3.5-4B-Base checkpoint. Each `generate` starts a new greedy decode with a fresh cache on the same frozen text model. By default the host schedules calls in program order and routes the declared artifacts. Qwen computes the contextual states, projects the effective state through its vocabulary head, and supplies the logits for every emitted ID.

```sh
printf '%s' 'The capital of France is' > /tmp/prompt.txt
ra-compile examples/composition/handoff.ra --inspect
ra-compile examples/composition/handoff.ra -o /tmp/handoff.tqc
ra-run /tmp/handoff.tqc --model "$QWEN_MODEL" --prompt-file /tmp/prompt.txt
```

The example runs two generations. The first exports its IDs as `pieces` and saves the state that predicts its second emitted ID as `donor`. The second reads `input.tokens + pieces`, replaces its first prediction state with `donor`, and emits its own greedy decision. [Runnable program](../examples/composition/handoff.ra)

| Source construct | Runtime meaning |
|---|---|
| `generate NAME from A + B for N:` | Concatenate one or more token streams in the given order. Stop at the first tokenizer EOS, including that ID, or after N positive-budget decisions. |
| `input.tokens` | The original prompt encoded once without added special tokens. Whitespace and trailing newlines are data. |
| `emit tokens as NAME` | Bind the complete emitted ID stream. A later call can use that name as its entire prompt, append it to another prompt, or use it more than once. |
| `capture final_norm at decision K as NAME` | Save one BF16 vector of width 2560 from the effective vocabulary-head input at zero-based decision K. |
| `capture attention block[B].head[H] at decision K as NAME` | Observe the last query's BF16 source weights at zero-based block B, query head H and decision K. |
| `prompt_argmax(NAME)` in a later prompt | Append the one original producer-prompt ID addressed by the named attention row. |
| `replace final_norm at decision K from NAME` | Supply the named vector directly to the receiver's vocabulary head for decision K. Later steps feed back the receiver's own greedy ID. |

For a prompt with P tokens, decision K reads the normalized residual after block 31 and the final RMSNorm at absolute input position P−1+K. That row predicts the emitted ID at position P+K. A capture and replacement at the same decision capture the effective row after replacement. The body still computes the native state and cache on that step.

Names are unique throughout the program. The compiler checks types, earlier definitions, sites, per-call budgets and one token export per generation. A program has at least two calls. Calls can be independent or connected by explicit handoffs. Capturing or replacing past an early EOS raises an execution error. Loading a compiled plan repeats the binding checks. The default live path uses one CPU BF16 checkpoint per invocation and checks the Qwen text architecture, hidden width, depth and head dimensions. A receiver validates the producing model object's identity and the vector's site, shape, dtype and device.

The JSON plan contains the call graph, names and decision indices. Execution returns `generation_count` and one trace per generation. The trace includes the prompt sources and their half-open ranges, the logical inputs at each decision, and the emitted IDs. Scheduled modes also report physical forward widths and token positions. Residual records identify the producer decision, absolute prediction position, paired winner, shape, dtype and SHA-256 of the contiguous row bytes. The consumer records its native and applied digests and the L2 distance computed in FP32. Vectors and caches stay in memory for the run. Portable artifact files and intermediate-layer residual injection have no binding in this version.

This execution uses separate frozen model calls. The program supplies the routing and replacement schedule. A learned single-pass circuit would have to compute the corresponding routing inside the model's own forward computation.

## Reading a token from learned attention

The attention example takes the same literal prompt and checkpoint as the residual example. It captures block 27, query head 1 on the producer's second decision. The receiver's prompt consists of the producer's emitted IDs followed by one addressed ID. [Runnable program](../examples/composition/attention-read.ra)

```sh
printf '%s' 'The capital of France is' > /tmp/prompt.txt
ra-compile examples/composition/attention-read.ra --inspect
ra-compile examples/composition/attention-read.ra -o /tmp/attention-read.tqc
ra-run /tmp/attention-read.tqc --model "$QWEN_MODEL" --prompt-file /tmp/prompt.txt --execution shared-batched
```

Qwen's eager full-attention module computes the causal, masked softmax after updating its key/value cache. The capture observes the row that the module used to mix values. Eligible blocks are 3, 7, 11, 15, 19, 23, 27 and 31. H indexes one of 16 query heads, including when four queries share a key/value head.

Source positions are zero-based in this producer's own sequence. For a producer prompt of length P, the row at decision K has P+K keys. Its first P keys correspond to the resolved prompt. The remaining keys correspond to the K previously emitted IDs. The last query is at P−1+K. The current winner is recorded separately. At prefill the runtime reads the last of P query rows. At cached decisions it reads the single new query row.

The runtime computes `prompt_argmax` over unmasked positions in [0, P) using those actual BF16 weights. Equal maxima select the lowest eligible position. An empty eligible set, missing weights or incompatible cache/mask coordinates raise execution errors. Sequential execution materializes the address and reads the producer's saved IDs on the host. In eligible scheduled execution each attention producer runs alone with native prefill and cached query shapes. The masked argmax and the gather from the producer's resolved prompt both run on the model device. The receiver embeds the gathered ID together with its other declared prompt terms. For an observing program, the executor checks each prediction row before projecting it or releasing artifacts to dependent calls. Validation and EOS predicates can synchronize during execution. The scheduler materializes the address, IDs, weight and row digest when rendering the result.

The producer's capture records the checkpoint, site, decision, source IDs, prompt length, masked positions and SHA-256 of the entire contiguous BF16 row. The receiver's `prompt_sources` entry records the operation, producer, row digest, source position, weight, selected ID and destination range. The receiver's first `steps` entry shows the IDs supplied to its model body.

## Scheduling independent generations

The default execution mode runs one call at a time in source order. The compiler also accepts programs containing independent calls. Inspect the schedule with `ra-compile examples/composition/shared-branch.ra --inspect`. Wave and call indices are zero-based. Every token prompt term, including a repeated stream, has a destination term index. A prompt_argmax read names its own captured attention artifact. A replacement names its decision and donor. The artifact table identifies each producer, capture coordinates, consuming calls and last use by wave. Once all producers finish, a call is ready. The plan also gives source-contiguous dispatch groups so a later root cannot jump over a waiting consumer. Identical prompt expressions in one dispatch group are candidates for a shared prefill.

```sh
python examples/composition/make_lookup_rows.py /tmp/compose-rows --seed 101
ra-compile examples/composition/shared-branch.ra -o /tmp/branch.tqc
ra-run /tmp/branch.tqc --model "$QWEN_MODEL" --prompt-file /tmp/compose-rows/row-000.txt --execution shared-batched
```

Choose `--execution batched --batch-policy candidate` to evaluate compatible, equal-length independent prompts at native batch width. With `--execution shared-batched`, ready calls that read the same ordered prompt terms share one whole prompt prefill through all 32 blocks and the final RMSNorm. The executor forks the mutable attention, convolution and recurrent cache state for subsequent decisions. Each lane applies its own replacement, performs a vocabulary projection, feeds back its own winner and stops at its own EOS or budget. Artifact tables and cache forks belong to a single run. Subsequent calls can consume generated token tensors on the model device. The host receives EOS control bits when a lane may continue and materializes the generation traces in source order.

The default batch policy, `exact`, preserves singleton kernel shapes for every divergent body and vocabulary projection. It can share a whole identical prompt once, then run independent continuations against private caches. A batched-only request with this policy retains singleton shapes and records the ineligibility of wider kernels. The explicit `candidate` policy permits native batched kernels and, with `shared-batched`, eligible proper-prefix splits. Changed reduction order can affect BF16/FP16 payload bytes or greedy winners. Both policies execute each scheduled operation once. Qualify a candidate by comparing the complete `generations` array against a separate sequential run at the same precision.

Sharing a proper prefix of two distinct prompts changes the model calls. For a prompt of length N cut at C, a cached suffix has N−C query rows and N keys. The decision-zero attention observer expects N query rows and absolute query positions starting at zero. The hybrid model's linear-attention blocks also start the suffix from cached convolution and recurrent state. A stock CPU BF16 comparison on a 66-token prompt found that a 65+1 split changed the bytes of the final prediction row and of the observed attention row. Exact execution keeps each distinct prompt's original prefill geometry. Whole-prompt sharing covers all 32 blocks. Arbitrary intermediate-layer reuse has no composition binding.

The execution report gives actual groups, physical body and head widths, processed token positions, shared positions and layer scope. `resident_attention_edges` counts logical `prompt_argmax` terms in scheduled groups, including repetitions. Two identical receiver prompts can share one physical embedding read. Use the body widths and shared-prefix record to identify that case. `cuda_attention_edges` counts the CUDA subset. Emitted streams have their own `resident_token_edges` and `cuda_token_edges` counters. Custom forward hooks, registered attention or mask callbacks and unsupported modules use the source-order decoder. A whole-request fallback increments `source_order_fallbacks` and records its reason in `execution.fallbacks`. Forward counters cover decoder-owned work. An external hook may do additional work.

Both v1 and v2 compiled plans load through `ra-run`. The loader rebuilds v2 scheduling metadata from the operands and rejects a mismatch. CPU BF16 remains the default. For a resident model call `composition.execute(config, engine, prompt, execution="shared-batched")`. The optional CUDA token/residual binding takes `--device cuda --precision fp16` on all comparison arms. It loads the same checkpoint at FP16, reports the effective binding, checks finite prediction states and logits, and requires BF16 for attention observation. Compare each precision against a sequential run at that same precision.

### Sharing part of a prompt

`proper-prefix.ra` answers a literal lookup question, generates a continuation, then builds two prompts with those emitted streams in opposite orders. Each branch gets two greedy decisions. The right branch applies the lookup's captured row at decision zero. Generate the input rows with the command above. [Program](../examples/composition/proper-prefix.ra)

```sh
ra-compile examples/composition/proper-prefix.ra --inspect
ra-compile examples/composition/proper-prefix.ra -o /tmp/prefix.tqc
ra-run /tmp/prefix.tqc --model "$QWEN_MODEL" --prompt-file /tmp/compose-rows/row-000.txt --execution shared-batched --batch-policy candidate
```

Inspection lists identical *complete* expressions under `same_prompt_forks`. For a branch in a dispatch group with different next terms, `proper_prefix_forks` gives the call indices, common leading terms and each remaining suffix. This optional v2 field describes a symbolic opportunity. Loading a v2 plan without the field checks the entire R2 schedule against the operands.

Only `shared-batched` with explicit `candidate` policy can split a proper prefix. Whole-prompt forks have priority. The executor considers equal-length unpadded siblings and tries the longest common term boundaries first. It checks the actual term ranges and on-device prefix IDs for equality and requires nonempty, pairwise distinct suffixes. Different prompt lengths keep their existing unpadded length groups. The report lists such cross-length candidates under `proper_prefix_geometry_fallbacks`. A failed ID check uses the full prompts and records `proper_prefix_ineligible` in the group. Attention captures or addressed prompt terms are ineligible for splitting. External hooks and unsupported model behavior retain the scheduler's source-order fallback.

For an eligible group, Qwen processes the common tokens once. The executor forks all eight full-attention KV pairs and all 24 pairs of convolution and recurrent states into writable batch rows. It sends each suffix and its absolute text positions to Qwen. The body uses the forked cache to build its causal attention mask. The unpadded gated-delta layers consume their prior state with no padding mask. Each lane's final suffix row predicts its own first output. Its next decision consumes the winning ID with the extended cache. Splitting can change the gated-delta kernel and BF16 reduction order. Compare complete public generations, including captured residuals and replacement digests, with a separately executed sequential run.

In a `proper-prefix-batch` group, `shared_prefix.positions` and `shared_prefix.suffix_positions` are half-open token intervals in each prompt. `proper_prefix_prefills` counts seed forwards, `proper_prefix_positions` counts their physical tokens and `suffix_token_positions` counts actual suffix tokens across lanes. `shared_prefills` counts both kinds of shared prefill, `shared_prefix_token_positions` counts duplicated positions avoided, and `cache_forks` includes each materialized suffix cache row. `prefills_avoided` retains its whole-prompt meaning. `body_forwards` includes the seed and suffix forwards. The public `steps` keep the logical generation inputs so traces can be compared across execution modes.
