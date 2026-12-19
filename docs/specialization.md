# What changes when a frozen model is programmed?

See the [0.2.0 capability catalog and comparison with 0.1.0](graphs.md) for typed `qwen.compose` graphs, all 20 experimental operations and runnable checks.

The [depot and ledger programs](../examples/specialization/README.md) pass two computed quantities into a third call. Two other experiments on Qwen3.5-4B-Base ask different questions. Can changing the wiring of an MLP change its decisions? And when a model produces the required answer, does it stop there?

## Recombining parts of a gate

Split a frozen MLP gate projection into column blocks A and B and split the input at the same position. For a fixed permutation P, the two expressions below agree in exact arithmetic.

```text
Route partial activations    A x_left + P (B x_right)
Rearrange the weights        [A | P B] x
```

Only one contribution moves, before SiLU. The other projections keep their original assignments. Across two prompt conditions, two permutations and 160 depot inputs, the two implementations agreed on **640/640 output winners**. BF16 logits differed by up to 0.0625. This comparison replayed the affected suffix from captured model inputs.

| Intervention on the four-example depot prompt | Correct out of 160 |
|---|---:|
| No edit | 129 |
| Pairwise swaps | 129 |
| Three-way cycles | 141 |

The cycle used one unlabeled calibration input. All 26 changed answers moved from A to B, repairing 19 errors and introducing seven. On 96 fresh pairs with each depot order reversed, the cycle answered both orientations correctly for 79 pairs, up from 63. A threshold chosen **after seeing the outcomes** reproduced 185/192 cycle decisions using the original scores. A shift in answer preference explains much of the effect. The three-call arithmetic program used no gate rearrangement.

## When does the answer end?

We ran the [PTE-Tuning benchmarks](https://github.com/alesha-pro/weird-silicon/tree/063d4e43b0018a066648b13bc0c42a55a02f220c/02-pte-tuning) on Qwen3.5-4B-Base. We transferred the public prompts and scorer. The original author's learned Qwen3-8B permutations have different dimensions. Our 4B RA program instead ran two contexts with a shared generation history. At each decision it used the final normalized state from the five-example context plus 0.25 times its difference from the raw context, then applied the frozen vocabulary head.

| Method on 4B | SQL valid first line /24 | SQL exact /24 | Math exact /24 | SQL exact /64 | Math exact /64 |
|---|---:|---:|---:|---:|---:|
| Raw request | 0 | 0 | 0 | 0 | 0 |
| Instructions and five examples | 24 | 22 | 24 | 54 | 64 |
| Same examples with RA steering | 24 | 20 | 24 | 50 | 64 |
| Rank-8 LoRA on raw requests | 24 | 22 | 24 | 56 | 64 |

The first 24 are a prefix of the full 64. The SQL scorer compares a parsed first-line object with the target. Math requires four tags and the first result value. The raw request omits the required format. Prompting alone matched the best math score and beat steering on SQL. These tests provide little evidence for a reasoning gain from the intervention.

**The first line and the whole response give different answers.** The original RA SQL generations continued past a valid object. All 64 math generations started another task after four correct lines. We added a [live stopping rule](../examples/structured/README.md) and reran the same 128 inputs. The rule reads only newly generated tokens. It stops each SQL row at a complete JSON object and each math row at the newline after the fourth, tagged result line.

| Whole-response check | Original generation | Live stopping |
|---|---:|---:|
| SQL parses as one JSON object | 0/64 | 64/64 |
| SQL object equals the reference | 0/64 | 50/64 |
| Math is exactly the four reference lines | 0/64 | 64/64 |

All 128 new token sequences matched the corresponding prefixes selected by replaying the rule on the original traces. The published exact scores stayed unchanged. The 14 incorrect SQL objects still contained wrong fields or query strings. LoRA stopped cleanly on both tasks without this rule. The five-example baseline continued on both tasks.

At batch size four the two panels required 2,113 decoding steps combined, down from 3,072 (31.2% fewer). This counts steps through the longest active response in each batch. Wall time also depends on prompt processing and the cost of the callback. These [follow-up results](../examples/structured/results.json) use the same public examples inspected during development.

### How much loss comes from stopping?

| Frozen RA program | Content NLL | NLL including EOS | EOS share of total loss | English perplexity with program active |
|---|---:|---:|---:|---:|
| SQL | 0.01959 | 0.18496 | 89.61% | 4.5873 (+13.45%) |
| Math | 0.00244 | 0.19435 | 98.76% | 4.4737 (+10.64%) |

NLL is the pooled negative log-likelihood in nats per token over all 64 gold continuations. The [upstream scorer](https://github.com/alesha-pro/weird-silicon/blob/063d4e43b0018a066648b13bc0c42a55a02f220c/02-pte-tuning/train_eval.py#L66-L112) includes one end-of-sequence (EOS) token per example. The content column removes that token from both the loss and token count. Trimming a decoded response cannot change these probabilities.

The unmodified model's perplexity was 4.0436 on 3,925 scored tokens from 24 English passages. Each comparison kept the task instructions, examples and steering active on the same passage tokens. The delta includes the prompt's effect. The model carried zero learned adapter bytes. The program and demonstrations occupied 1,801 bytes for SQL and 1,352 for math. The original shared router occupied 1,518 bytes. The original runner including live stopping and the CLI occupied 4,017 bytes. In 0.2.0 the runner shares the boundary callback with the graph runtime. These source sizes exclude the common runtime and the cost of running both contexts.
