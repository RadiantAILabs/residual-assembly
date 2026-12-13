# Checking a composed program

A cursor can select the right occurrence and the writer can still emit a different word. A writer can emit every word and the released model can continue generating. A composition contract checks the actual handoffs and the caller's final result on the same free run. It records the first observed violation and the first missing observation separately. A failed check locates where the evidence first disagrees with the reference. A matched intervention can then test a proposed cause. [Operation catalog](operation-contracts.md) · [Statistical reliability](operation-reliability.md)

## Literal generation

From the checkout root, run a literal program on its original input, then evaluate that saved run. The checker uses the checkpoint tokenizer and its local configuration. It makes zero model calls. Set `QWEN_MODEL` to the exact checkpoint used for generation. A literal data file must use the program's single-space record format.

```sh
printf '%s' '166 log key hill 217 leaf rain jar 268 log rug' > /tmp/records.txt
ra-compile examples/literal/mixed-reversal-return.ra -o /tmp/reverse.tqc
ra-run /tmp/reverse.tqc --model "$QWEN_MODEL" --prompt-file /tmp/records.txt > /tmp/run.json
python -m residual_assembly.contracts literal.mixed_reversal \
  --trace /tmp/run.json --input /tmp/records.txt --checkpoint "$QWEN_MODEL" \
  --program /tmp/reverse.tqc
```

Choose `literal.pair_swap`, `literal.deinterleave` or `literal.mixed_reversal` to match the program. The reference independently tokenizes the recorded prompt, locates the separately supplied original data at its input cue, and derives the required ordering from the data. At each free decision it checks the following observations.

| Boundary | Evidence compared |
|---|---|
| Schedule and address | The independent reference position, the bound schedule and the effective address for this decision. Identical words at different positions remain distinguishable. |
| Contextual read | The layer and source position passed to the writer inside each actual attention call at blocks 27 and 31. |
| Output and feedback | The intended token, the unmodified full-vocabulary winner, the effective emitted ID and the preceding token supplied to the next body call. A projection that repairs a wrong winner can produce a correct answer while revealing a failed writer contract. |
| Release and return | Both fitted reads cease after the last source piece. Only horizontal whitespace may follow the last word before LF or EOS. Reaching the cap fails the natural-stop endpoint. The decoded answer must match the independently ordered words. |

Pass the compiled plan or its source with `--program` to check the intended reader and boundary independently of the trace. For `return lf`, the checker compares the LF embedding row, the model winner and the emitted token at the first exhausted decision. For a conditional read it checks the primary winner against the independently addressed source ID, the retry decision, the actual read sites and the total number of body forwards.

The word and line checks use the fitted literal target's strict scoring rule. The reference covers its aligned prompt format. Old traces can identify an incorrect emission or a bad continuation even when observations of the per-layer read and the next body input are absent.

## Ordered semantic reads

Use `search.read` with the JSON output of a direct, unread or relation-directed search program and a separately authored reference. The reference lists the original notes, the expected reads in execution order, the facts each read should receive, and accepted answers. Place accepted intermediate spellings in `values` when a task requires a specific proposition and its accepted forms are known. Omit this field when evaluating addressing alone.

```json
{
  "notes": {"A": "The seal is green.", "B": "Green means proceed."},
  "reads": [
    {"name": "seal", "address": "A", "using": [], "values": ["green"]},
    {"name": "action", "address": "B", "using": ["seal"]}
  ],
  "answers": ["proceed"],
  "return_from": "action"
}
```

```sh
python -m residual_assembly.contracts search.read --trace /tmp/search.json --input /tmp/reference.json
```

Use `search.read.relation --trace` to require a declared relation in the independent reference. A directed read compares the chosen address token with the final token in the value writer's actual first body input and checks the producer and token ranges. Use `literal.retry_fitted --trace` with `--program` to check a compiled conditional copy on its actual permutation.

For each `using` dependency the checker reconstructs the preceding producer's value and source text and compares them with the **facts block in the next reader's actual prompt**. A phrase occurring only in a candidate note cannot satisfy this check. It checks the chosen address, its citation in the original notes, the producer named by the return, and the delivered answer. For an intentional retry, list the expected read attempts in order. For a directed read, add the program's `relation` template to the reference read (for example, `"use of the {seal} seal"`). The checker expands it with the producer's observed value, checks the actual scorer prefix and candidate passages, recomputes the winner from the logged Yes and No scores and follows the selected address to the citation. By default all notes are eligible, including previously read notes. Supply `eligible` in candidate order if the program narrows that set. A missing scorer receipt is reported as incomplete. The comparison audits recorded scores; it does not rerun the checkpoint. Exact accepted answers suit closed-answer tasks. Open-ended implications require an independent meaning judge.

## Result and scope

Exit code 0 means every required observation passed. Exit code 1 means at least one observed obligation failed. Exit code 2 means a clean claim is unavailable because an observation is missing, or because the supplied files cannot be evaluated. The JSON result gives `exact_answer` separately. A historical trace may have an exact answer and an incomplete internal chain. The earliest measured failure can fall after an unobserved handoff. No reference value is supplied to Qwen during inference.

These checks cover the fitted literal programs and ordered direct, unread and relation-directed semantic reads. Other operations retain their individual contracts. Use the [trajectory comparison](../src/residual_assembly/contracts/trajectory.py) when adding a checker for another program. Register its test on the relevant operations, verify a passing and failing run and record the origin of each observed operand.
