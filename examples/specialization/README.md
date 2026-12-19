# Pass two computed digits into a third Qwen call

The [depot program](depots.ra) compares available stock. The [ledger program](ledger.ra) groups credits and charges before computing a balance. Both use three native forwards through the same frozen Qwen3.5-4B-Base checkpoint. The programmer chooses the operations and connects them. Qwen predicts both intermediate values and the final answer.

## Check the results without a checkpoint

From the repository root, run the following with Python 3.10 or later.

```sh
python examples/specialization/verify.py
```

The [verifier](verify.py) reads [960 saved records](predictions.jsonl), checks for repeated inputs within each task, recomputes both intermediate values and the answer, and counts paired wins and losses. Each record contains the four input fields, the prompt and LoRA decisions, and three RA predictions in execution order. Only the verifier computes reference answers.

## Run one input

Follow the [installation instructions](../../README.md#install) and set `QWEN_MODEL` to the local BF16 base checkpoint. Run the Python entry point to supply the projections and embedding hooks declared by the two programs.

```sh
python examples/specialization/run.py --model "$QWEN_MODEL" depots 7 0 8 5
python examples/specialization/run.py --model "$QWEN_MODEL" ledger 4 7 5 1
```

| Program | Field order | First two calls | Final call | Recorded winners |
|---|---|---|---|---|
| Depots | A stock, A held, B stock, B held | Subtract held from stock at each depot | Choose the larger available count | 7, 3, A |
| Ledger | Credit, fee, deposit, refund | Add credit to deposit and fee to refund | Subtract charges from inflows | 9, 8, 1 |

The tested domain is single digits, including all intermediate numbers and final balances. Depot ties are excluded. The example accepts four digit fields and emits unrestricted token predictions. Results can vary with batching and numerical precision.

## What crosses the boundary?

The [binding](run.py) looks up each input digit's embedding and writes the two selected vectors over the final `7` and `1` placeholders in each arithmetic prompt. For Depots the following lines direct both model outputs into the comparator.

```text
native forward result from compare:
    with sites bind(left, right)
    option use_cache = false
    emit output as answer
```

For each incoming model output the binding takes its ten digit logits, normalizes them with softmax and forms a weighted sum of the ten tied embedding rows. It installs both vectors in the last prompt and checks the delivered values. The model can therefore receive uncertainty about an operand even when one digit clearly wins. The runner decodes the unrestricted winners only after all three calls finish.

**A failure to inspect.** On `depots 8 0 8 2`, the recorded intermediate winners were 8 and 6. The comparator returned B. The other miss, `depots 8 0 9 3`, also had winners 8 and 6. Those winners alone cannot tell us whether the soft operand representations or the receiving comparison caused the error.

## Paired results

Each row contains 160 held-out inputs. Repairs count LoRA errors that RA answered correctly. Losses count LoRA successes that RA missed.

| Panel | Prompt | LoRA | Frozen RA | Repairs | Losses |
|---|---:|---:|---:|---:|---:|
| Ledger, original | 142 | 148 | 160 | 12 | 0 |
| Depots, original | 129 | 136 | 160 | 24 | 0 |
| Ledger, stress | 150 | 157 | 160 | 3 | 0 |
| Depots, stress | 93 | 118 | 158 | 40 | 0 |
| Ledger, replication | 154 | 157 | 160 | 3 | 0 |
| Depots, replication | 100 | 114 | 160 | 46 | 0 |

The original panels motivated a follow-up on unused inputs. Depot stock counts had to tie or favor the wrong depot. Ledger required a positive balance with at least one negative pairwise contribution. The replication used the next disjoint block under each rule. Programs, prompts and adapters stayed fixed. Only the two depot follow-ups met the study's five-percentage-point LoRA improvement criterion over prompting. They replicate one selected task distribution.

The prompted and adapted models saw the four fields as text with the rule and development-selected demonstrations. Each adapter trained on 480 records using rank 16 on the last MLP's gate, up and down projections. Prompt and checkpoint selection used 80 development records. All methods scored a single unrestricted vocabulary decision after stripping whitespace.

The program used a handwritten decomposition, fixed demonstrations for its operations and positional access to the digits. The original depot panel took 755 seconds for RA and 347 for LoRA on CPU, excluding loading. The [gate and generation experiments](../../docs/specialization.md) used different interventions.

## Three-call text control

We ran both methods on the same Tesla T4 in FP16 with Qwen3.5-4B-Base, the same demonstrations, the same input order and batches of 16. The text program puts each pair of digits directly in a subtraction prompt. It decodes the top token from each call, inserts those digits into the comparison prompt and tokenizes the prompt again. RA uses the soft digit embeddings described above. Both methods use three forwards with 16, 16 and 48 input tokens.

| Depots panel | Three-call text | Frozen RA | Different decisions |
|---|---:|---:|---:|
| Stress | 158/160 | 158/160 | 0 |
| Replication | 160/160 | 160/160 | 0 |

Both methods produced all 640 intermediate digits correctly. Both chose B on the same two cases where A had 8 available and B had 6. Passing the correct digits as text reproduced the comparison errors. We saw no accuracy advantage from activation transfer on these panels. This control covered Depots only.
