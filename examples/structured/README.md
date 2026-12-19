# Stop a structured response during generation

An otherwise correct SQL answer can fail a JSON parser if the model starts a second task. These examples give the caller control over when generation ends. They use the existing `qwen.compose` native generation interface and a Transformers stopping criterion. The checkpoint, logits and task examples stay fixed relative to the original steered generation.

## Try the programs

Follow the [Qwen installation instructions](../../README.md#install). From the repository root, run the following commands with a local Qwen3.5-4B-Base checkpoint.

```sh
python examples/structured/generate.py --model "$QWEN_MODEL" sql \
  'Find average total_due grouped by plan in invoices, returning the top 15.'
python examples/structured/generate.py --model "$QWEN_MODEL" math \
  'Calculate the total cost of 3 turbines at $120 each plus 5% tax.'
```

The command wraps the request in the benchmark's Task and Response format. The [SQL](sql.ra) and [math](math.ra) programs each request a greedy continuation of up to 96 tokens. The [Python binding](generate.py) supplies the input contexts, the activation hook and the stopping rule.

1. **Prepare two contexts.** One branch gets the request with a [SQL](sql.txt) or [math](math.txt) specification and five examples. The other gets just the request. Both branches receive the same generated history.
2. **Steer each decision.** At final normalization the host takes the first branch's state plus a quarter of its difference from the second state. Both branches receive this vector. Qwen's output head chooses the token. The wrapper rejects diverging branches.
3. **Inspect only newly emitted tokens.** The callback starts after the padded prompt width, so complete examples in the prompt cannot end the answer. Each row stops independently. The wrapper omits EOS and batch padding, and the CLI strips surrounding whitespace.

| Program | Stop when | A case that must keep running |
|---|---|---|
| SQL | The generated string parses as one JSON object | A closing brace appears inside a quoted SQL value |
| Math | Four lines begin with the required tags and the nonempty result line ends with a newline | The result so far is `241` and the model may still emit `.92` |

The callback checks only the response boundary. A well-formed object may contain the wrong query. A math result can be incorrect. Native EOS and the length limit remain available if a boundary never appears. A single token containing both the terminator and extra non-whitespace text cannot be split by this callback. It does not remove trailing content after decoding.

For new tasks, define a boundary observable from generated tokens alone. Test a partial answer, a complete one and a batch where the two rows finish at different steps. See the [structured generation results](../../docs/specialization.md#when-does-the-answer-end).
