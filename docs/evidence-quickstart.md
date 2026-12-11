# Run evidence and generation programs

Run these commands from the repository root. The standalone evidence example needs the base Python package. Install it with `python -m pip install .`. The two generation examples also need the Qwen dependencies and a local Qwen3.5-4B-Base checkpoint. The deployed semantic writer uses an external frozen numerical runtime.

## Inspect a sentence handoff

```sh
run_dir=$(mktemp -d)
ra-compile examples/evidence/selected-sentences.ra --inspect
ra-compile examples/evidence/selected-sentences.ra -o "$run_dir/selected.tqc"
ra-run "$run_dir/selected.tqc" --prompt-file examples/evidence/selected-sentences.json
```

The input includes the original document, enclosing candidates, ordered roles, accepted selections and original tokenizer encoding. The first witness is `Consent is “pending”.` at characters `[54,75)`. The second is `Éloïse meets Friday 🚲.` at characters `[0,22)` and bytes `[0,27)`. The writer gets those sentences in that order. The enclosing note bounds, token IDs, offsets and content digests let you trace each selection back to the original document. This standalone example runs entirely on the host. [Handoff contract](evidence.md)

## Run the frozen semantic writer

This program takes a single public JSON object with exactly four fields. Supply a string document ID, the unmodified Unicode document, the original question and an ordered list of candidate note bounds. Bounds are zero-based half-open Unicode character pairs or objects with `start` and `end`. The adapter derives the subject, role order, selected sentences, donor states and answer at runtime. [Example request](../examples/evidence/semantic-request.json) · [Program](../examples/evidence/semantic-writer.ra)

The checkpoint, fitted reader and writer, and pinned numerical environment are external dependencies. In that environment, set `RA_EVIDENCE_RUNTIME` to the runtime directory containing `experiment/settings.py` and `output/freeze.json`. Set `RA_EVIDENCE_HOST` to the registered host name for live execution.

```sh
run_dir=$(mktemp -d)
ra-compile examples/evidence/semantic-writer.ra --inspect
ra-compile examples/evidence/semantic-writer.ra -o "$run_dir/writer.tqc"
ra-run "$run_dir/writer.tqc" --prompt-file examples/evidence/semantic-request.json \
  --deployment residual_assembly.backends.qwen35.evidence_deployment:factory > "$run_dir/writer.json"
python -c 'import json, sys; r=json.load(open(sys.argv[1])); print(r["status"], repr(r["result"]["joint"]["primary"]["text"]) if r["result"] else r["reason"])' "$run_dir/writer.json"
```

For the Alder fixture the output is `complete ' approved, Thursday\n'`. Inspect `input.witnesses` for the sentence coordinates and `result.joint.primary` for the free receiver output. A writer abstention includes a reason. For an early stop, inspect the actual emitted token IDs, stop reason and transfers.

The shipped factory acquires the project lock and validates the pinned interpreter, libraries, numerical release and checkpoint. It runs the combined binder, document reader and writer in separate processes. The binder uses host code and frozen embedding readouts. Qwen supplies the native document and role observations, quote and field generations, donor vectors and free joint decode. Host code validates subject proposals, thresholds the native comparisons, hands off original sentences and checks each selected donor. The five-instruction semantic writer uses these specific deployment hooks. [Port contract](evidence.md#implementing-the-deployment-port)

The runtime manifest pins the reader, writer, tokenizer, checkpoint shards and software environment. The public package includes the compiler and deployment adapter. Replaying the 32 historical requests also requires their archived inputs and numerical artifacts.

## Pass artifacts to another generation

Install the model dependencies with `python -m pip install '.[qwen]'` and set `QWEN_MODEL` to your checkpoint.

```sh
run_dir=$(mktemp -d)
printf '%s' 'The capital of France is' > "$run_dir/prompt.txt"
ra-compile examples/composition/handoff.ra -o "$run_dir/handoff.tqc"
ra-compile examples/composition/attention-read.ra -o "$run_dir/attention.tqc"
ra-run "$run_dir/handoff.tqc" --model "$QWEN_MODEL" --prompt-file "$run_dir/prompt.txt"
ra-run "$run_dir/attention.tqc" --model "$QWEN_MODEL" --prompt-file "$run_dir/prompt.txt"
```

The first program appends the producer's literal emitted IDs and replaces one consumer vocabulary-head input with the producer's saved BF16 final normalized residual. Compare the producer digest with the consumer's applied digest and inspect its native digest and L2 difference. The second program captures a learned attention head and appends the original producer-prompt ID selected by its weights. Inspect the consumer's actual input IDs. Both programs schedule separate frozen generations. These two examples demonstrate software behavior independently of the semantic writer's 32 development requests. [Syntax, coordinates and trace fields](generation-composition.md)
