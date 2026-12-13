# Native forward, generation and cached continuation

`target qwen.compose` can run the loaded model once with `native forward` or invoke Hugging Face generation with `native generate`. Either call can appear before, between or after RA operations. One native call is a complete program. [Stock program](../examples/native/stock.ra) · [Mixed program](../examples/native/interleaved.ra)

```ra
target qwen.compose
native generate answer from input.native for native:
    emit output as response
    emit tokens as completion
```

```sh
ra-compile examples/native/stock.ra --inspect
ra-compile examples/native/stock.ra -o /tmp/stock.tqc
ra-run /tmp/stock.tqc --model "$QWEN_MODEL" --prompt-file examples/native/prompt.txt
```

The default CLI loads the local Qwen text engine and tokenizes the exact UTF-8 file once, including trailing whitespace, without added special tokens. The native call receives the tokenizer's tensor mapping, including its attention mask. HF owns model forwards, generation configuration, sampling, cache handling and termination. The JSON trace prints emitted IDs when the program requests a token export. An in-process caller can also retrieve the actual return object, including scores, sequences and any model-specific fields.

## Generation and artifact types

| Source | Value and execution owner |
|---|---|
| `input.native` | The invocation's original model-input mapping. A native call taking this argument receives all its fields. |
| `input.request` | The original application object passed as `request=`. The default CLI supplies the prompt string. Host projections and site factories can request it alongside later artifacts. |
| `input.tokens` | One row of integer IDs from the original `input_ids`, including any padding. This projection is evaluated on use. |
| `native forward f from mapping:` | Call `model(**inputs, **forward_kwargs)` once. Token prompts and attention-addressed IDs also work. A forward has no budget, decoding step or suffix. |
| `native generate g from mapping for native:` | Call stock generation with the supplied model inputs and HF settings. HF determines length and stopping. |
| `native generate g from ids + input.tokens for N:` | Construct a fresh single-sequence `input_ids` tensor from those exact streams in order and call stock generation with `max_new_tokens=N`. Token concatenation carries only IDs. |
| `prompt_argmax(focus)` in a token prompt | Read the original producer-prompt ID addressed by a captured RA attention row. Native receivers record the selected source position, ID and destination position. |
| `option KEY = JSON` | Supply a kwarg on the enclosing call, such as `option output_hidden_states = true` on forward or `option do_sample = false` on generate. |
| `emit output as raw` | Bind the native return object by reference. This works with an opaque output or multiple sequences. |
| `emit cache as state` | Bind the exact `past_key_values` field by reference. For generation, request `return_dict_in_generate` and caching. A forward can return its cache directly. An absent cache raises an error. |
| `emit tokens as ids` | For one decoder-only input and one returned row, check the complete input prefix and bind the returned suffix as integer IDs. Both a sequences tensor and a structured result with a `sequences` field are supported. |
| `generate g from ids for N:` | Use the existing RA greedy executor and its `emit`, `capture`, `replace` and attention-addressed prompt operations on the same engine. Each RA decoder starts a fresh cache. |
| `project p = f(a, b) as native_inputs` | Call the registered host projection with the named arguments in order. Bind the resulting mapping for a native call. Use `as tokens` for a one-dimensional stream of nonnegative integer IDs. |
| `project p = f(a, b) as artifact` | Bind any Python value by reference, including `None`, a tensor with its gradient graph, or a vendor object. Another host projection or site factory can receive it. A projection declared `as tokens` or `as native_inputs` adapts it for a model call. |
| `resume p from mapping after raw` | Bind a checked, single-sequence `resumed_inputs` mapping for native generation. The host extends the mask and HF advances the same mutable cache. |
| `with sites f(a, b)` inside a native call | Pass the selected artifacts to the registered site factory. Its handlers run inside this native call under the backend's `native_sites` context. |

Names are unique within an invocation. The compiler resolves producers in source order and checks each use against its declared type. For example, using a cache directly as a token prompt, replacing an RA final residual with a raw HF output, and selecting an artifact before it exists are compile errors. Host functions receive only the explicitly listed arguments. The executor checks token streams and native mappings when publishing them. Opaque artifacts keep their original identity and may contain any value.

### Budgets and EOS

A positive `for N` supplies HF's per-call `max_new_tokens`. HF can stop earlier for EOS, a stopping criterion or another native rule. A length setting in a supplied `GenerationConfig` follows HF's ordinary kwarg precedence. Providing a second explicit length kwarg alongside `for N` is an error. With `for native`, the program supplies no length kwarg of its own. The caller can use the model's defaults, a `GenerationConfig`, or per-call kwargs.

The token export preserves every returned suffix ID, including EOS. The host neither cuts at a guessed EOS nor pads to the budget. A later instruction runs even if an earlier generation emitted EOS. Each RA call has its own positive budget, uses the RA greedy loop, and stops on its tokenizer EOS or its budget. In the trace, a native `limit` of `null` means the source delegated length to HF. The trace does not infer a stopping reason from the number of returned IDs.

## Native → RA → native

```sh
ra-compile examples/native/interleaved.ra -o /tmp/interleaved.tqc
ra-run /tmp/interleaved.tqc --model "$QWEN_MODEL" --prompt-file examples/native/prompt.txt
```

The first native call exports its draft IDs. The RA reader consumes the original IDs followed by the draft and saves its final normalized prediction row. A second RA call receives the original prompt and uses that saved row for its first vocabulary projection. The last native call receives the original IDs and the RA writer's actual emitted ID. Compare the reader's capture digest with the writer's applied digest, then check the last native call's `prompt_ids` against those streams. [Interleaved source](../examples/native/interleaved.ra)

## In-process API

```python
from pathlib import Path
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.native_program import execute

config = compile_program(Path("examples/native/stock.ra"))
result = execute(config, model, processor_inputs,
                 generation_configs={"answer": generation_config},
                 generation_kwargs={"answer": {"logits_processor": processors}})
raw_output = result.artifacts["response"]
new_ids = result.artifacts["completion"]
trace = result.report()
```

The caller supplies its already loaded model and processor mapping. Per-call generation configs, processors and other Python kwargs retain their identities. For a program containing RA `generate`, also pass `engine=engine` with `engine.model is model` and the engine's precision. Each invocation has a fresh artifact table. The result retains the live objects for subsequent in-process consumers. The trace records operation owners, source references and requested exports. It serializes the token IDs independently of raw outputs, tensors and caches.

Use `emit output` and an explicit host projection for batched results, beam alternatives, encoder-decoder sequences, embedding-only inputs, or vendor-specific output objects. Such formats require a caller-defined row choice and coordinate system. For ordinary decoder-only rows, the built-in suffix projection verifies that the returned IDs begin with the supplied prompt. A mismatching prefix raises an error.

### Forward kwargs and autograd

A plain forward expands the complete input mapping and preserves the caller's training, gradient and inference modes. Use `forward_kwargs={"probe": {"labels": labels, "output_hidden_states": True}}` with `execute` or the CLI's `Deployment`. Each value goes to that forward by reference. The result of `emit output` is the model's complete return object, including any loss, logits, hidden states, attentions and cache it supplied. A caller can backpropagate through it.

`generation_configs` and `generation_kwargs` take native generation names. `forward_kwargs` takes native forward names. Duplicate program names, source and registered kwargs for the same key, and settings registered to the wrong kind of call fail before execution. When an input mapping comes from a host projection, the executor checks for conflicting kwargs as soon as the mapping is available.

## Single-sequence cached continuation

```ra
target qwen.compose
native generate prefix from input.native for 3:
    option use_cache = true
    option return_dict_in_generate = true
    emit output as raw
resume next_inputs from input.native after raw
native generate continuation from next_inputs for 2:
    emit tokens as ids
```

```sh
ra-compile examples/native/resume.ra -o /tmp/resume.tqc
ra-run /tmp/resume.tqc --model "$QWEN_MODEL" --prompt-file examples/native/prompt.txt
```

`after` takes a generation's output export. `from` must name the same mapping that supplied that generation. The producer must return a longer sequence containing the original IDs and an HF `DynamicCache` covering exactly all but the last returned ID. The host binds the complete `raw.sequences` tensor, the same `raw.past_key_values` object and the extended attention mask. Transformers 5.21.0 uses the full mask length to slice the input down to its unconsumed token. The resumed call has its own budget and can export a structured output for a further `resume`. [Source](../examples/native/resume.ra)

The built-in accepts one nonempty decoder-only integer ID row, with an optional matching binary attention mask. An explicit mask may have left padding. The host preserves its dtype, device and padding, and appends one visible position per actual returned ID. For an omitted mask it uses the producer's HF pad/EOS settings to infer the original mask. The ordinary greedy and single-row sampling paths use the dynamic cache, including Qwen's attention, convolution and recurrent state. The resumed call must enable caching and let HF use the supplied cache.

The host checks the original IDs and mask, returned sequence, cache identity and reported cache length. It checks the bound prefix again just before dispatch. A second branch using a cache advanced by the first branch fails. Callers retaining live cache references own any edits to their tensor contents. Position IDs, token types, multimodal fields, external initial caches, beam or assisted generation, classifier-free guidance and custom model kwargs require an explicit application projection. A plain forward also needs its own cache-input preparation because it receives exactly the tensors the caller supplies.

An application can declare `project next_inputs = prepare_next(input.request, input.native, raw, kv) as native_inputs` after exporting `raw` and `kv`. Its registered function receives all four objects and owns position updates, row selection and any cache fork required by that model.

### Run the interleaved example

```sh
ra-compile examples/native/forward-resume.ra -o /tmp/forward-resume.tqc
PYTHONPATH=examples/native ra-run /tmp/forward-resume.tqc --model "$QWEN_MODEL" \
  --prompt-file examples/native/forward-resume.json --deployment forward_resume:deployment
```

The packet supplies literal IDs, an attention mask and a separate boolean selection mask. The first forward returns the hidden states. Two host projections extract the last hidden layer and select the marked row. A host handler places that row at the final norm of the scoped forward. A host argmax reads its logits and sends the chosen ID to the RA decoder. HF resumes the earlier draft using its live hybrid cache. The final forward receives the RA and continuation IDs together. [Source](../examples/native/forward-resume.ra) · [Packet](../examples/native/forward-resume.json) · [Host bindings](../examples/native/forward_resume.py)

## Application packets and host projections

The selection example accepts a JSON packet containing existing prefix IDs and two selection indices. Its deployment creates the first model input tensor directly and preserves the packet as `input.request`. The host projection receives the packet, original tensor mapping and first native output. It selects positions in the requested order and appends the generated suffix by tensor slicing. The second native call consumes that mapping. For the supplied fixture, its prompt starts with IDs `5, 7`. [Program](../examples/native/selection.ra) · [Packet](../examples/native/selection.json) · [Deployment](../examples/native/selection.py)

```sh
ra-compile examples/native/selection.ra -o /tmp/selection.tqc
PYTHONPATH=examples/native ra-run /tmp/selection.tqc --model "$QWEN_MODEL" \
  --prompt-file examples/native/selection.json --deployment selection:deployment
```

A CLI deployment factory returns `native_program.Deployment`. Its optional `prepare(engine, file_bytes)` returns `(model_inputs, original_request)`. Binary protocols, chat templates, multimodal processors and existing RA packet formats belong in that application adapter. A projection may call an existing RA executor with its original request and use a selected artifact to build the next model input. The caller selects importable deployment code. The source program resolves function names in the deployment's registries.

## Same-pass site scopes

The borrowed-logits example uses HF's per-call logits processor. RA captures a normalized row, and the host puts a processor in one native call's arguments. At that call's scoring step the processor runs the same model's vocabulary projection on the captured row. The following `released` call receives the emitted IDs and uses the ordinary HF scores. [Program](../examples/native/borrow-logits.ra) · [Processor](../examples/native/borrow_logits.py)

```sh
ra-compile examples/native/borrow-logits.ra -o /tmp/borrow.tqc
PYTHONPATH=examples/native ra-run /tmp/borrow.tqc --model "$QWEN_MODEL" \
  --prompt-file examples/native/prompt.txt --deployment borrow_logits:deployment
```

A site factory receives its operands before the stock call. It returns the handler mapping for the loaded model. The executor enters `native_sites(model, handlers)` around that forward or generation invocation and exits the scope on return or exception. Use `available_sites(model)` for convenience sites and `available_sites(model, include_named=True)` for physical `module:<path>` hooks. The backend passes the complete PyTorch module output to the host handler. In Qwen's gated full attention, the query projection contains both query and gate channels. Linear attention can expose a packed Q/K/V projection. Functional splits, individual heads and sigmoid gates inside a module have no separate module hook. Any mask, gate or replacement computed by a deployment handler runs in host code. Qwen computes its own internal attention gates.

```ra
target qwen.compose
generate read from input.tokens for 1:
    capture final_norm at decision 0 as donor
    emit tokens as read_ids
native generate scoped from input.tokens + read_ids for 1:
    with sites route(donor)
    emit tokens as scoped_ids
native generate released from input.tokens + scoped_ids for 1:
    emit tokens as answer
```

Here the deployment's `site_scopes={"route": route}` factory can select a supported site and use the RA donor's `row` in its handler. The final generation starts after the scope exits. IDs emitted during the edit remain available as `scoped_ids`. The scope also ends before a downstream host projection sees an exported output or cache. An already updated cache retains the effects of the original forward passes.

Programs with native calls compile to `ra.composition/3`, with source-order operation ownership and artifact types recorded in the portable plan. The executor runs every scheduled operation in sequence. A deployment that conditionally selects a value or applies an edit implements that decision in its projection or site handler. RA-only sources continue to emit their original v2 schedule and the loader also accepts valid legacy v1 plans.
