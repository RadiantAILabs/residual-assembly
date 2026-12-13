# Running native Qwen during a search or policy operation

The search below reads a note, collects the selected evidence and checks a claim. During the check, a second compiled program gives Qwen the original question and those exact selected slices. Its decoded statement becomes the claim passed to the existing verifier. The reader, proposer and verifier share one loaded model. [Search](../examples/handoffs/check-read.ra) · [Proposer](../examples/handoffs/propose-claim.ra) · [Binding](../examples/handoffs/check_read.py)

```sh
ra-compile examples/handoffs/check-read.ra --inspect
ra-compile examples/handoffs/propose-claim.ra --inspect
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/handoffs/check_read.py --model "$QWEN_MODEL" \
  --prompt-file examples/handoffs/lamp.json
```

This uses the extended `qwen.compose` frontend and the `native_handoff` backend. The fixture contains two notes. Compare the selected address and source witness in `search.trace` with the prompt IDs of the stock generation in `proposals[0].steps`. The check's `rendered_claim` contains the actual text passed to the verifier. The host owns slice formatting and decoding. HF owns the generated IDs. The verifier scores the original selected evidence against the resulting claim. A blank proposal keeps the compiled claim.

## Public interface

```python
from residual_assembly.runtime.handoffs import handoffs, Projection
from residual_assembly.runtime.native_program import execute as compose
from residual_assembly.backends.qwen35.search import execute as search

def during_check(edge):
    if (edge.frame.target, edge.frame.op, edge.phase) == ("qwen.search", "check_claim", "before"):
        answer = compose(compiled_proposer, engine.model, {}, request=edge, projections=bindings)
        return Projection(answer.artifacts["claim"])

with handoffs(during_check, name="during_check") as receipts:
    result = search(compiled_search, packet, reader)
```

The deployment chooses the reached site in Python. The compiled proposer declares its projection inputs, native call, budget and outputs. Use the same context around `runtime.policy.execute`, `runtime.evidence.execute`, or a deployment projection that invokes one of these interpreters. A handler can invoke a native forward, generate, or a longer compiled composition with the same API. Its return resumes the active Python call. The interpreter retains the PC, request, selected objects, read history and memory. Recursive interpreter calls made by a reached port inherit the scope. A nested `handoffs(...)` block installs its own handler and restores the outer one on exit.

| Field | Meaning |
| --- | --- |
| `edge.frame.target`, `op`, `pc`, `instruction` | Runtime operation and its compiled instruction at a zero-based index. Nested backend calls use the enclosing instruction's index. Policy instructions include the namespace. |
| `edge.frame.id`, `parent` | A new ID on every visit, including retries. The parent frame identifies the invoking operation, including its own request and bindings. |
| `edge.frame.request`, `artifacts` | This interpreter invocation's original packet and a live view of its named bindings. Reached policy ports receive the usual deep copies of their arguments. Keep the particular artifact reference needed across a later rebind. |
| `edge.phase`, `value`, `details` | An input at `before`, a result at `after`, or the original exception at `error`. Details carry operation-specific evidence, read status or control decisions. Empty reads and deployment abstentions complete normally. An exception unwinds through its enclosing calls. |
| `edge.projectable` | This edge accepts a typed `Projection(value)`. Returning `None` observes the edge. Wrapping `None` can supply JSON null at a policy JSON port. |
| `receipts` | One receipt per accepted projection in acceptance order, with host owner, deployment handler name, target, PC, operation, phase and invocation/parent IDs. Retain these alongside the ordinary result. A nested compose run reports its own model calls and host projections. |

Handlers are trusted in-process callables. Treat all borrowed objects, including nested containers and tensors, as read-only. The scope exposes live objects without serializing them or executing text from the packet. The search parser checks selected labels and the original field grammar. When reader diagnostics repeat an interpreter-owned field such as the eligible pool or attempt number, the interpreter retains its own value. The policy compiler resolves its allowlisted ports and typed operands. Programs choose branch destinations at compile time. A projection can supply a Boolean decision. It cannot name a PC or branch destination.

## Data ports

| Operation | Before | After |
| --- | --- | --- |
| Search `ground`, `read` | Project the literal stage question. History and attempted addresses are available in details. | Successful fields accept nonblank text. The original read trace retains its emission. The effective binding retains the address and source text and recomputes the unique value span. Malformed ground text, or a malformed value after a valid eligible address token, can be repaired at its existing source. The trace retains the original failure and records the effective field and host owner. A read with no selected address exposes its failure with no replacement slot. |
| Nested `ground_field`, `read_field` | The actual rendered prompt at the call to the reader, with a text replacement slot. A read also exposes mode, eligible labels, scorer prompts and budget when specified. Empty candidate pools skip the backend call. | Raw backend emission before host field parsing, with the actual input prompt in details. Selection and generated IDs are available when the reader supplies them. |
| Search `collect`, `store`, `recall` | Source names and slot operands come from the instruction. Already bound sources are in the frame. | Observe the actual collected or recalled object. Store exposes its presence result in details. Missing recall ends execution with the original empty status. |
| Search `check` | The source and claim operands come from the instruction. A successful bare read triggers a nested `collect_evidence` call on its source. An unavailable read produces `insufficient` directly. | Verdict text accepts exactly `supported`, `contradicted` or `insufficient`. |
| Nested `check_claim` | Project the rendered literal claim. Details are the selected evidence object that the verifier will consume. | Observe the verifier's outcome, including per-source reads supplied by the backend. |
| Nested `claim_scores` | For each reached source or joint verdict, the handler receives the claim, original citations, source indices, and engine. A nonblank replacement claim goes to the same evidence read. | A projection can replace the finite Yes, No, Unknown scores before the verifier applies conflict and abstention rules. Changed reads retain the measured scores. |
| Search `write` | Project the literal writer instruction. The named evidence set is in the frame. | Observe the writer outcome in details. Its effective scalar binding accepts text, including an empty writer answer. |
| Search `if`, `retry` | Project the Boolean condition. A retry still requires a selected address, remaining budget and an eligible candidate. | Observe the actual jump or retry decision. Each actual read/check retry visits its original PC again. |
| Search `label`, `return` | Observe the reached instruction and bindings. | Observe arrival or the result envelope with value and address. Skipped instructions emit zero events. |
| Policy registered call and `select` | Project a tuple or list matching the complete argument signature. | Project a value of the declared output type before it binds the SSA name. Details carry the effective argument tuple or list. Large values remain available in full even when the printed trace contains a digest. |
| Policy `return` | A guarded return accepts the Boolean guard value before the interpreter applies `if` or `unless`. An unconditional return has no input slot. | Details contain `taken`. Only a taken return accepts a replacement of the policy's declared result type. |
| Evidence | Observe a standalone operator, or the semantic writer's bind, select, validated handoff and combined write stages. | Observe actual outputs and abstentions. The frozen deployment also exposes its private authenticated donor boundary at PC 4 below. |

A fresh native generation inside a handler starts with the model inputs it receives. The active search and policy frames contain application state. Stock KV/recurrent cache continuation requires a cache returned by a compatible native model call and its matching input coordinates. The example starts a fresh prefill from the question and citations. [Interpreter conformance tests](../tests/test_interpreter_handoffs.py)

## Stock search inside the reader

| Port | Value available to the handler | What the consumer accepts |
| --- | --- | --- |
| `read_address`, before | The raw label, possibly `None`. The frame carries the original packet and the enclosing read PC. Its artifacts include the actual reader prompt and IDs, request-ordered eligible labels, per-label tokens, resident engine, selector result, original address tokens, and compiled value generation. `producer_fn` and `consumer_fn` identify the callables on this path. | Return `Projection(label)` for a string in this invocation's eligible pool. The reader resolves a changed label to its checked token at this prompt boundary. The next `read_phrase` prefill consumes it. The direct/unread head hook has already exited and the relation scorer has restored eager attention. |
| `read_address`, after | The actual value-generation run, with original and effective labels and effective tokens in details. | Observe. On an edit, `selection.original` contains the complete original decision. `selection.address`, `token` and `raw_token` identify the effective address. The value generation records `read_address` as its address producer. The parser, citation and read history use the effective label. |
| `relation_prefix`, after | A `RelationPrefix` from the actual single-row SDPA prefill, before the candidate batches. The object binds prefix IDs, ordered labels and suffix IDs to this invocation. The frame carries the resident engine and batch order. | Observe and call `edge.value.fork(engine)` for an independently mutable cache. The engine identity must match. A native suffix forward can consume that fork while the scorer retains the original prefix and makes its own batch forks. All prefix IDs have already been consumed. The scorer accepts no replacement cache. |
| `ground_tokens`, before and after (original compose executor) | The first grounding generation's token tuple and trace before `finish_operand`, then the actual continuation. The frame carries the engine, prompt and both calls. | Project a tuple of the original length containing vocabulary IDs. The continuation prefills the effective IDs. The opening generation retains its measured `tokens` and records a changed `exported_tokens`. The field parser receives the effective combined stream. |

In the integrated compose executor the grounding and evidence-writing pairs use the existing `qwen.compose/emit_tokens/after` port. Project a list of the emitted length with valid vocabulary IDs. The next logical generation consumes the exported list, while the first generation records both its measured and changed exported tokens. The enclosing search frame carries the packet. Ground field parsing uses the effective opening. The evidence writer reports each generation's measured output and records the continuation prefill in its first step.

The interpreter's empty-pool path skips the private address and cache ports. A direct call to `NativeSearch.read` outside the search interpreter has the caller's prompt and reader operands as its request. A callback inside the interpreter also has the original question and notes, including when a preceding port changed the rendered prompt.

The example below uses the lamp packet. The ordinary unread selector picks a note for the lamp question. The second compiled program performs one stock forward for a door-handle retrieval question. Its unrestricted vocabulary winner contributes a replacement only if it decodes to an eligible label. The value generation retains its original prompt and changes just the address token. [Address program](../examples/handoffs/read-address.ra) · [Deployment bindings](../examples/handoffs/private_reads.py)

```python
# With examples/handoffs on PYTHONPATH, a loaded NativeSearch reader and the lamp packet
from private_reads import address_handler
from residual_assembly.backends.qwen35.search import execute
from residual_assembly.compiler import search_plan
from residual_assembly.runtime.handoffs import handoffs

plan = search_plan.parse('target qwen.search\nread finding = "What color does the selected note give?" '
                         'from unread\nreturn finding')
with handoffs(address_handler("What color is the door handle?"), name="retrieve") as receipts:
    result = execute(plan, packet, reader)
```

## Frozen writer before joint decoding

The semantic writer has a private port at PC 4 inside the outer `write`. The released writer maps the actual prompts back to the selected document ranges, checks the scalar jobs, reconciles each role and authenticates its first-token winner and 5,120 BF16 bytes. A recovered quote with archived hash-only state must pass its original quote recapture and stream checks. An abstention or failed authentication exits before the joint port.

| Execution | Boundary and cost |
| --- | --- |
| Ordinary deployment | The subprocess keeps its existing job keys, cache policy, numerical environment and result shape. |
| Registered handler, live provider | The writer runs in the handler process under the deployment lock. Bind and select retain their isolated stages. At `joint_receiver/before` the handler receives the original packet, ordered roles and spans, scalar and joint jobs, decisions, resident model/tokenizer in `frame.artifacts["engine"]`, and a tuple of `FieldDonor` objects. A native program runs here on that model. The released `candidate.receive` consumes the effective tuple through its ordinary role-keyed vector bank. The provider bypasses the joint cache even on an exact hit. |
| Registered handler, immutable replay provider (`config["replay"]`) | `joint_replay/before` exposes the authenticated rows in role order. The corresponding `after` exposes the fetched joint streams and job receipt. Both edges support observation. The provider checks the exact cached job, charges zero model forwards and never loads the receiver. A live run with the same authenticated historical input index uses the preceding branch. |

Each donor's origin identifies the request digest, role, typed value, source kind and quote index, native job and receipt hashes, state digest and first token ID. A valid projection returns a tuple with the same issued origin for each role. It can rebuild each tensor's storage. The receiver checks CPU BF16, contiguous shape `(2560,)` and the exact native bytes against the issued digest before installing those tensors. A stale origin from another invocation, a reordered tuple, a forged ID, or a modified state fails before joint decoding. The free decoder retains its existing role cursor, lane layout and checks on each applied state and emitted winner.

The supplied `donor_handler()` runs the two scalar rows through the resident vocabulary head in a compiled, scoped native forward. It compares the actual argmax IDs, returns fresh tensor storage with the issued origins, and releases the native site before joint generation. Register it with `handoffs(donor_handler(), name="check_donors")` around the ordinary semantic writer invocation. In the central CLI, place `examples/handoffs` on `PYTHONPATH` and use `--handoff private_reads:donor_handler` with the frozen deployment. [Donor program](../examples/handoffs/check-donors.ra) · [Bindings](../examples/handoffs/private_reads.py) · [Frozen deployment setup](evidence-quickstart.md)

The live writer result includes `joint_execution.donors` in role order and `joint_execution.calls`. Both that result and `deployment.stages["writer"]["calls"]` record `joint_handoff`, `joint` and `joint_observation` separately, including body forwards, processed token positions, CPU thread count and elapsed seconds. The writer stage also records total elapsed time and process RSS. Existing scalar jobs remain readable. Cold scalar jobs produced in the handler process use a separate `native-writer` cache and a key that includes its thread count. [Private boundary tests](../tests/test_private_handoffs.py)
