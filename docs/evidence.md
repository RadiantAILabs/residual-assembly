# Evidence operations

A `qwen.evidence` program can hand selected sentences to a writer using the original document's addresses. The caller supplies the selection decision. The host validates each selected range, slices its exact text, derives token and byte coordinates and groups the writer references in the requested role order. The operation returns once for the entire request. It preserves repeated selections and the order supplied within each role. [Program](../examples/evidence/selected-sentences.ra) · [JSON input](../examples/evidence/selected-sentences.json)

```sh
ra-compile examples/evidence/selected-sentences.ra --inspect
ra-compile examples/evidence/selected-sentences.ra -o /tmp/selected.tqc
ra-run /tmp/selected.tqc --prompt-file examples/evidence/selected-sentences.json
```

In this example, the writer receives `Consent is “pending”.` followed by `Éloïse meets Friday 🚲.`. The weekday sentence occupies characters `[0, 22)` and UTF-8 bytes `[0, 27)`. Its enclosing note continues through character 52 and contains another weekday.

## Handoff operands and result

The Python entry point is `residual_assembly.operators.evidence_handoff.selected_sentence_handoff(request, ordered_roles, selections, encoding)`. A compiled single-operation program takes those same named operands in a JSON object. Both work with the base installation.

| Operand | Meaning |
| --- | --- |
| `request` | Original `doc_id`, Unicode `document` and `candidates`. Each candidate is a half-open character pair or a record with `start` and `end`. The semantic writer also uses the original `question`. |
| `ordered_roles` | Distinct role names in the order requested by the binder. |
| `selections` | Accepted source records with `role`, zero-based `candidate` and absolute half-open `chars`. The host checks supplied document identity, parent bounds, text, text digest, UTF-8 byte bounds, token indices, IDs and offsets against the original packet. An explicit `selected` flag must be true. |
| `encoding` | Unbatched `input_ids` and `offset_mapping` from the serving tokenizer on the entire original document with `add_special_tokens=False, return_offsets_mapping=True`. |

Character coordinates count Unicode code points from zero before any normalization or newline conversion. The host checks that every sentence is nonempty, belongs to its cited candidate and intersects a source token. A token belongs to a range if its start precedes the range end and its end follows the range start. Several tokens can cover the same character. Both token endpoints must be nondecreasing in document order. The map covers the original document, allowing for NFC contractions such as the tokenizer mapping decomposed e plus acute accent to one original position. Token IDs come from the supplied encoding. The serving adapter obtains them with the frozen tokenizer. Byte and token coordinates in the witness refer to the original document. The writer derives new token addresses after rendering the prompt.

`ordered_spans` uses the released writer's list of `{role, ranges}` records. Each range has `start`, `end` and `token_indices`. `witnesses` carries the original document ID and digest, exact text, source role and candidate, character and byte ranges, text SHA-256, token indices, token IDs and token offsets in writer order. The result also identifies the source by `doc_id` and the SHA-256 of its UTF-8 bytes. `whole_note_spans` records each cited enclosing note once per role for provenance. Each resolved role with zero selections retains an empty range list. Invalid ranges, stale supplied text or inconsistent token citations raise `ValueError` before writing. [Handoff implementation](../src/residual_assembly/operators/evidence_handoff.py)

Replaying an exported witness requires the original request, the trusted source decisions and the original tokenizer encoding. Recompute the handoff from that packet and compare the entire result, including role order and empty roles. A standalone handoff takes its role assignments and token IDs from its caller.

## Semantic writer

The composed program takes the public request fields `doc_id`, `document`, `question` and `candidates`. The native deployment implements the frozen binder, observer, scalar reads and receiver. Its installed factory can be selected at invocation. [Semantic writer source](../examples/evidence/semantic-writer.ra)

```sh
export RA_EVIDENCE_RUNTIME=/path/to/frozen/runtime
export RA_EVIDENCE_HOST=registered-hostname
ra-compile examples/evidence/semantic-writer.ra -o /tmp/writer.tqc
ra-run /tmp/writer.tqc --prompt-file examples/evidence/semantic-request.json --deployment residual_assembly.backends.qwen35.evidence_deployment:factory
```

In Python, pass a configured deployment object to `residual_assembly.runtime.evidence.execute(load_plan(path), request, deployment=port)`. The base package's host-only examples run without a deployment. The package includes the factory above. Live execution requires the external pinned numerical environment. [Runtime requirements and example output](evidence-quickstart.md#run-the-frozen-semantic-writer)

| Instruction | Data-dependent work |
| --- | --- |
| `bind subject` | The deployment runs the original binder. The injected host operation validates proposed question links against an original source occurrence and returns its spelling or abstains on that proposal. |
| `select status evidence` | The deployment obtains the bound subject's eligible native observations. The host projects both counterbalanced role margins, the competing-role veto and the calibrated cutoff. Status admits an exact tie. Weekday requires a strict win over its cutoff. |
| `handoff selected sentences` | The core validates the selected original sites and supplies the same request and its ordered sentence ranges to the writer. A source abstention ends the program. Resolved empty roles proceed to reconciliation. |
| `reconcile fields` | Frozen Qwen generates quote and field streams. The host types the readings and identifies a matching field or quote donor for the operative role. An observed unknown has a native donor. A failed or conflicting read can abstain. |
| `emit joint answer` | The deployment checks the native producer and BF16 donor bytes, then transfers the selected representations to the role-aligned receiver. Frozen Qwen generates the joint answer with its free decoder. |

The first four instructions can also be compiled individually. The printed plan gives the exact required JSON keys. For example, `bind subject` takes `question`, `document`, `question_spans` and `document_span` for one proposal. `select status evidence` takes the existing `request`, `operand`, native `observation`, `mode` and `cutoffs`. `reconcile fields` takes a `role`, its ordered scalar `quotes` (the native stream dictionaries) and the native `field` stream. The host field result names a donor or returns an abstention. A deployment is required to execute the joint transfer and decode. [Operation signatures](../src/residual_assembly/language/operators/evidence.py) · [Compiler](../src/residual_assembly/compiler/evidence_plan.py) · [Runtime](../src/residual_assembly/runtime/evidence.py)

### Implementing the deployment port

- `port.bind(request, resolve_subject)` returns the original operative record with `public` and `downstream.{subject,ordered_roles}`. Invoke the injected function while validating candidate subject proposals.
- `port.select(request, operand, project_evidence)` returns the source binding’s `public`, `entity`, `doc_id`, `document_sha256`, `ordered_roles`, accepted `selections` and original-document `encoding`. Each selected decision retains its own producer document ID, content digest, enclosing candidate pair, owner, acceptance flag, original text and token indices. The core checks both the envelope and the individual decisions against the original request before calling the writer. Its observer scores the effective subject and its reader uses the injected host projector. Returning just `{"reason": "..."}` reports unresolved operands and skips the writer.
- `port.write(request, ordered_spans, reconcile_field)` runs the scalar reads on the supplied original addresses. Before the receiver runs, reconcile the actual streams per role and authenticate the selected donor with `residual_assembly.operators.evidence_field.verify_field_donor(decision, stream, payload)`. Return a writer record with `status`, `result` and the deployment's receipts. The core attaches the handoff as `input`.
