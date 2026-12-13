"""Reached search, policy and evidence operations on the shared interpreter stack."""
from dataclasses import replace

from .schema import Family, StageBinding


TEST = "test_interpreter_handoffs.InterpreterHandoffs."
COMPOSED = "test_interpreter_native_composition.ComposedHandoff."
SEARCH_READ = TEST + "test_read_to_read_rebinds_only_text_and_preserves_source_selection"
FIELD_REPAIR = TEST + "test_native_text_can_repair_a_field_only_at_its_original_source"
RETRY = TEST + "test_invalid_read_retry_exposes_only_reached_calls_and_nested_collection"
MEMORY = TEST + "test_memory_write_return_and_unavailable_boundaries"
ERROR = TEST + "test_branch_projection_cannot_name_a_label_and_errors_do_not_resume"
POLICY = TEST + "test_policy_arguments_full_values_select_and_scope_unwinding"
NESTED = TEST + "test_installed_policy_recurses_and_supplied_boolean_controls_guarded_return"
STANDALONE = "test_operation_contracts.BoundaryTests.test_four_standalone_evidence_frames_borrow_the_checked_value"
WRITER = TEST + "test_semantic_writer_has_one_fused_write_and_preserves_validated_spans"
ABSTAIN = TEST + "test_evidence_abstention_and_standalone_call"
CLAIM = COMPOSED + "test_compiled_native_output_is_the_claim_on_the_same_selected_object"

edge = Family(
    "handoff", "Python deployment scope", "runtime.handoffs.operation / _Port.send",
    "Trusted synchronous handler in a named handoffs scope. Treat borrowed requests, artifacts and details as read-only. Structured executors give the handler data snapshots. Only reached operations emit frames.",
    "Observe the active frame. An admitted Projection changes only the indicated typed value and appends a host receipt.",
    "Host interpreter and registered deployment handler",
    "An invalid replacement raises ValueError. Exceptions crossing a frame signal error and propagate.",
    "python", (POLICY, ERROR),
)
HANDOFFS = (
    edge.op("scope", "handoffs(handler, *, name) / ra-run --handoff MODULE:FACTORY", "callable, deployment identifier", "dynamic scope and receipt list",
            "Give each reached operation a fresh frame ID and the current parent. Before and after share the same frame. "
            "Nested executor calls retain ancestry. While the handler itself runs, its registration is suspended. "
            "An explicit child handoffs scope can observe a native subprogram there. Restore the outer "
            "session on exit. The ordinary CLI loads the trusted factory, scopes its handler to the plan run and "
            "writes the factory spec and accepted projections to stderr. The result goes to stdout.",
            checks=(POLICY, NESTED, RETRY, "test_handoff_reentry.ReentryTests.test_handler_can_run_native_and_explicitly_observe_its_child",
                    "test_handoff_cli.HandoffCliTests.test_policy_returns_projected_value_and_reports_owner")),
    edge.op("project", "return Projection(value) from handler", "typed projectable Handoff, candidate value", "effective value",
            "None from the handler passes the value through. An accepted Projection records frame ID, parent, PC, op, target, phase, handler and host owner. The interpreter consumes its value immediately.",
            checks=(SEARCH_READ, POLICY, ERROR)),
    edge.op("error", "handler(Handoff(phase='error', ...))", "exception crossing a reached frame", "exception observation",
            "Expose the exception object with its frame. On propagation, enclosing reached frames receive their own error event. A handled unavailable search read follows its empty/invalid path.",
            checks=(ERROR, RETRY)),
)

search = replace(edge, prefix="handoff.search", lowering="compiler.search_plan.parse / compiler.search_flow.validate_steps",
                 dispatch="backends.qwen35.search._Execution.run / evaluate")
s = search.op
SEARCH_EDGES = (
    s("ground", "ground x at its reached PC", "question template, original request", "field text or unavailable",
      "A nonblank before projection changes the relation question. After can rebind or repair the scalar against the original request question. Preserve the raw parse event and recompute the projected value's unique span.",
      checks=(MEMORY, FIELD_REPAIR, "test_operation_contracts.BoundaryTests.test_ground_and_read_subcalls_retain_original_data")),
    s("read", "read x at its reached PC", "question template, eligible notes, earlier facts", "field text or unavailable",
      "Before may replace the relation question. After can supply nonblank text for a successful or invalid value only at the effective selected address in the original packet. Preserve the raw parse status and history, recompute the span, and expose the effective field to later guards. Empty pools and unselected labels have no text port.",
      checks=(SEARCH_READ, FIELD_REPAIR, RETRY)),
    s("ground_field", "reached ground / backend ground(prompt)", "rendered prompt", "native field emission",
      "Project a nonblank complete prompt immediately before the actual backend call, record that prompt, and observe the raw emission before the field parser consumes it.",
      dispatch="backends.qwen35.search._FieldReader.ground", checks=("test_operation_contracts.BoundaryTests.test_ground_and_read_subcalls_retain_original_data",)),
    s("read_field", "reached read / backend read(prompt, ...)", "rendered prompt, eligible addresses, scoring prompts and read options", "native field emission",
      "Project the rendered nonblank prompt before the reader executes. Eligibility, scoring inputs, mode and budget travel to the same call. After exposes its raw emission. An empty candidate pool skips the backend call.",
      dispatch="backends.qwen35.search._FieldReader.read", checks=(RETRY, ERROR, "test_operation_contracts.BoundaryTests.test_ground_and_read_subcalls_retain_original_data")),
    s("check", "check v at its reached PC", "source field or evidence", "verdict",
      "After the check, admit supported, contradicted or insufficient into the verdict binding. A failed source read supplies insufficient directly, without collection or claim scoring.",
      checks=(RETRY, "test_operation_contracts.BoundaryTests.test_projected_verdict_drives_branch")),
    s("collect_evidence", "check v against a successful scalar read / collect_evidence", "ordered read and span-selector pairs", "typed evidence set",
      "Observe the exact parts before the implicit collection and the resulting evidence set after it. Checking an existing set uses that set directly. Citation objects are observation-only.",
      dispatch="backends.qwen35.search._Execution.check", checks=(RETRY, CLAIM)),
    s("check_claim", "check v / check_claim", "rendered claim, collected evidence", "scorer outcome",
      "A nonblank claim projection is passed once to the backend with the existing evidence object. Observe the scorer result. The parent check binds its categorical verdict.",
      dispatch="backends.qwen35.search._Execution.check",
      checks=(CLAIM, RETRY, COMPOSED + "test_live_read_selection_generation_and_check_once")),
    s("if", "if ref is state goto label", "computed condition, observed status or verdict", "branch decision",
      "Before admits a Boolean. True transfers to the compiled forward label, false falls through. After observes taken. Skipped instructions have no frames.",
      dispatch="backends.qwen35.search._Execution.branch", checks=(RETRY, ERROR, "test_operation_contracts.BoundaryTests.test_projected_verdict_drives_branch")),
    s("retry", "retry read if check is state up to N", "computed condition, attempted addresses, retry cap", "retry decision",
      "Before admits a Boolean. Even a true condition requires a selected address, remaining limit and eligible candidates. A taken retry reaches the read/check again with new frame IDs.",
      dispatch="backends.qwen35.search._Execution.retry", checks=(RETRY, "test_operation_contracts.BoundaryTests.test_retry_projection_still_obeys_limit")),
    s("label", "reached label", "instruction, live search bindings", "label observation",
      "Expose the reached label PC before and after the landmark. The frame has no replacement port.", checks=(RETRY,)),
    s("collect", "collect evidence from read artifacts", "reached instruction, ordered source artifacts", "evidence set",
      "Observe entry and the bound set after collection. The host retains its original source coordinates and order.", checks=(MEMORY, CLAIM)),
    s("store", "store evidence at a compiled slot", "bound evidence, slot", "store observation",
      "Observe entry and completion of the actual store, including presence in the event. Slot, provenance and payload are observation-only.", checks=(MEMORY,)),
    s("recall", "recall evidence from a compiled slot", "slot, current packet", "recalled set or empty",
      "Observe the recalled artifact, or an empty after event with empty_memory_slot and no consumer. The guard preserves the evidence object owned by the memory backend.", checks=(MEMORY,)),
    s("write", "write answer from evidence", "writing instruction, bound evidence", "writer text",
      "Before may replace the instruction with nonblank text. Dispatch with the original question and selected evidence. After may bind any string, including empty text, for downstream consumers while the trace retains the writer's original value.", checks=(MEMORY,)),
    s("return", "return search artifact", "scalar or evidence set", "returned packet",
      "Observe the reached return before and after. The after value contains returned status, the effective scalar or set and its address. The interpreter appends artifacts and trace outside the frame.", checks=(SEARCH_READ, MEMORY)),
)

policy = replace(edge, prefix="handoff.policy", lowering="compiler.policy_plan.parse/build",
                 dispatch="runtime.policy.execute")
POLICY_EDGES = (
    policy.op("call", "let out = namespace_port(args)", "positional typed arguments, complete environment", "checked port result",
              "Before admits a same-arity tuple/list matching the declared types. The port runs once on deep copies. Check the actual result type, then admit a typed after projection before binding out. Nested policies/search inherit the frame.",
              checks=(NESTED, COMPOSED + "test_policy_uses_opaque_native_forward_output_to_take_a_guarded_return",
                      "test_operation_contracts.BoundaryTests.test_policy_projects_arguments_guard_and_taken_value")),
    policy.op("select", "let out = select(flag, a, b)", "Boolean and two alternatives of one type", "selected value",
              "Admit typed argument replacements, select on the effective flag, then admit a replacement of the result type. The handler sees the full object even when its VM trace uses a digest.",
              checks=(POLICY,)),
    policy.op("return", "return x [if|unless flag]", "optional Boolean guard, typed value", "taken status and return value",
              "Only a guarded return admits a Boolean before. After reports taken and admits a result-typed replacement only for a taken return. A skipped return continues with the live environment.",
              checks=(NESTED, "test_operation_contracts.BoundaryTests.test_policy_projects_arguments_guard_and_taken_value")),
)

evidence = replace(edge, prefix="handoff.evidence", lowering="compiler.evidence_plan.parse/build",
                   dispatch="runtime.evidence.execute",
                   effects="Observe the request, instruction and reached values at the outer evidence interpreter.")
standalone = replace(evidence, prefix="handoff.evidence.standalone", checks=(STANDALONE,),
                     owner="Host evidence specialist and host observer")
EVIDENCE_EDGES = (
    standalone.op("subject", "standalone bind subject", "original question/document and supplied spans", "grounded name or null",
                  "The before packet goes to resolve_subject. After borrows the returned original spelling or null in the same evidence.subject frame."),
    standalone.op("status", "standalone select status evidence", "request, operand, observation, mode, cutoffs", "status evidence",
                  "After evidence.status exposes the validated projection including the role decisions on the supplied request."),
    standalone.op("handoff", "standalone handoff selected sentences", "request, ordered roles, selections, encoding", "original-document witnesses",
                  "After evidence.handoff exposes the returned ordered spans and witnesses, computed using the before packet's original document encoding."),
    standalone.op("field", "standalone reconcile fields", "role, quotes, field", "field decision",
                  "After evidence.field exposes the actual reconciled value/donor, unknown or abstention returned by the host specialist.", checks=(STANDALONE, ABSTAIN)),
    evidence.op("bind", "semantic writer / bind", "original public request", "bound operand",
                "Expose the request before the deployment bind. After carries the validated operand whose public parent matches the request.", checks=(WRITER, ABSTAIN)),
    evidence.op("select", "semantic writer / select", "bound operand, original public request", "source selection or reason",
                "Expose the actual bound operand and the deployment's validated source or abstention. A reason ends execution before span handoff or write.", checks=(ABSTAIN, WRITER)),
    evidence.op("handoff", "semantic writer / evidence.handoff", "source and operand artifacts", "checked sentence handoff",
                "Expose the selected source and then the validated original-document handoff. Pass its ordered_spans by reference to the writer.", checks=(WRITER,)),
    evidence.op("write", "semantic writer / fused reconcile fields and emit joint answer", "ordered_spans, original request", "writer result",
                "One outer frame encloses deployment.write. Its instruction.fused lists evidence.field then "
                "evidence.receive. The bundled deployment can enter joint_receiver or joint_replay inside this "
                "call. After observes the complete or abstained writer result, returned with the validated handoff.",
                owner="Deployment owns field reconciliation and joint receiver. Host observes the call boundary.", status="fused", checks=(WRITER,)),
)


search_frames = StageBinding("search", "Original question and notes, current PC and live bindings. A nested reader "
                             "uses the enclosing field instruction and its PC.",
                             "Host search interpreter and its bound reader or evidence backend",
                             "Resume the current instruction, retaining history, evidence identity and retry limits. "
                             "A native call on the reader engine takes its own prepared inputs.", ())
policy_frames = StageBinding("policy", "Original packet and live SSA environment. The instruction names its namespace.",
                             "Host policy VM and the named port's execution owner",
                             "A nested deployment call returns to the reached VM instruction. Args to the port are "
                             "deep-copied and the VM retains control of the PC and typing.", ())
evidence_frames = StageBinding("evidence", "Original evidence packet and reached operand, source and handoff bindings.",
                               "Host evidence interpreter and bound deployment",
                               "Return to this standalone specialist or deployment method. The outer writer resumes "
                               "with its validated handoff. A nested native call needs a deployment model.", ())

INTERPRETER_STAGES = (
    *(search_frames.at(op.id, op.id.split(".")[-1], op.postcondition, checks=op.checks) for op in SEARCH_EDGES),
    *(policy_frames.at(op.id, "<registered port>" if op.id.endswith(".call") else op.id.split(".")[-1],
                       op.postcondition, checks=op.checks) for op in POLICY_EDGES),
    *(evidence_frames.at(op.id, "evidence." + op.id.split(".")[-1] if ".standalone." in op.id
                         or op.id == "handoff.evidence.handoff" else op.id.split(".")[-1],
                         op.postcondition, owner=op.owner, checks=op.checks) for op in EVIDENCE_EDGES),
)


PRIVATE_SEARCH = "test_private_handoffs.PrivateSearch."
PRIVATE_WRITER = "test_private_handoffs.ReleasedWriter."
DONORS = "test_private_handoffs.DonorTypes.test_rebuild_requires_scope_order_width_dtype_and_exact_authenticated_bytes"
reader = replace(search, lowering="Compiled search read or ground in the stock NativeSearch backend",
                 constraints="On a matching field-reader frame, inherit its packet, instruction and PC. Direct "
                 "backend calls retain their own arguments. The engine is in the frame artifacts.")
receiver = replace(evidence, lowering="Bundled evidence deployment within the outer write instruction",
                   dispatch="backends.qwen35.evidence_deployment.writer.run",
                   constraints="Frame PC 4, instruction op evidence.receive. Requires successful field reconciliation "
                   "and authenticated request-local donor states in issued role order.",
                   effects="The deployment validates and consumes donor states under its live or immutable replay policy.")
PRIVATE_EDGES = (
    reader.op("claim_scores", "check claim / claim_scores", "claim, ordered source indices, exact selected evidence, engine",
              "three finite scores consumed by the claim verifier",
              "Run the verifier once for each reached source or joint read. Before may replace the claim with nonblank text. "
              "After may project Yes, No, Unknown scores. Preserve the measured scores on changes, reclassify the winner, "
              "and apply the original conflict and abstention rules. Unreached joint reads have no frame.",
              dispatch="backends.qwen35.search_evidence._read_evidence",
              owner="Qwen scores the claim. The host groups reads and applies any explicit projection.",
              checks=("test_search_evidence_ops.SearchEvidenceTests.test_claim_handoff_controls_the_reached_joint_read",)),
    reader.op("ground_tokens", "NativeSearch.ground / ground_tokens (original compose executor)", "actual opening token tuple, prompt, producer and continuation",
              "continuation generation", "With the original compose backend, before may replace the produced tuple "
              "with equally many in-vocabulary integer IDs. The next prefill consumes the effective opening once. "
              "Keep the producer's tokens and observe the continuation after it runs. The integrated backend uses "
              "compose.emit's emit_tokens/after list port for this handoff.", dispatch="backends.qwen35.search_native.NativeSearch.ground",
              owner="Qwen opening and continuation generations, host token-stream binding",
              checks=(PRIVATE_SEARCH + "test_ground_stream_type_width_and_consumer",
                      "test_operation_contracts.BoundaryTests.test_original_ground_continuation_consumes_the_projected_tuple")),
    reader.op("read_address", "NativeSearch.read / read_address", "original selection, address IDs, label-token map, eligible pool, value call",
              "value generation at the effective address", "Before exposes the selected label or None. A typed projection "
              "must be an eligible label for this exact request. Validate that the notes still match selection. "
              "Bind its token to the value prompt without rerunning "
              "the direct, unread or relation selector. After observes the value run with original and effective addresses "
              "and effective tokens. A changed selection preserves its raw producer in selection.original.",
              dispatch="backends.qwen35.search_native.NativeSearch.read", owner="Qwen address/value reader and host label binding",
              checks=(PRIVATE_SEARCH + "test_native_address_goes_to_next_body_prefill",
                      PRIVATE_SEARCH + "test_compiled_forward_decision_on_the_waiting_engine",
                      PRIVATE_SEARCH + "test_absent_or_excluded_label_rejected_before_value_read",
                      PRIVATE_SEARCH + "test_stock_compiled_query_changes_the_address_and_value")),
    reader.op("relation_prefix", "score_relation / relation_prefix", "prefix IDs, eligible labels, suffix ID rows and prefill cache",
              "RelationPrefix with fork()", "After a single SDPA prefix prefill, observe its RelationPrefix. A handler "
              "can fork an independent cache for its own native suffix. The scorer forks again for each candidate batch. "
              "Replacing the observed prefix raises before the candidate forward.",
              dispatch="backends.qwen35.search_relation.score_relation", owner="Qwen SDPA prefill and host cache forks",
              checks=(PRIVATE_SEARCH + "test_native_address_goes_to_next_body_prefill",
                      PRIVATE_SEARCH + "test_empty_pool_has_no_inner_call_and_cache_is_observe_only")),
    receiver.op("joint_receiver", "bundled live writer / joint_receiver", "original request, ordered roles and spans, issued FieldDonor tuple",
                "live joint streams", "Before may supply an equal-length tuple of authenticated donors. At each index "
                "preserve the issued origin by identity, including role, request, job, state hash and first token. "
                "Recheck the original request and spans. Validate exact bytes on contiguous CPU BF16[2560] even "
                "on pass-through. Install the effective tensors "
                "in the reconciled role slots immediately before the receiver consumes them. After observes its output.",
                owner="Bundled live deployment, Qwen receiver and host donor validator", checks=(DONORS,
                PRIVATE_WRITER + "test_compiled_forward_and_projected_tensors_reach_the_frozen_receiver",
                PRIVATE_WRITER + "test_stale_forged_and_mutated_live_donors_never_enter_the_receiver")),
    receiver.op("joint_replay", "bundled immutable replay / joint_replay", "original request, role-ordered authenticated donors, sealed joint job",
                "replayed joint streams", "Before observes the issued donor tuple. After observes the immutable cached "
                "joint result and its origin. A projection fails. A field abstention exits before this frame.",
                owner="Host request-bound replay and receipt validation",
                checks=(PRIVATE_WRITER + "test_writer_rebuild_and_immutable_replay_of_all_sealed_rows",
                        PRIVATE_WRITER + "test_bad_scalar_abstains_before_receiver_and_replay_refuses_edits")),
)

stock_reader = replace(search_frames, original="Original field-reader packet, PC and instruction when request-bound. "
                       "Direct calls use the reader/scorer request. Artifacts include the actual engine and producer inputs.")
joint = replace(evidence_frames, original="Writer request, issued roles, original ordered spans, decisions and job "
                "provenance. The instruction is evidence.receive even though the enclosing interpreter op is write.")
private_frames = {
    "claim_scores": stock_reader,
    "ground_tokens": stock_reader,
    "read_address": stock_reader,
    "relation_prefix": replace(stock_reader, resumption="A native suffix on this engine can advance its independent "
                               "RelationPrefix.fork(). Resume scoring the original prefix with independent batch forks."),
    "joint_receiver": replace(joint, resumption="The handler can run compiled native work on the bundled model before "
                              "the actual joint call. Handoff, receiver and observation use live cost receipts and "
                              "bypass the immutable joint cache."),
    "joint_replay": replace(joint, resumption="Continue the sealed joint replay. The provider supplies no receiver "
                            "model or editable donor edge. The live receiver is a distinct execution path."),
}
PRIVATE_STAGES = tuple(private_frames[op.id.rsplit(".", 1)[1]].at(
    op.id, op.id.rsplit(".", 1)[1], op.postcondition, owner=op.owner, checks=op.checks) for op in PRIVATE_EDGES)
