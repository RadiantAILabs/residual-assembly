"""Typed handoffs, forward control flow and the arcade bit machine."""
from .schema import Family


tick = Family("tick", "compiler.grid_tick_plan.expression/result_type", "backends.qwen35.arcade.run_tick",
              "qwen.grid on tick. Immutable names within a tick. Bit, direction[4 UDLR], word[8 LSB first], board[17,15], board_word[8,17,15].",
              "Bind a fresh register. The game adopts next_* at the tick boundary.", "Host wiring, Boolean gates via compiled Qwen logic unit or frozen NOR",
              "Unknown register, incompatible types, reassignment or missing/mistyped required output raises ValueError.", "compiled",
              ("test_operation_contracts.ArcadeTests", "test_arcade_plan.ArcadePlanTests"))
t = tick.op
TICK = (
    t("assign", "on tick: name = expression", "typed registers", "typed register", "Evaluate in source order. A later expression sees the earlier assignment."),
    t("and", "a & b", "compatible bit tensors a, b", "broadcast bit tensor", "Each result bit is true iff both operand bits are true."),
    t("or", "a | b", "compatible bit tensors a, b", "broadcast bit tensor", "Each result bit is true iff at least one operand bit is true."),
    t("xor", "a ^ b / xor(a,b)", "compatible bit tensors a, b", "broadcast bit tensor", "Each result bit is true iff operand bits differ."),
    t("not", "~a", "bit tensor", "same shape bits", "Each output is the corresponding input XOR true."),
    t("choose", "choose(cond,yes,no)", "mask, values of same type", "masked values", "True mask bits select yes, false select no. A board mask broadcasts over board_word planes."),
    t("opposite", "opposite(d)", "direction", "direction", "Permute direction lanes [1,0,3,2].", owner="Host wiring"),
    t("shift", "shift(board,d)", "board, direction", "board", "OR selected one-cell shifts on UDLR wires. Pixels shifted off the board disappear."),
    t("any_bit", "any_bit(x)", "board or direction", "bit", "OR-reduce every bit including edge cells."),
    t("all_bits", "all_bits(x)", "word", "bit", "True exactly for word 255."),
    t("bits_set", "bits_set(x)", "board_word", "board", "Each cell is true exactly when its eight-bit value is nonzero."),
    t("high_bits_set", "high_bits_set(x)", "board_word", "board", "OR planes 1 through 7. A cell of age 1 is false, age 2 true."),
    t("increment_if", "increment_if(x,flag)", "word, bit", "word", "Add flag modulo 256 by ripple carry."),
    t("decrement_if", "decrement_if(x,mask)", "board_word, board", "board_word", "Subtract mask bit per cell modulo 256."),
    t("spread", "spread(x)", "word", "board_word", "Every cell gets the same eight input planes.", owner="Host wiring"),
)

compose = Family("compose", "compiler.composition_plan.parse/build", "backends.qwen35.composition.execute / runtime.native_program._Artifacts.ra_generate",
                 "qwen.compose, >=2 generations for an RA-only plan or a source-ordered RA call within a native program. Unique names. Bindings reference earlier producers. Decision indices are zero-based and < call limit.",
                 "Create invocation-local generation artifacts.", "Host scheduler, frozen Qwen body and vocabulary head",
                 "Duplicate names, missing producer, type/site mismatch, context overflow or EOS before a declared binding raises ValueError.", "compiled",
                 ("test_operation_contracts.GenerationTests", "test_generation_composition.PlanTests", "test_generation_composition.ExecutionTests"))
c = compose.op
COMPOSE = (
    c("generate", "generate g from terms for n:", "tokens, positive decision budget", "generation",
      "Use a fresh logical sequence. Append at most n greedy IDs, including EOS if emitted, and feed back each winner."),
    c("tokens", "input.tokens / token artifact / term + term", "ordered token streams", "prompt IDs",
      "Concatenate exact IDs in source term order, including repeats. Reads add dependencies on their producers."),
    c("emit", "emit tokens as name", "generation", "tokens", "Export exactly its emitted IDs under the single required token name."),
    c("capture", "capture final_norm at decision i as name", "effective final_norm row", "residual artifact",
      "Save an independent clone of the effective head input, including replacement at i, before projection."),
    c("replace", "replace final_norm at decision i from name", "compatible residual artifact", "effective head input",
      "Project the donor row at i. Its shape/dtype/device, site and model identity must match. Earlier decisions retain their own rows."),
    c("capture_attention", "capture attention block[b].head[h] at decision i as name", "eager BF16 attention row and mask", "attention artifact",
      "Observe this head's last-query row. Bind its prompt argmax, weight digest and producer coordinates for later reads. Reject nonfinite/negative weights, unsupported masks or rows outside BF16 normalization tolerance.",
      dispatch="backends.qwen35.composition_attention.capture_heads", checks=("test_operation_contracts.GenerationTests", "test_composition_attention.CaptureTests")),
    c("prompt_argmax", "prompt_argmax(attention)", "attention artifact", "singleton token stream",
      "Gather the ID at the first maximum visible original prompt position. Exclude generated keys even when heavier. An all-masked prompt fails.",
      dispatch="backends.qwen35.composition_attention._observe/AttentionAddress.read", checks=("test_operation_contracts.GenerationTests", "test_composition_attention.CaptureTests")),
)

res = Family("residual_lookup", "compiler.residual_lookup_plan.parse/build", "backends.qwen35.residual_lookup.execute/generate",
             "Frozen v3 qwen.residual_lookup sequence. Original worked/direct/paraphrased template including final newline, first or second, lowercase anchor.",
             "Bind request-local observations, positions and decode history.", "Host grammar, learned readouts, frozen Qwen body and head",
             "Unsupported grammar, modified controls, asset mismatch or unmappable selected piece raises ValueError.", "fused",
             ("test_operation_contracts.GenerationTests", "test_residual_lookup.ResidualLookupTests"))
r = res.op
RESIDUAL = (
    r("bind", "bind named word and ordinal from question", "prompt text", "request", "Canonical worked prompt preserves extracted data, ordinal and anchor."),
    r("identity", "read identity scores from canonical worked request", "canonical prompt, fitted readouts", "position scores",
      "Use attention at blocks 3,7,…,27 plus digit and ordinal features. Pass identity scores rounded to five decimal places to ordered choice."),
    r("literal_space_reset", "reset on standalone space", "raw prompt embeddings, aligned digit bits, lookup bank, singleton space embedding", "word tags for ordered selection",
      "With word_boundary=literal_space_reset, exact full-row matches to U+0020 and fitted LF positions get tag 0. Their next eligible lexical piece gets 1. Digit exclusions persist. Omitting the operand selects the original v3 rule.",
      dispatch="backends.qwen35.operators.lookup.LookupReadouts.select / word_tags",
      effects="Change the tag mask consumed by ordered_choice before remapping selected pieces.",
      owner="Compiler opts in. Host encodes the fixed space once. Qwen supplies the embedding rows. Installed tensor comparisons and fitted probes set the tags.",
      failure="Unknown plan mode, non-singleton literal encoding or incompatible reference width raises ValueError.",
      checks=("test_residual_lookup.ResidualLookupTests.test_standalone_space_plan",
              "test_residual_lookup.ResidualLookupTests.test_literal_space_reset",
              "test_operation_contracts.LiveLookupTest.test_live_compiled_standalone_space_lookup")),
    r("occurrence", "select requested occurrence using ordered identity", "tags, scope, identity scores, ordinal", "anchor index",
      "Group continuation mass. Score eligible starts by min(group mass, strongest group on right for first or left for second). Nonpositive winning score gives −1."),
    r("previous", "select preceding word start with relative readout", "anchor, tags, scope, relative weights", "source index",
      "Argmax learned pointer score among eligible starts strictly before anchor. Empty eligible set gives −1."),
    r("pieces", "for each learned word piece at the selected start:", "tags, source index, offsets", "original positions",
      "Remap start and contiguous continuations using document-relative intervals. Missing source gives an empty list, duplicate mapped positions fail."),
    r("read", "read contextual residual after block 0 from original request", "positions, original prompt", "normalized piece rows",
      "Capture rows from original-prompt block zero once and apply final norm to those rows."),
    r("mix", "mix normalized read into final answer state at gain 0.5", "native normalized row, piece row", "head input",
      "Use float32 lerp(native,piece,0.5) cast back to native dtype for each addressed step."),
    r("emit", "emit greedy from full vocabulary", "head logits", "token ID", "Append unrestricted argmax and use that ID as subsequent cached input."),
    r("release", "on source exhausted: release", "cursor", "native prediction", "After last piece record null addressed_position and use the native final row."),
    r("stop", "stop at lf or eos limit 16", "history, budget", "stop reason", "First decoded LF, tokenizer EOS or 16th decision ends stream with LF/EOS/cap."),
)

search = Family("search", "compiler.search_plan._parse_step / compiler.search_flow.validate_steps", "backends.qwen35.search._Execution",
                "qwen.search. Bind once on every reaching path. Packet has nonempty question, A-Z labeled nonempty notes, optional string id.",
                "Update request-local artifacts and ordered trace.", "Host interpreter with declared reader",
                "Ill-typed reference/invalid CFG raises ValueError. Unhandled unavailable fields return empty/invalid with originating stage and null value.",
                "compiled", ("test_operation_contracts.FlowTests", "test_search_flow_plan.SearchFlowPlanTests", "test_search_flow_runtime.FlowTests"))
s = search.op
SEARCH = (
    s("ground", 'ground x = "question"', "request, field question", "scalar field", "Parse generated field with address null. value_span exists only for a unique case-insensitive match in the request question. Malformed field terminates invalid.", owner="Qwen linked generations and host field parser"),
    s("read", 'read x = "question" [using facts] [from unread | by "key"] [for N tokens]', "notes, question, scalar facts, eligible labels", "field or empty/invalid",
      "Direct mode may emit an invalid label. Unread excludes all selected history. Relation ranks eligible note prompts. Record selected address even if its value fails parsing. A positive N bounds value generation.",
      owner="Qwen address/value read and host eligibility/field parser", checks=("test_operation_contracts.FlowTests", "test_search_runtime.SearchTests", "test_search_runtime.NativeTests")),
    s("read.relation", 'read x = "question" [using facts] by "relation" [for N tokens]',
      "complete question and notes, relation template, earlier named facts, eligible labels", "cited scalar field or empty/invalid",
      "On the stock reader rank eligible notes by descending Yes-minus-No logit. Break ties in eligible order. "
      "Pass the winning label token into the bounded value generation and bind its parsed value and source.",
      stability="stable", stable_since="0.1.0", dispatch="backends.qwen35.search_fields.read_field / search_native.NativeSearch.read / search_relation.score_relation",
      constraints="Qwen3.5-4B-Base CPU BF16 native reader; complete lettered-note packet and previously bound relation operands.",
      owner="Host renders and ranks. Frozen Qwen scores Yes/No for each candidate and generates the value.",
      effects="One SDPA prefix prefill plus one cache-forked batch per four candidates, then a bounded value generation. "
      "The selected address enters read history even if value parsing fails.",
      failure="Empty pool yields empty. Invalid value yields invalid. Invalid token boundaries, context or scores raise ValueError. "
      "A well-formed selection or value may be factually wrong.",
      checks=("test_search_plan.SearchPlanTests", "test_search_runtime.NativeTests", "test_directed_contract.DirectedContractTests",
              "test_search_runtime.SearchTests.test_relation_key_and_all_candidate_prompts")),
    s("check", 'check v = "claim" | input.question against ref', "claim, read or evidence set", "verdict",
      "Force Yes/No/Unknown scores per source. A tie, empty set, failed read or opposing decisive sources gives insufficient. Compatible multi-source evidence gets a joint read.",
      owner="Qwen logits and host verdict rule", checks=("test_operation_contracts.FlowTests", "test_search_evidence_ops.SearchEvidenceTests")),
    s("label", "label:", "identifier", "PC landmark", "Bind exactly one forward destination and record a label event upon arrival."),
    s("if", "if ref is state goto label", "read state or verdict, forward label", "next PC", "Jump to label iff observed status/verdict equals state. Both paths require defined operands."),
    s("retry", "retry read if check is state up to N", "immediately preceding read/check, positive limit", "updated read/check",
      "Replay only the pair while verdict matches. Exclude attempted addresses, preserve prior history and stop at limit, empty pool or no selected address."),
    s("collect", "collect set = a.span, b, …", "ordered successful reads", "evidence set",
      "Preserve duplicates and order. Bare name selects whole note, .span requires a unique original match. Stale or ambiguous ranges raise ValueError.", owner="Host coordinates and tokenizer"),
    s("store", "store set at D|I|J|K|M", "evidence set, slot", "present slot",
      "Validate and serialize ordered citations against the current packet before replacing that slot. Later recall observes the most recent frame.", owner="Host framing and Qwen-routed memory", checks=("test_operation_contracts.FlowTests", "test_search_evidence_memory.EvidenceMemoryTests")),
    s("recall", "recall set from D|I|J|K|M", "slot, original packet", "evidence set or empty",
      "Empty slot ends with empty_memory_slot. Populated slot reconstructs ordered citations. Foreign packet, bad frame or digest fails.", owner="Qwen-routed memory and host verification", checks=("test_operation_contracts.FlowTests", "test_search_evidence_memory.EvidenceMemoryTests")),
    s("write", 'write x = "instruction" from set', "request, nonempty evidence set, instruction", "generated text",
      "Condition on selected witness texts. Keep generated IDs from both composition calls and return trimmed answer before first stop marker.", owner="Qwen composition and host slicing"),
    s("return", "return x", "bound scalar or evidence set", "returned result", "End this path immediately. Scalar keeps its address. Evidence set is returned whole with address null."),
)

ev = Family("evidence", "compiler.evidence_plan.parse/build", "runtime.evidence.execute",
            "qwen.evidence. Single host operation with exact operand keys or the five-stage subject/status/handoff/field/receive program.",
            "Observe original request and emit a derived result.", "Host specialist",
            "Unexpected keys or invalid coordinates/identity raise ValueError. A valid negative decision can abstain.", "compiled",
            ("test_operation_contracts.FlowTests", "test_evidence_handoff.EvidenceProgramTests"))
e = ev.op
EVIDENCE = (
    e("subject", "bind subject / resolve_subject", "question text, document text, ordered question spans, document span", "source spelling or null",
      "Return original document spelling only for bounded matching literal or supported designation relation. Empty links or partial name abstain.", dispatch="operators.evidence_subject.resolve_subject", checks=("test_operation_contracts.FlowTests", "test_evidence_subject.SubjectWitnesses")),
    e("status", "select status evidence / project_evidence", "request, operand, observation, mode, cutoffs", "role evidence and site decisions",
      "At eligible corroborated sites use ((A−B)+(reverse B−A))/2. Below competing margin rejects. Status accepts exact cutoff, weekday requires strictly above.", dispatch="operators.evidence_status.project_evidence", checks=("test_operation_contracts.FlowTests", "test_evidence_status.EvidenceStatusTests")),
    e("handoff", "handoff selected sentences / selected_sentence_handoff", "request, ordered roles, selections, original encoding", "ordered spans and witnesses",
      "Return original document slices and intersecting token indices in role then selection order, retaining duplicates and enclosing candidate coordinates. Detached citations fail.", dispatch="operators.evidence_handoff.selected_sentence_handoff", checks=("test_operation_contracts.FlowTests", "test_evidence_handoff.HandoffTests")),
    e("field", "reconcile fields / reconcile_field", "role, ordered native quotes, field stream", "value/unknown/abstain with donor",
      "Prefer a matching native field's first state. Recover a wrong-type reduction only from a typed matching quote donor. Conflict or absent donor abstains.", dispatch="operators.evidence_field.reconcile_field", checks=("test_operation_contracts.FlowTests", "test_evidence_field.ReconciliationTests")),
    e("receive", "emit joint answer", "request, ordered spans, verified role donors", "writer completion or abstention",
      "Source abstention skips write. Otherwise invoke deployment.write on exactly the validated ordered_spans, require completion/abstention with result, attach original handoff as input.",
      owner="Core validates handoff. Deployment authenticates donor bytes, runs receiver and returns receipts.", status="fused"),
)
