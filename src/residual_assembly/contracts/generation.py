"""Token selection, fixed dialect kernels, interventions and linked generations."""
from dataclasses import replace

from .schema import Family, StageBinding


rev = Family("reversal", "compiler.core.compile_program", "runtime.qrun.live",
             "TARDIS 0.1 / qwen.reversal. Each alphabetic word with a leading space must encode to one token at its original position.",
             "Affects the current forward and subsequent emitted history.", "Qwen and host reversal runner",
             "Bad word boundaries, gain, or instruction order raises ValueError.", "fused",
             ("test_operation_contracts.DialectTests", "test_operation_contracts.GenerationTests.test_reversal_conflict_needs_unique_peak_and_strict_gap",
              "test_readable_bindings.ReadableBindingTests"))
r = rev.op
REVERSAL = (
    r("loop", "FOR EACH SOURCE … END / for each output token:", "word list", "decision sequence", "Run once for each word in the reversal prompt, followed by one native decision."),
    r("address", "ADDRESS A FROM L27H1 | REVERSE_CURSOR / read attention|reverse", "source positions, step, attention", "position or absent",
      "Reverse selects index n−1−step. Model mode selects a unique largest source attention, ties leave the read native."),
    r("read", "READ L27H1 AT A", "address, head values", "contextual V", "Use the source V for the KV group of query head 1 when addressed."),
    r("write", "WRITE L27H1 GAIN 1|1.5 / read MODE [gain G]", "V, native gate, gain", "gated head output",
      "Replay the tail with last-position H1 equal to the addressed gated value times gain. With no read the native H1 survives."),
    r("suppress", "SUPPRESS L27H5 IF LEXICAL_CONFLICT ONCE / suppress conflict once", "winner, unique proposal, bias, logit gap, used bit", "head output and used bit",
      "Mute H5 at most once when both different words have fitted biases and bias[winner]−bias[proposal] exceeds the logit gap."),
    r("choose", "CHOOSE GREEDY / emit greedy", "vocabulary logits", "token ID", "Select unrestricted argmax after any replay."),
    r("emit", "EMIT / emit greedy", "winning ID", "history", "Append exactly that ID to the prompt for the next decision."),
    r("native", "EMIT NATIVE", "final prefix", "token ID", "Append one unedited native winner after n words, giving n+1 emitted IDs."),
)

span = Family("spans", "compiler.core.transfer_source / compiler.readable._spans", "backends.qwen35.transfer_runtime.generate_ids",
              "TARDIS 0.2/0.3 / qwen.spans. A matching prompt with at least one eligible token.",
              "Observe original positions and change the current decode decision.", "Host span binding, Qwen attention and decoder",
              "Unmatched source grammar, empty span, unknown mode or malformed fixed loop raises ValueError.", "fused",
              ("test_operation_contracts.DialectTests", "test_readable_bindings.ReadableBindingTests"))
s = span.op
SOURCE_FORMS = {
    "queried_word": "Overlapping pieces of the final queried word before ' ->' or ' is' in the first-letter template.",
    "operands": "Overlapping pieces of both single digits in a terminal digit + digit = expression.",
    "list": "Overlapping pieces of the list on the final List: line preceding newline and Copy:.",
    "data_digits": "Both single-digit spans on line one of the two-digit, lowercase word-list grammar.",
    "data_words": "All pieces overlapping the lowercase word list on line two of the data grammar.",
    "data_last_word": "Only pieces overlapping the final word on line two of the data grammar.",
    "mixed_words": "All pieces overlapping lowercase words in single-space-separated word/unsigned-integer records.",
}
STOP_FORMS = {
    "first_symbol": "First nonblank decoded text or EOS, at most 4 decisions.",
    "decimal_line": "Decoded LF or EOS, at most 8 decisions.",
    "copied_line": "Decoded LF or EOS, at most source position count + 8 decisions.",
    "data_line": "Decoded LF or EOS, at most 16 decisions.",
}
SPANS = (
    *(s("input_" + key, "INPUT " + key.upper() + " / input." + key, "prompt text, tokenizer offsets",
        "ordered positions", post, dispatch="backends.qwen35.transfer_runtime.source_slots") for key, post in SOURCE_FORMS.items()),
    *(s("stop_" + key, "GENERATE UNTIL " + key.upper() + " … END / stop at " + key,
        "history, step", "stop predicate", post) for key, post in STOP_FORMS.items()),
    s("address", "ADDRESS A FROM L27H1|FORWARD_CURSOR|REVERSE_CURSOR / read attention|forward|reverse",
      "step, eligible positions, attention row", "position or absent", "Cursor modes select slots[step] or slots[−1−step] within range. Model mode needs a unique maximum among slots. Tie/exhaustion preserves native mixture."),
    s("read", "READ L27H1 AT A", "position, KV values", "contextual V", "Read group-shared V at A from L27, before gating."),
    s("write", "WRITE L27H1 GAIN 1", "addressed V, mixture", "head mixture", "Replace only last-position H1 mixture with V before native gating/projection, or project the addressed alternate for POST27 edits."),
    s("choose", "CHOOSE GREEDY", "logits, optional boundary veto", "token ID", "Take the vocabulary argmax unless active suppression substitutes the best continuation."),
    s("emit", "EMIT / emit greedy", "winning ID", "history", "Append the chosen token and record chosen source position, including null after exhaustion."),
)

edit = Family("spans", "compiler.operator_plan.instruction/validate_ops", "backends.qwen35.operators.operator_hooks",
              "0.3 B12 edits run after block index 11 on the first decision. POST27 edits run after attention on each decision. Ordered within stage. Gains finite float32, PCA fractions in [0,1].",
              "Change only the last query row at the specified stage.", "Ordered float32 tensor arithmetic then cast to model dtype",
              "Invalid stage/operands, unexpected bank digest, nonfinite applied residual, or restoration of nonzero RMS from zero raises ValueError.",
              "compiled", ("test_operation_contracts.DialectTests", "test_readable_bindings.ReadableBindingTests.test_extended_controls"))
e = edit.op
EDITS = (
    e("subtract_pca", "B12 SUBTRACT PCA f", "row x, fit U and mu, fraction", "row", "x − f U(Uᵀ(x−mu))."),
    e("redirect_pca", "B12 REDIRECT PCA f", "row x, fit U and W and mu, fraction", "row", "x − f W(Uᵀ(x−mu))."),
    e("add_format", "B12 ADD FORMAT GAIN g", "row x, fit format_shift, gain", "row", "Return x + g * format_shift."),
    e("add_shared", "B12 ADD SHARED GAIN g", "row x, fit s, gain", "row", "Return x + g * s."),
    e("add_task", "B12 ADD TASK t SHARED a SPECIFIC b", "row x, task fit, gains", "row", "Unequal gains add a*s + b*q[t]. Equal gains use the fitted a*d[t]. Tasks are copy, reverse, first-letter and addition."),
    e("add_signal", "B12 ADD SIGNAL t direction GAIN g", "row x, named signal, gain", "row", "Add g * bank[t.direction] for the named task and right/wrong/shared direction."),
    e("scale", "B12 SCALE g | POST27 SCALE g", "current row, gain", "row", "Multiply the entire current stage row by g, including prior edits."),
    e("restore_rms", "B12 RESTORE RMS | POST27 RESTORE RMS", "current row, native stage reference", "row", "Rescale to the reference RMS, preserving direction for nonzero input. Two zero rows yield zero."),
    e("h1_gain", "POST27 H1 GAIN g", "native row n, current row x, gain", "row", "Return n+g*(x−n). Gain zero restores n even following other POST27 edits."),
    e("prefill_clean", "PREFILL CACHE CLEAN / retain clean prefill", "prefill, B12 edits", "cache",
      "With B12 edits retain the B12-disabled prefill cache and use the edited pass for first logits.", effects="Choose cache carried to later decisions.", dispatch="backends.qwen35.transfer_runtime.generate_ids"),
    e("observe_boundary", "OBSERVE BOUNDARY", "logits, normalized hidden", "boundary record",
      "Record best boundary, best continuation, their score difference and the normalized hidden row.", effects="Append readout to trace.", dispatch="backends.qwen35.boundary.BoundaryReadout.choose"),
    e("suppress_boundary", "SUPPRESS BOUNDARY UNTIL SOURCE_END | STEPS n", "logits, step, release", "winning ID",
      "Before release, replace a winning EOS/LF boundary by best finite continuation. At or after release retain native winner. first_symbol policy rejects suppression.",
      effects="Veto an output decision.", dispatch="backends.qwen35.boundary.BoundaryReadout.choose"),
)

lookup = Family("lookup", "compiler.occurrence_plan.parse", "backends.qwen35.occurrence.execute / backends.qwen35.primitives.RecordSpelling.predecessor",
                "TARDIS 0.4 / qwen.lookup. Fixed instruction order, lowercase anchor, one-based ordinal, words/unsigned integers.",
                "Observe source and build the copy selection.", "Installed spelling, equality and prefix-count tensor operations",
                "Invalid input, missing ordinal occurrence or absent preceding word raises ValueError in execute.", "fused",
                ("test_operation_contracts.DialectTests", "test_operation_contracts.PythonOperatorTests.test_occurrence_roles_with_controlled_values_and_tied_head",
                 "test_readable_bindings.ReadableBindingTests.test_example_plans_are_identical"))
k = lookup.op
LOOKUP = (
    k("input", "INPUT WORD_INTEGER_RECORDS", "literal token IDs", "record spellings", "Expand tokenizer spellings preserving piece-to-source coordinates."),
    k("match", "MATCH_WORD ARG_ANCHOR", "word records, anchor", "match mask", "Qualify complete matching words, skipping intervening integers."),
    k("vcount", "VCOUNT THROUGH SOURCE", "match mask", "prefix counts", "Count matches cumulatively in source order."),
    k("select_occurrence", "SELECT_OCCURRENCE ARG_ORDINAL", "match mask, prefix counts, ordinal", "selected match", "Select the match with prefix count equal to the supplied positive ordinal."),
    k("preceding_word", "PRECEDING_WORD", "selected match, word locations", "token interval", "Choose closest earlier word, skipping numbers. First word has no predecessor."),
    k("read_embeddings", "READ SOURCE_EMBEDDINGS", "interval, embedding table", "piece vectors", "Index the original input embeddings from start through end inclusive."),
    k("write_residual", "WRITE FINAL_RESIDUAL", "piece vector, final pre-norm row", "prediction row", "Replace final pre-norm row with the current selected piece embedding while copying.", owner="Tensor hook"),
    k("choose", "CHOOSE GREEDY", "prediction row, tied head", "ID", "Append unrestricted winner and record copy_piece_matches against the proposed source ID.", owner="Qwen decoder"),
    k("return_lf", "RETURN LF / emit word line", "exhausted pieces, LF embedding", "stream", "If the next decision is reached, supply the LF embedding once and set boundary_write true.", owner="Tensor hook and Qwen decoder"),
    k("release", "RELEASE / emit word release", "exhausted pieces", "native stream", "Continue without LF write until decoded LF, EOS or cap. boundary_write remains false.", owner="Qwen decoder"),
)

gen = Family("generate", "compiler.generation_plan.parse", "backends.qwen35.transfer_runtime.generate_ids",
             "qwen.generate token loop. Read/scale sites are blocks 3..31 step 4 and heads 0..15.",
             "Current decision and its emitted history.", "Host cursor and frozen Qwen",
             "Bad site, nonfinite/out-of-range scale, or emitting another binding raises ValueError.", "compiled",
             ("test_operation_contracts.GenerationTests", "test_generation.GenerationTests"))
g = gen.op
GENERATE = (
    g("tokens", "input.tokens[.reversed()]", "literal UTF-8 input", "cursor", "Tokenize without special tokens. Visit every original position once in forward or reverse order unless EOS intervenes."),
    g("read", "read(source.next()) [using block[b].head[h]]", "cursor, contextual values", "head mixture", "At decision i replace the selected head mixture by the visited V. Default read site is [27,1]."),
    g("scale", "at block[b]: head[h].output *= g", "gated output, float gain", "gated output", "Scale only the last-position slice for h before output projection. Repeated edits multiply in source order."),
    g("emit", "for each output token: … emit greedy using value", "vocabulary scores", "IDs and source-position trace", "Append the unrestricted argmax. Empty input gives zero decisions. EOS or exhausted cursor ends the stream."),
)

lit = Family("literal", "compiler.generation_plan.parse / compiler.literal_plan.build", "backends.qwen35.literal_runtime.bind/generate",
             "qwen.generate fitted word loop. One ASCII space between records, no surrounding whitespace, at least one lowercase word. Only mixed_reversal admits digit records.",
             "Bind word occurrences and a piece schedule.", "Host tokenization and permutation",
             "Bad grammar, unknown order, unsupported token boundary or odd pair_swap count raises ValueError.", "compiled",
             ("test_operation_contracts.GenerationTests", "test_literal_generation.LiteralGenerationTests"))
l = lit.op
LITERAL = (
    l("pair_swap", "input.word_spans.permuted(pair_swap)", "even word list", "position list", "Order indices 1,0,3,2,… while preserving each occurrence's internal piece order."),
    l("deinterleave", "input.word_spans.permuted(deinterleave)", "word list", "position list", "Read indices 0,2,4,… followed by 1,3,5,…, including duplicate occurrences."),
    l("mixed_reversal", "input.word_spans.permuted(mixed_reversal)", "word and digit records", "position list", "Discard numeric records and reverse word occurrences, preserving internal piece order."),
    l("aligned", "prompt = aligned(input)", "raw text, permutation", "prompt and offsets", "Embed exact data bytes in the order-specific worked prompt, and locate each word's original character range in tokenizer offsets."),
    l("read", "read(source.next()) using fitted", "piece position, fitted controls", "edited Qwen activations", "Apply addressed mixture gains and pre-sigmoid gate offsets at blocks 27 and 31 for the scheduled decision.", owner="Fitted GatedWriter with Qwen V/gates", effects="Intervene on current decision."),
    l("emit", "emit greedy using value", "edited logits", "token ID", "Append unrestricted vocabulary winner, recording addressed and emitted IDs separately.", owner="Qwen decoder", effects="Advance cache and token history."),
    l("return_lf", "on source exhausted: return lf", "exhausted schedule, LF embedding", "one greedy boundary decision",
      "Once at exhaustion, supply the checkpoint's LF embedding to the final norm. Run the unrestricted head and normal decoder stop rule. A miss releases later decisions.",
      owner="Host detects source exhaustion; tensor write, Qwen final norm and vocabulary head",
      constraints="Qwen3.5-4B-Base literal word loop, eager BF16 CPU binding, complete source schedule and single-token LF.",
      effects="Release content reads, replace the last-position pre-norm residual once, then commit the greedy token and cache.",
      stability="stable", stable_since="0.1.0", checks=("test_literal_policies.ReturnTests",)),
    l("single_head", "read(source.next()) using block[27].head[1] gain 1.5", "source piece, contextual V", "single-head proposal",
      "At the chosen source route L27H1's contextual value into that head and scale its gated output by 1.5 before projection.",
      owner="Frozen Qwen attention and host-scheduled hook", stability="experimental", checks=("test_literal_policies.RetryTests",)),
    l("retry_fitted", "then fitted on mismatch", "addressed ID, primary vocabulary winner, initial cache", "one emitted token",
      "If the primary winner differs from the addressed ID, discard its fork and retry with both fitted blocks from the original input and cache. Commit one winner and its cache.",
      owner="Host compares current winner with addressed input ID; Qwen reads and decodes, using fitted controls on retry.",
      constraints="Qwen3.5-4B-Base literal word loop, eager BF16 CPU, complete bound source and literal copy semantics.",
      effects="Fork the original cache for the primary. On a mismatch discard that fork and run one fitted pass. Commit one cache and one greedy token.",
      stability="stable", stable_since="0.1.0", checks=("test_literal_policies.RetryTests",)),
    l("release", "on source exhausted: release", "exhausted schedule", "native decisions", "Later source positions are null. Stop at LF/EOS even during the schedule or at max(12,piece_count+4).", effects="Remove fitted controls."),
)


GEN_TEST = "test_generation_stage_handoffs.GenerationHandoffs."
CURSOR = GEN_TEST + "test_compiled_native_forward_inside_attention"
SPAN = GEN_TEST + "test_spans_clean_prefill_edits_address_release_and_boundary"
INVALID = GEN_TEST + "test_invalid_projection_unwinds_at_first_reached_port"
FITTED = GEN_TEST + "test_literal_schedule_writer_and_unedited_release"
REVERSE = GEN_TEST + "test_reversal_reads_tail_and_fixed_final_decision"
OCC = GEN_TEST + "test_occurrence_selected_span_embeddings_lf_and_release"
COUNT_HEAD = GEN_TEST + "test_occurrence_machine_routes_count_head_and_only_emits_for_active_lanes"
RESIDUAL = GEN_TEST + "test_residual_selector_remap_capture_writer_and_release"
COMPOSE = GEN_TEST + "test_compose_source_order_named_artifacts_and_scheduler_recovery"

transfer = StageBinding("spans", "Original prompt text or directly supplied IDs. Artifacts retain prompt IDs, "
                        "effective slots and emitted history.", "Host source binder and Qwen attention/decoder",
                        "A handler can run a separate native call on the loaded engine while the current model "
                        "pass or decision is suspended. Return to that site with its own feedback cache.", (SPAN,))
cursor = replace(transfer, binding="generate", checks=(CURSOR, INVALID))
fitted = replace(transfer, binding="literal", original="Original text or directly supplied bound map. Artifacts "
                 "carry the fitted writer and original word-piece binding.", owner="Host schedule and fitted Qwen writer",
                 checks=(FITTED,))
reverse = replace(transfer, binding="reversal", original="Caller word list, original prompt/source IDs and "
                  "effective emitted history.", owner="Host reversal runner and Qwen dense/tail passes",
                  resumption="Return to the current fixed-count decision on the same engine. The next dense pass "
                  "rebuilds its input from the effective history.", checks=(REVERSE,))
occurrence = replace(transfer, binding="lookup", original="Original {data, anchor, ordinal}, or direct machine "
                     "lane operands. Artifacts retain source IDs, embeddings and original/effective bounds.",
                     owner="Installed tensor matcher, host lane loop and Qwen decoder", checks=(OCC,))
residual = replace(transfer, binding="residual_lookup", original="Original request text or a pre-bound writer "
                   "mapping. Artifacts retain canonical parse/choice and scores on selection, original IDs and "
                   "remapped positions in the writer.", owner="Host character binder, learned tensor selector and "
                   "Qwen residual writer", checks=(RESIDUAL,))
composition = replace(transfer, binding="compose", original="Original prompt text with shared stream, residual and "
                      "attention tables at each generation.", owner="Host composition interpreter and Qwen decoder",
                      resumption="Resume this source-order generation and its own token/cache loop. An installed "
                      "handler selects exact serial execution even for a batched request. Later calls consume the "
                      "published artifacts. The ordinary scheduler returns on scope exit.", checks=(COMPOSE,))

# A tensor port validates the row *at that site*. A read, pre-norm write,
# normalized head input and vocabulary logit vector are different operands.
TENSOR = "After may project a finite strided tensor of matching shape, dtype and device. "
TEXT = "Before may project text for binding. Direct pre-bound inputs are observed. After observes the complete result."
EMISSION = ("After may project the chosen integer ID within the actual logits width. Append the effective ID "
            "to the reached stream. The next decision and the binding's stopping rule use that history.")
GENERATION_STAGES = (
    *(binding.at(op_id, "request", post) for binding, op_id, post in (
        (transfer, "spans.address", TEXT), (cursor, "generate.tokens", TEXT), (fitted, "literal.aligned", TEXT),
        (residual, "residual_lookup.bind", TEXT), (composition, "compose.generate",
         "Before may project prompt text for tokenization. After observes the complete composition result."),
        (reverse, "reversal.loop", "Before may project a nonempty sequence of alphabetic words. The binder checks "
         "single-token boundaries and the loop uses that sequence. After observes its tokens and text."),
        (occurrence, "lookup.input", "Before may project data and anchor strings and a positive integer ordinal "
         "in a same-key mapping. Direct Machine.run operands are observed. After observes the lane result(s)."))),
    *(binding.at(op_id, "emit", EMISSION) for binding, op_id in (
        (transfer, "spans.emit"), (cursor, "generate.emit"), (fitted, "literal.emit"), (reverse, "reversal.emit"),
        (occurrence, "lookup.choose"), (residual, "residual_lookup.emit"), (composition, "compose.emit"))),
    *(binding.at(op_id, "source_slots", "After may supply an ordered list of positions from the original eligible "
                 "slots. The effective list drives addressing, source-exhaustion budgets and source-end suppression.")
      for binding, op_id in ((transfer, "spans.address"), (cursor, "generate.tokens"))),
    *(binding.at(op_id, "address", "After may supply an eligible original position or None at the selected block "
                 "and head. Weights and the pass name identify this read. Dispatch read or release on that choice.")
      for binding, op_id in ((transfer, "spans.address"), (cursor, "generate.read"))),
    *(binding.at(op_id, "read", TENSOR + "The selected contextual V at the effective position enters this head "
                 "before gating, or the addressed input of the POST27 editor.")
      for binding, op_id in ((transfer, "spans.read"), (cursor, "generate.read"))),
    *(binding.at(op_id, "release", TENSOR + "On a reached unaddressed decision use the effective native mixture "
                 "at this head. A source-exhausted cap may finish before release is reached.")
      for binding, op_id in ((transfer, "spans.write"), (cursor, "generate.read"))),
    *(transfer.at(op_id, op, TENSOR + "Consume the rounded result of the complete edit schedule at this site. "
                  "Details expose the input row, ideal FP32 candidate and pass name.")
      for op_id, op in (("python.block12", "b12"), ("python.post_attention", "post27"))),
    transfer.at("spans.prefill_clean", "retain_cache", "After observes the clean prefill cache kept for feedback. "
                "The edited decision pass supplies logits and retains a distinct decision_cache at emit."),
    transfer.at("spans.suppress_boundary", "boundary", "After may project the Boolean suppression flag consumed "
                "by boundary.choose on this decision, with logits and the release threshold in details."),
    transfer.at("spans.observe_boundary", "boundary_readout", "After observes the resulting readout before emission, "
                "including the suppression outcome on the effective flag."),
    fitted.at("literal.aligned", "source_schedule", "After may project an ordered list drawn from the bound original "
              "word-piece positions. The effective schedule drives the fitted read and its decision cap."),
    fitted.at("literal.read", "address", "After may select any originally eligible word-piece position. Both fitted "
              "attention layers use that position at this decision."),
    fitted.at("literal.read", "read", TENSOR + "At each fitted block (27 and 31), pass the effective per-head mixtures "
              "into gating/output projection. Details include the original mixtures, V, block and source."),
    fitted.at("literal.return_lf", "return_lf", TENSOR + "Supply the reached newline row to the final normalization, once."),
    fitted.at("literal.retry_fitted", "retry_read", "Use the primary greedy mismatch, or a replacement Boolean, to choose whether to retry before emission."),
    fitted.at("literal.release", "release", "After observes None and the current cache at a reached unaddressed "
              "decision. The native body runs with the fitted controls released."),
    fitted.at("literal.emit", "writer", TENSOR + "The vocabulary head consumes the effective final normalized row."),
    reverse.at("reversal.address", "address", "After may supply a valid word slot or None. The dense logits, "
               "source probabilities and selector decision are available alongside the proposed slot."),
    reverse.at("reversal.suppress", "suppress", "While the one-shot mute is available, after may project the Boolean "
               "used by the tail. A taken mute consumes that opportunity."),
    reverse.at("reversal.read", "read", TENSOR + "The reached tail uses the selected contextual V before gain and gate."),
    reverse.at("reversal.choose", "writer", TENSOR + "After a reached tail, greedy choice uses the effective vocabulary "
               "scores. Head norms remain in details."),
    reverse.at("reversal.native", "release", "Without an address or mute, after may project compatible native logits "
               "for greedy selection. A mute-only release observes None before replaying the tail."),
    occurrence.at("lookup.preceding_word", "predecessor", "After may project valid inclusive source bounds for this "
                  "lane. The copy loop uses them without recomputing the match/count. An invalid address exposes None "
                  "for observation before the compiled lookup fails.", checks=(OCC, GEN_TEST +
                  "test_occurrence_missing_predecessor_stops_before_writer")),
    occurrence.at("lookup.read_embeddings", "address", "After may select an original token position inside the "
                  "effective inclusive predecessor bounds for a copying lane."),
    occurrence.at("lookup.read_embeddings", "read", TENSOR + "The copy lane sends the selected source embedding "
                  "to its residual write."),
    occurrence.at("python.occurrence_count_head", "read", TENSOR + "A routed count-head lane installs its selected "
                  "head value into the mixture before amplification. Details expose the actual attention weights.",
                  checks=(COUNT_HEAD,)),
    occurrence.at("lookup.write_residual", "write", TENSOR + "On copy or LF return, use the effective row at the "
                  "input to final normalization. Details expose the native row for this lane."),
    occurrence.at("lookup.return_lf", "return_lf", TENSOR + "The LF decision proposes the effective newline "
                  "embedding to the write port."),
    occurrence.at("lookup.release", "release", "After observes the free decision with lane and cache. The native "
                  "body supplies the prediction state."),
    occurrence.at("lookup.choose", "writer", TENSOR + "Project the normalized row batch consumed by the vocabulary "
                  "head. Only active lanes visit emit.", checks=(OCC, COUNT_HEAD)),
    residual.at("residual_lookup.bind", "bind", "After observes the parsed request and canonical binding used by the "
                "selector. Original and canonical token coordinates remain distinct."),
    residual.at("residual_lookup.previous", "selector", "After may project a tagged canonical document start or -1. "
                "Keep the raw ordered choice/scores. The character-offset binder remaps the effective source to "
                "the original request.", checks=(RESIDUAL, GEN_TEST + "test_checkpoint_standalone_space_pieces_survive_stage_observation")),
    residual.at("residual_lookup.pieces", "source_schedule", "After observes the remapped original positions before "
                "the writer captures them in one prefill."),
    residual.at("residual_lookup.read", "capture", TENSOR + "Save the effective matrix of normalized original block "
                "rows for subsequent piece reads."),
    residual.at("residual_lookup.pieces", "address", "After may select a captured original position for this step. "
                "The writer indexes its row in the effective capture."),
    residual.at("residual_lookup.read", "read", TENSOR + "Use the effective piece row in the configured FP32 mix."),
    residual.at("residual_lookup.release", "release", TENSOR + "After exhaustion the native prediction state supplies "
                "the writer input alongside the current feedback cache."),
    residual.at("residual_lookup.mix", "writer", TENSOR + "The head scores the effective mixed or released state."),
    residual.at("residual_lookup.stop", "writer_result", "After observes the assembled decisions, consumed positions, "
                "effective IDs, decoded text and stop reason."),
    composition.at("compose.generate", "generate", "Observe the compiled call before it runs and its report after it "
                   "publishes artifacts. Decision frames retain this generation as parent."),
    composition.at("compose.prompt_argmax", "prompt_argmax", "After may replace the token gathered at this attention "
                   "address with an in-vocabulary integer. Preserve address provenance in the prompt source ranges."),
    composition.at("compose.tokens", "prompt", "Before may project a same-length list of in-vocabulary IDs. The first "
                   "body pass consumes this assembled prompt. Details identify each term's original range."),
    composition.at("compose.capture_attention", "capture_attention", "After observes the attention artifact stored "
                   "at this decision and its binding. The next addressed read consumes this named artifact."),
    composition.at("compose.replace", "replace", TENSOR + "The head consumes the effective checked donor row. "
                   "Details expose the donor artifact and the native row."),
    composition.at("compose.capture", "capture", TENSOR + "Save a detached copy of the effective capture for later "
                   "donor reads. Projection here affects the saved row, independently of the current head input."),
    composition.at("compose.emit", "emit_tokens", "After may project a same-length list of in-vocabulary IDs before "
                   "publishing the named stream. Later prompt terms use exported_tokens and the producer retains its "
                   "actual tokens. In integrated search, finish_operand and the evidence writer's continuation "
                   "prefill the effective opening from begin_operand and begin_answer respectively.",
                   checks=(COMPOSE, "test_private_handoffs.PrivateSearch.test_ground_stream_type_width_and_consumer",
                           "test_private_handoffs.PrivateSearch.test_integrated_search_writer_prefills_the_exported_opening")),
)
