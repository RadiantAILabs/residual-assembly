"""Each row names a real PORTS entry. Signatures are independent of the registry."""
from .schema import Family


vm = Family("policy", "compiler.policy_plan.parse/build", "runtime.policy.execute",
            "qwen.policy. Named inputs have types json, text, bool, int or finite number. Unique let names and a final unconditional return of the common result type.",
            "Bind a new VM value and append an executed-step trace.", "Host policy VM",
            "Unknown port, wrong operand types, malformed input shape or bad result type raises ValueError. Binding exceptions propagate.",
            "compiled", ("test_operation_contracts.PolicyTests", "test_policy.PolicyTests"))
VM = (
    vm.op("input", "input x: type", "JSON packet", "typed environment", "Input keys must match declarations exactly. A bool fails int/number validation."),
    vm.op("call", "let v = port(args)", "typed values", "typed value", "Invoke the named namespace port with deep-copied arguments, check the output type and bind v."),
    vm.op("select", "let v = select(b,x,y)", "bool, T, T", "T", "Return x when b is true, else y. Both alternatives must already be defined."),
    vm.op("return", "return x [if|unless b]", "T, optional bool", "result and trace", "Unconditional or satisfied guard returns immediately. Skipped returns record taken=false and execution continues."),
)


def ports(scope, constraint, rows):
    policy_tests = "test_operation_contracts.PolicyTests."
    behavior = {"ruler": "test_ruler_stage_receipts_and_copy_splice",
                "longmem": "test_longmem_current_and_historical_paths_with_supplied_reads",
                "longbench": "test_longbench_real_writer_handoff_with_controlled_tokenizer_and_logits"}
    checks = (policy_tests + "test_every_real_port_compiles_and_refuses_wrong_arity",
              policy_tests + "test_boolean_numeric_ties_and_returns_use_actual_ports",
              policy_tests + behavior.get(scope, "test_authenticated_policy_replays_and_parent_integrity"))
    family = Family("policy." + scope, "compiler.policy_plan.build",
                    "policies." + scope + ".PORTS via runtime.policy.execute",
                    constraint, "Read deep-copied operands, bind the result, append VM trace. The caller packet remains intact.",
                    "Host policy on supplied evidence", vm.failure, "port", checks)
    witnesses = {
        ("gpqa", "prior_readings"): "test_prior_readings_requires_unmeasured_and_bound_native",
        ("ruler", "copy_verified"): "test_copy_verified_controls_splice_and_requires_bool",
        ("longbench", "read_measure"): "test_read_measure_projects_the_collected_address_and_abstains",
        ("longbench", "player_series"): "test_player_series_binds_player_identity_and_measure",
        ("longbench", "integer_sums"): "test_integer_sums_requires_exact_writes_and_decimal_line",
        ("longbench", "signed_grid_scores"): "test_signed_grid_scores_checks_both_views_confidence_and_parity",
    }
    for name, args, output, postcondition, *owner in rows:
        witness = witnesses.get((scope, name))
        yield family.op(name, name + "(" + ", ".join(arg.partition(":")[0] for arg in args.split()) + ")",
                        ", ".join(args.split()), output, postcondition,
                        checks=("test_policy_contract_gaps.PolicyGapTests." + witness,) if witness else checks,
                        **({"owner": owner[0]} if owner else {}))


RULER = tuple(ports("ruler", "Public RULER row with supported task, input and answer_prefix. Stage inputs/observations must be bound to that request.", (
    ("native_request", "row:json", "json", "Return kind native with complete user input, stripped prefix, row digest, seed and EOS convention."),
    ("sample_completion", "request:json", "text", "Decode the supplied bound tape excluding terminal EOS, or sample this request. Interior EOS or detached tape fails.", "Qwen sampler or request-bound stage replay"),
    ("uses_reader", "row:json", "bool", "True exactly for qa_1 and qa_2."),
    ("is_qa_two", "row:json", "bool", "True exactly for task qa_2."),
    ("reader_request", "row:json", "json", "For QA return a top8 request with retrieved source spans/documents. Non-QA gives null, malformed QA layout fails."),
    ("singleton_ticket", "row:json native:text", "json", "Return a copy request with card, anchor and one-based ordinal only for eligible fwe with exactly one legal card. Otherwise null."),
    ("has_ticket", "ticket:json", "bool", "True iff ticket is non-null, including an empty object."),
    ("both", "a:bool b:bool", "bool", "True iff both operands are true."),
    ("either", "a:bool b:bool", "bool", "True iff at least one operand is true."),
    ("qwen_read", "request:json", "json", "For a copy request return measured/replayed copy evidence including passed and ids. For a generation request return an object with the sampled text.", "Qwen stage provider and host replay"),
    ("observed_text", "observation:json", "text", "Return observation.text verbatim."),
    ("literal_refusal", "prediction:text", "bool", "Match the complete stripped prediction against the two installed refusal patterns, case-insensitively. Extra commentary prevents a match."),
    ("copy_verified", "observation:json", "bool", "Project the supplied passed bit. The published caller splices only on true and carries the native text on false. Missing passed raises KeyError and a non-Boolean fails VM output validation."),
    ("splice_word", "row:json native:text ticket:json emitted:text", "text", "Use the emitted UTF-8 bytes between the first and last byte as the replacement in the ticketed native answer slice."),
)))

LONGMEM = tuple(ports("longmem", "Oracle public history, scalar read or user-turn packet as named. User citations refer to original turn bytes.", (
    ("oracle", "row:json", "json", "Render the original history prompt, collect only user turns with one-based session/turn indices, retain seed and question."),
    ("native_generation", "row:json source:json", "text", "Return native stream decoded bytes as text only when bound to exact prompt and seed, else obtain that generation from provider.", "Bound native receipt or Qwen generation provider"),
    ("native_final", "decoded:text", "text", "Return left-stripped suffix after first </think>. Missing closing tag gives empty text."),
    ("prior_evidence", "source:json", "json", "Build a labeled historical question/notes packet from eligible prior history in source.prompt, or null when out of scope."),
    ("gated_scalar", "packet:json", "json", "Execute gated-scalar.ra: ineligible historical measure returns null before the reader, otherwise return scalar_read.", "Nested policy and its search provider"),
    ("no_field", "packet:json", "json", "Return null for every packet."),
    ("historical_measure", "packet:json", "bool", "False for null. Otherwise evaluate historical scalar eligibility on packet.question."),
    ("scalar_read", "packet:json", "json", "Dispatch historical-scalar.ra with the same packet, returning the stage's read result.", "Qwen search or supplied stage provider"),
    ("scalar_quote", "packet:json result:json", "text", "Unreturned or addressless result gives empty string. For a returned result verify address and value identity and recover original source wording."),
    ("scalar_admissible", "packet:json result:json quote:text", "bool", "Require nonempty scalar quote, positive lead and case-insensitive occurrence in the selected User body."),
    ("stripped_empty", "native:text", "bool", "True iff native.strip() is empty."),
    ("user_turns", "source:json", "json", "Return the source.users array preserving order and all coordinates."),
    ("present_measure", "source:json users:json", "bool", "True iff current-property witness.scope resolves the question against those turns."),
    ("user_read", "source:json users:json", "json", "Construct notes A,B,… from user turn texts in order and call the provider with original question, notes and turns.", "Host packet construction and Qwen/supplied user reader"),
    ("sole_witness", "source:json users:json read:json", "json", "Nonreturned read or nonpositive/missing multi-turn lead gives null. Otherwise use only the selected address/value to locate a sole witness."),
    ("has_citation", "citation:json", "bool", "True iff citation is non-null."),
    ("source_span", "users:json citation:json", "text", "Resolve the citation in the original turn and UTF-8 decode its actual bytes."),
    ("current_value_check", "source:json users:json read:json span:text", "json", "Send the current-value claim naming read.address and span with all user turns to claim_scores. Return its categorical logits.", "Host claim construction and Qwen/supplied score provider"),
    ("unique_yes", "logits:json", "bool", "True only for a unique Yes maximum among finite Yes, No and Unknown scores. A tie is false."),
)))

LONGBENCH = tuple(ports("longbench", "LongBench public original prompt, four ordered choices. Scoped intermediate objects come from this row's binding.", (
    ("game_scope", "row:json", "json", "Require four distinct player_N choices, ranking/measure vocabulary and a parsed game document with player_data, round_records and meta. Out of scope yields {}."),
    ("game_totals", "game:json", "json", "Run game-totals.ra on game and return its result.", "Nested policy and its selected providers"),
    ("read_measure", "game:json", "text", "Run measure.ra on game.question and the three fixed measure notes. Return the address of the sole collected source (A wins, B payout, C contributions). A non-returned search yields empty text.", "Qwen/supplied search and host projection"),
    ("player_series", "game:json measure:text", "json", "Return series for every player by ID. A tests each recorded move against that round's winner, B takes integer utilities, C takes integer contributions on rounds with total_tokens. Round responses must match the multiset of moves, even when shuffled. A missing offered player or unusable measure yields {}."),
    ("integer_sums", "series:json", "json", "Run sum-records on each player's space-separated values. Convert the signed decimal line to an integer only when emitted IDs equal proposed IDs. A failed ID comparison or malformed line discards all accumulated totals and returns {}.", "Record machine and Qwen/supplied decimal readout"),
    ("offered_rank", "game:json totals:json", "text", "Choose the unique offered player at the requested distinct rank and return its A-D letter. Empty totals or ambiguous winner yields empty text."),
    ("named_windows", "row:json", "json", "Return bound anchor, options and grouped windows with half-open offsets, or null if binding fails."),
    ("calibrated_gate", "binding:json", "bool", "Apply public_gate to the unpacked windows. Absent binding is false. Confidence requires a unique leading score and the installed minimum run."),
    ("signed_grid_scores", "binding:json", "json", "Return option-ordered longest contiguous run lengths for both window groups. Require agreement of tensor and scalar grids, parity with independent host scores, and a unique lexicographic leader whose first run is at least three. Failed agreement or confidence yields [].", "Tensor grid scan, portable scalar interpreter and host comparison"),
    ("equal_grid_views", "row:json binding:json", "json", "Build writer views from the same original document and bound windows with make_case, preserving document digest and token coordinates.", "Host window selection and checkpoint tokenizer"),
    ("unscoped_writer_scores", "views:json", "json", "Run unscoped writer on supplied views. Require exactly four finite A-D logits per projection and return decision scores.", "Qwen writer or supplied score provider"),
    ("unique_letter", "scores:json", "text", "For four ordered scores return A-D of unique max. Empty input or a tie returns empty text, other nonempty lengths fail."),
    ("boxed", "letter:text", "text", r"Empty letter gives empty text. A-D gives Answer: \boxed{LETTER}. Other inputs fail."),
    ("has_letter", "s:text", "bool", "True iff s is one of A through D."),
    ("native_text", "row:json", "text", "Use a native observation only when it binds the exact prompt digest. Otherwise sample the original prompt via provider.", "Bound observation or Qwen sampler"),
    ("native_bypass", "row:json active:bool", "text", "Run native-bypass.ra. active=true returns empty text before sampling, otherwise return native_text.", "Nested policy and its native stage"),
    ("empty_text", "", "text", "Return the zero-length string."),
    ("empty_map", "", "json", "Return an empty object."),
    ("populated", "value:json", "bool", "Return Python truth value of this JSON value. Empty object and empty array are false."),
)))

MMLU = tuple(ports("mmlu", "Frozen source-grounded MMLU projection or derived ledger/option values. Option indices are zero-based in the published program.", (
    ("validate", "row:json", "json", "Validate the public projection and native evidence schema before further reads. Invalid or detached fields fail."),
    ("native_answer", "row:json", "text", "Take the last extractable in-width choice from the native payloads. No qualifying payload yields empty text."),
    ("conflict_options", "row:json ordinary:text", "json", "With closed thinking, ordinary choice, no form guards and a distinct in-width mention, return sorted mentions plus ordinary. Otherwise []."),
    ("relation_margins", "row:json candidates:json", "json", "For a valid terminated condition/request/conclusion with colon, return yes−no per candidate, else []. Inconsistent call presence or score count fails."),
    ("top_note", "margins:json", "int", "Return first argmax, or −1 if empty."),
    ("grounded_read", "row:json rank:int", "bool", "True iff rank >= 0 and the condition has exactly one occurrence."),
    ("prior_answer", "ordinary:text candidates:json rank:int bound:bool", "text", "If bound return candidates[rank], otherwise ordinary."),
    ("monetary_scope", "row:json", "bool", "True iff screen exists, screen[0]>0 and screen[1]>=2."),
    ("measured_axis", "row:json", "text", "Return the supported requested/alternative axis under measured's agreement rules. Absent or ambiguous axis yields empty text."),
    ("is_gdp", "axis:text", "bool", "True exactly for case-sensitive GDP."),
    ("bind_ledger", "row:json", "json", "Bind events to row.case.stem and ledger, normalize anchor pairs to arrays. Binding ValueError or ZeroDivisionError yields []."),
    ("complete_events", "events:json", "bool", "Return truth value of events. Empty event list is false."),
    ("cash_total", "events:json", "text", "Sum exact rational contribution values and stringify the Fraction total. Empty list gives '0'."),
    ("prove_options", "row:json events:json value:text", "json", "Return entailed flag per proposition for the case and exact rational value. Invalid proof or zero division yields []."),
    ("unique_option", "proofs:json", "int", "Exactly one true proof yields its index. Zero or multiple true proofs give −1."),
    ("has_option", "index:int", "bool", "True iff index >= 0."),
    ("unprotected", "row:json ordinary:text bound:bool", "bool", "Require no bound read, nonempty ordinary, final channel, matching last line and sole declaration."),
    ("option_letter", "index:int", "text", "Return LETTERS[index] using ordinary Python indexing. Published caller guards the no-option sentinel. Out-of-range raises IndexError."),
)))

GPQA = tuple(ports("gpqa", "Frozen GPQA reading schema, four original A-D options or unparsed layout. Bindings operate on supplied readings.", (
    ("readings", "row:json", "json", "Return validated row. Four-option layout requires three rotations in exact order, four finite logits and two valid addressed ranges per view."),
    ("prior_readings", "row:json", "json", "Return the validated base reading unchanged when views is null. An empty list or measured rotations fail. A detached literal, incompatible manifest or invalid guard fails base validation."),
    ("native_letter", "row:json", "text", "Last non-null native marker wins. Empty marker sequence gives empty text."),
    ("candidate_pair", "row:json native:text", "json", "Require parsed four options, closed thinking, native letter and exactly one distinct rival. Return sorted pair or []."),
    ("forward_vote", "row:json pair:json", "text", "Verify forward writer sources in first/rival order against score-selected notes. Require a grounded condition and a letter in the pair or return empty."),
    ("reverse_vote", "row:json pair:json", "text", "Verify reverse writer source order and roles against that arm's scores. Missing arm gives empty text, detached source fails."),
    ("blind_prediction", "row:json", "text", "Return blind prediction digest iff guard has a nonblank blind read, else empty text."),
    ("match_prediction", "row:json blind:text pair:json", "text", "Check match prediction digest, then choose the larger yes−no margin in pair order. Tie picks first, absent prerequisites give empty."),
    ("guard_agreement", "match:text forward:text reverse:text", "bool", "True only for identical A-D letters across all three reads."),
    ("original_output", "row:json native:text incumbent:text", "text", "Changed incumbent gives answer_text. Otherwise preserve native literal, or sha256: plus its digest if no literal."),
    ("rank_rotations", "row:json", "json", "Stable descending sort per display's logits and map display indices through its original rotation. Ties keep display order."),
    ("repeats_incumbent", "panel:json incumbent:text", "bool", "Require three rankings all having incumbent first."),
    ("common_second", "panel:json", "text", "Require three rankings with same second letter, else return empty text."),
    ("has_letter", "s:text", "bool", "True exactly for a single A-D letter."),
    ("answer_text", "letter:text", "text", "Return 'Answer: ' plus an A-D letter. Invalid replacement fails."),
)))

LIVECODE = tuple(ports("livecode", "Authenticated predecision evidence and source-parent objects. Public test and model reads are consumed as receipts by this offline VM.", (
    ("authenticate", "row:json", "json", "Verify predecision Merkle path to an installed/trusted root, schema and source blob hashes. Return data, mode and blobs, rejecting detached evidence."),
    ("native_answer", "e:json", "json", "Validate native trace cap/termination, prefix length and three marker counts. Return the bound native answer address and available bytes."),
    ("stalled_prefix", "e:json", "bool", "True exactly for CUT prefix tokens and zero marker counts."),
    ("historical_writer", "e:json stalled:bool native:json", "json", "History must exist iff stalled. If stalled require one block-27 factor-four fire and 2045 cap. Otherwise carry native."),
    ("window_contract", "e:json stalled:bool", "bool", "Require stalled and either enrolled protocol or one sample with zero nonnumeric fields or positive structures in the supported format."),
    ("highest_mass", "e:json permitted:bool", "int", "Require window receipt iff permitted. Validate starts/masses and parents. Choose highest mass, then smallest start. Empty or closed gives −1."),
    ("matched_writer", "e:json permitted:bool start:int handoff:json", "json", "Closed gate carries handoff. Otherwise choose the writer bound to selected tensor or control for −1. Mismatched layouts or input coverage fail."),
    ("publisher_source", "e:json middle:json", "json", "Return null if no public packet. Otherwise require publisher receipt to bind middle answer and any literal extraction, return source and raw."),
    ("inverse_proposal", "e:json source:json", "json", "Return bound inverse candidate or null when absent. With literal source, verify proposed producer/consumer edits against AST witnesses."),
    ("inverse_read", "e:json inversion:json", "bool", "Null inversion gives false. On matched generic/addressed inputs require addressed second logit strictly greater than first."),
    ("inverse_public_pass", "e:json source:json inversion:json middle:json", "json", "Take non-null inversion only when source mismatches and inverse candidate's public run passes. Else middle."),
    ("index_base", "e:json source:json handoff:json", "json", "Prefer nonempty publisher source. On empty code with historical syntax failure, try addressed repair then zero-bias retry with verified IndexError. Else null."),
    ("index_options", "e:json base:json", "json", "On a qualified IndexError enumerate the fixed product of offsets 0,−1,+1 in order for arity one or two. Check identity option's wire. Missing required location fails."),
    ("public_example_survivors", "e:json edits:json", "json", "Return candidate indices whose publisher run status equals pass, in source order. Empty edits gives []."),
    ("menu_read", "e:json edits:json", "json", "Validate ordered generic/targeted label scores and rank by decreasing targeted logit, tie by smaller index. Empty edits gives []."),
    ("first_passing_edit", "edits:json admitted:json order:json middle:json", "json", "Return first ranked admitted nonzero edit. If the first admitted is zero or none is admitted, return middle."),
    ("conflict_safe_union", "middle:json inverse:json menu:json", "json", "If inverse unchanged take menu. If menu agrees with inverse or middle take inverse. Two conflicting changes yield middle."),
    ("materialize", "e:json chosen:json", "text", "Address mode emits sha256: plus chosen digest. Literal mode requires exact matching raw bytes. Unrelated parent blobs fail."),
)))

PORTS = (*RULER, *LONGMEM, *LONGBENCH, *MMLU, *GPQA, *LIVECODE)
