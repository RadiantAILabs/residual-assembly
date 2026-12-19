"""Source-order composition and the physical PyTorch sites it can bind."""
from .schema import Family, StageBinding


PLAN = "test_native_handoff_language.PlanTests."
CALL = "test_native_handoff_language.DispatchTests."
HF = "test_native_handoff_language.IntegrationTests."
ADAPTER = "test_native_handoff_runtime.ForwardingTests."
SITE = "test_native_handoff_runtime.NativeQwenTests."
LIVE_SITE = "test_native_handoff_runtime.CheckpointTests.test_all_physical_sites_and_native_decode"
DRIVER = "backends.qwen35.native_handoff."
EXEC = "runtime.native_program."
native = Family(
    "native", "compiler.composition_plan.parse / compiler.native_plan.build", EXEC + "execute",
    "qwen.compose ra.composition/3. At least one native generate or forward. Resolve unique typed names in source order.",
    "Bind live values in this invocation. Only step metadata and selected IDs enter the JSON report.",
    "Host composition interpreter",
    "Wrong artifact type, unknown/forward reference, duplicate name or missing deployment binding raises ValueError.",
    "compiled", (PLAN + "test_source_order_types_and_plan_integrity",),
)
n = native.op

NATIVE = (
    n("generate", "native generate g from prompt for native|N:", "model, input mapping or token terms, optional GenerationConfig and kwargs",
      "native call with named exports",
      "Dispatch model.generate once. A positive N supplies max_new_tokens. 'for native' delegates the limit. Preserve HF sampling, processors, stopping, returned sequences and cache.",
      dispatch=EXEC + "_native_generate / " + DRIVER + "execute", owner="Transformers model.generate",
      effects="Generation may advance RNG, cache and generation callbacks.",
      failure="Conflicting input/setting keys or budgets fail. Model and callback exceptions propagate.",
      checks=(CALL + "test_normal_cli_load_tokenize_and_generate", ADAPTER + "test_exact_arguments_and_return_object",
              HF + "test_stock_generate_matches_transformers", SITE + "test_sampled_generation_native_processors_stopping_cache_and_rng")),
    n("forward", "native forward g from prompt:", "model, input mapping or token terms, forward kwargs", "native forward call with named exports",
      "Call model(**inputs, **kwargs) once. Preserve caller gradient mode, model hooks, complete native output and supplied cache mutations.",
      dispatch=EXEC + "_native_call / " + DRIVER + "forward", owner="PyTorch model.__call__ and Qwen forward",
      effects="Run one native forward. Autograd graph and mutable model state follow the caller's model.",
      failure="A generation budget, tokens export, generation-only option or duplicated argument fails. Native forward exceptions propagate.",
      checks=(ADAPTER + "test_forward_uses_one_native_call_with_all_inputs",
              HF + "test_forward_preserves_gradients_and_full_hf_output_and_exits_sites",
              SITE + "test_forward_mutates_supplied_hybrid_cache", PLAN + "test_new_operations_check_the_owner_and_exact_source")),
    n("input_native", "input.native", "caller or deployment model input mapping", "native_inputs",
      "A sole mapping reference forwards every key with its value by reference, including model-specific inputs. Raw output alone requires no input_ids.",
      dispatch=EXEC + "_Artifacts / _native_call",
      checks=(CALL + "test_pure_native_forwards_opaque_inputs_and_output_without_ids",
              CALL + "test_forward_kwargs_and_opaque_artifacts_keep_identity")),
    n("input_request", "input.request", "caller's original request", "request",
      "A named projection or site factory receives the original request by identity. A missing request fails when read. Deployment.prepare can bind it separately from model_inputs.",
      dispatch=EXEC + "_Artifacts.read / live", checks=(CALL + "test_cli_deployment_reads_bytes_and_combines_original_with_output",
                                                       CALL + "test_resume_uses_original_request_selected_ids_output_and_cache_by_identity")),
    n("prepare", "ra-run --deployment module:factory / Deployment.prepare(engine, file_bytes)",
      "loaded engine, original file bytes", "model input mapping and original request",
      "Call the configured prepare function once and bind its two results as input.native and input.request. The default decodes UTF-8 and tokenizes without special tokens.",
      dispatch=EXEC + "live", owner="Deployment host adapter or default tokenizer",
      failure="Invalid factory, wrong Deployment type, malformed UTF-8 on the default path or non-mapping inputs fail.",
      checks=(CALL + "test_cli_deployment_reads_bytes_and_combines_original_with_output",
              CALL + "test_normal_cli_load_tokenize_and_generate")),
    n("token_prompt", "input.tokens / tokens + prompt_argmax(attention) + tokens", "token streams, optional RA attention address", "single-row input_ids mapping",
      "Lazily extract the single original ID row when named. Concatenate actual IDs in operand order, preserving repeats. Each addressed term contributes one ID and records its source and prompt coordinates.",
      dispatch=EXEC + "_Artifacts.read / _native_call",
      failure="Negative, Boolean or nonscalar IDs, multiple input rows, empty assembled prompt or non-token terms fail.",
      checks=(CALL + "test_native_id_concatenation_and_scope_exit",
              CALL + "test_ra_decoder_receives_native_ids_and_supplies_the_next_native_prompt")),
    n("option", "option key = JSON", "native call, JSON value, per-call deployment settings", "native call kwargs",
      "Parse one finite JSON value and merge distinct program and deployment keys. Python-only settings including GenerationConfig and processors travel in the named deployment registry.",
      dispatch=EXEC + "_options / _check_input_options",
      failure="Duplicate settings, conflicting length/input keys, wrong registry or generation-specific options on forward fail.",
      checks=(PLAN + "test_json_option_quoting", CALL + "test_native_registries_and_static_duplicates_fail_up_front",
              CALL + "test_bad_inputs_options_and_ambiguous_token_exports")),
    n("emit_tokens", "emit tokens as ids (native generate)", "single decoder-only input_ids prefix, returned sequences or ID tensor", "tokens",
      "Verify the single returned row begins with the nonempty input prefix and export every remaining ID in order, including any terminal ID.",
      dispatch=EXEC + "_suffix",
      failure="Encoder-decoder model, wrong prefix, missing or multiple rows, or incompatible IDs raise ValueError.",
      checks=(CALL + "test_resume_uses_original_request_selected_ids_output_and_cache_by_identity",
              CALL + "test_bad_inputs_options_and_ambiguous_token_exports")),
    n("generate_output", "emit output as raw (native generate)", "native generate return value", "native_output",
      "Retain the entire generate return object by identity. Optional fields and arbitrary return formats remain accessible to in-process consumers.",
      dispatch=EXEC + "_native_call", checks=(CALL + "test_pure_native_forwards_opaque_inputs_and_output_without_ids",
                                             CALL + "test_resume_uses_original_request_selected_ids_output_and_cache_by_identity")),
    n("forward_output", "emit output as raw (native forward)", "native forward return value", "forward_output",
      "Retain the exact forward result, including any loss, logits, hidden states, attentions and attached gradient graph. Host code selects any needed fields.",
      dispatch=EXEC + "_native_call", checks=(HF + "test_forward_preserves_gradients_and_full_hf_output_and_exits_sites",
                                              CALL + "test_forward_kwargs_and_opaque_artifacts_keep_identity")),
    n("emit_cache", "emit cache as state", "generate or forward output with past_key_values", "cache",
      "Bind the non-null past_key_values field or attribute by identity. Later in-place updates are visible through the alias.",
      dispatch=EXEC + "_native_call", failure="Missing or null cache raises ValueError at the producing call.",
      checks=(CALL + "test_bad_host_return_and_unavailable_cache", CALL + "test_forward_kwargs_and_opaque_artifacts_keep_identity",
              CALL + "test_single_forward_cache_only_and_missing_cache",
              SITE + "test_structured_replacement_carries_selected_cache")),
    n("project_tokens", "project ids = handler(args) as tokens", "named deployment callable, earlier artifacts", "tokens",
      "Call the handler once with the declared operands in order. Bind a list of nonnegative integer IDs, usable by later RA and native calls.",
      dispatch=EXEC + "_Artifacts.project / _tokens", owner="Deployment host projection",
      failure="Missing handler or result other than a flat list/tuple of integer IDs (or a value converting to one with tolist) fails. Booleans fail.",
      checks=(CALL + "test_bad_host_return_and_unavailable_cache", HF + "test_interleaved_compiled_cli_with_data_only_masks")),
    n("project_native_inputs", "project inputs = handler(args) as native_inputs", "named deployment callable, earlier artifacts", "native_inputs",
      "Keep the returned mapping by reference. The next mapping-based call expands all its keys. The deployment owns any custom row choice, positions, mask and cache preparation.",
      dispatch=EXEC + "_Artifacts.project / _Artifacts.publish", owner="Deployment host projection",
      failure="Non-mapping result fails before its consumer. Conflicting call options fail when the mapping becomes available.",
      checks=(CALL + "test_resume_uses_original_request_selected_ids_output_and_cache_by_identity",
              CALL + "test_bad_host_return_and_unavailable_cache")),
    n("project_artifact", "project value = handler(args) as artifact", "named deployment callable, earlier artifacts", "artifact",
      "Publish any returned Python value by reference, including None, mutable objects or differentiable tensors. Another projection or a site factory receives the same value.",
      dispatch=EXEC + "_Artifacts.project / _Artifacts.publish", owner="Deployment host projection",
      failure="Direct use as a token stream, native input mapping or RA residual fails static type checking.",
      checks=(CALL + "test_forward_kwargs_and_opaque_artifacts_keep_identity", PLAN + "test_new_operations_check_the_owner_and_exact_source",
              HF + "test_interleaved_compiled_cli_with_data_only_masks")),
    n("resume", "resume next_inputs from mapping after raw", "producing input mapping, its native_output", "resumed_inputs",
      "Bind raw.sequences and the same DynamicCache with a mask extended by one visible position per actual suffix ID. Recheck snapshots, cache identity and length before dispatch. HF consumes the one uncached ID and advances the cache.",
      dispatch=EXEC + "_Continuation.capture / _Artifacts.resume / _native_generate",
      owner="Host validates lineage and extends the mask. Transformers consumes IDs and updates the hybrid cache.",
      constraints="One decoder-only text row, optional binary left-padded mask, greedy or one-row sampling with caching. Producer must return a structured generation from exactly this mapping. Consumer is native generate.",
      effects="Share a mutable cache. Reusing a branch after its cache length has advanced fails.",
      failure="Wrong source or output kind, nonextending sequence, unsupported settings/position state, stale IDs/mask/cache or cache length unequal to returned length minus one fail.",
      checks=(PLAN + "test_new_operations_check_the_owner_and_exact_source",
              HF + "test_resume_matches_uninterrupted_hybrid_decode_and_extends_actual_mask",
              HF + "test_resume_after_early_native_stop_preserves_single_unconsumed_id",
              HF + "test_resume_rejects_nontext_inputs_or_incompatible_effective_settings",
              HF + "test_resume_rejects_wrong_return_and_stale_prefix_or_cache")),
    n("with_sites", "with sites factory(args)", "named site factory, earlier artifacts", "native call under installed handlers",
      "Resolve the deployment factory before the call and pass its declared live operands. Install handlers around just this generate or forward. Unwind on success or exception.",
      dispatch=EXEC + "_native_call / " + DRIVER + "native_sites",
      owner="Deployment host factory and PyTorch forward hooks",
      checks=(CALL + "test_native_id_concatenation_and_scope_exit",
              HF + "test_forward_preserves_gradients_and_full_hf_output_and_exits_sites")),
    n("site_edit", "native_sites(model, handlers)", "physical model, site-to-callback mapping", "temporary hooks",
      "At each reached module call, pass (module, positional args, whole output). None passes it through, a replacement supplies the downstream value. token_boundary sees the full model result before HF selects a token.",
      dispatch=DRIVER + "native_sites", lowering="Python call or compiled with sites",
      status="python", owner="Deployment host edits the module output. Qwen runs the underlying module.",
      effects="Register hooks in scope order, scoped by execution context. Unwind hooks on exception. Returned tensors and modified caches can outlive the scope.",
      failure="Unresolved site raises ValueError. Noncallable handler raises TypeError. Hook and model exceptions propagate.",
      checks=(SITE + "test_all_sites_and_local_edit", SITE + "test_nested_and_overlapping_scopes_on_one_model",
              SITE + "test_cleanup_after_invalid_site_or_handler_or_forward_error", SITE + "test_structured_replacement_carries_selected_cache", LIVE_SITE)),
    n("module_site", "module:<exact named_modules path>", "loaded model, physical module path", "PyTorch module output site",
      "Resolve the complete path on scope entry. Receive the exact named module and its entire output when it runs. Full-attention q_proj can include gate channels and linear-attention in_proj_qkv is packed.",
      dispatch=DRIVER + "_site_modules / native_sites", lowering="Python deployment site mapping",
      status="python", effects="Observe or replace a physical module's output in this context.",
      owner="PyTorch module registry and deployment hook",
      failure="Unknown or stale path raises ValueError before the model call. Functional splits and reshapes have no physical module path.",
      checks=(SITE + "test_named_projections_norms_and_forward_intermediates", SITE + "test_forward_gradients_through_named_projection",
              SITE + "test_stale_or_inexact_paths_and_forward_failure_cleanup", LIVE_SITE)),
    n("available_sites", "available_sites(model, include_named=False)", "loaded Qwen model, optional include_named flag", "tuple of site names",
      "List embeddings, each physical block with its available attention and MLP, final_norm, logits and token_boundary. With include_named append module:<path> for every nonempty named_modules path.",
      dispatch=DRIVER + "available_sites", lowering="Python call", status="python",
      constraints="Loaded Qwen text decoder or conditional generation wrapper containing its language_model.",
      effects="Inspect the loaded hierarchy.", owner="Host module discovery",
      failure="Missing required model attributes can raise AttributeError.",
      checks=(SITE + "test_all_sites_and_local_edit", SITE + "test_named_projections_norms_and_forward_intermediates")),
)

# Direct Python adapters also accept the stock model's positional input and defaults.
adapter = Family("python", "Python call", DRIVER + "_call_with_inputs",
                 "A mapping supplies kwargs, a non-mapping supplies one positional input, None supplies no positional input.",
                 "Leave model state, cache and execution mode under the caller's control.",
                 "PyTorch and the supplied model", "Duplicate keyword arguments raise TypeError. Model exceptions propagate.",
                 "python", ())
NATIVE_ADAPTERS = (
    adapter.op("native_generate", "native_handoff.execute(model, model_inputs, *, generation_config=None, **kwargs)",
               "model, native inputs, optional GenerationConfig, generation kwargs", "exact model.generate return object",
               "Call model.generate once with all supplied values. Preserve generation_config, processor, streamer, cache and result identity.",
               dispatch=DRIVER + "execute", checks=(ADAPTER + "test_exact_arguments_and_return_object",
                                                    ADAPTER + "test_duplicate_operands_and_native_exception")),
    adapter.op("native_forward", "native_handoff.forward(model, model_inputs, **forward_kwargs)",
               "model, native inputs, forward kwargs", "exact model return object",
               "Call the model once through __call__, preserving hooks, gradients and all passed fields. A supplied cache can be updated in place.",
               dispatch=DRIVER + "forward", checks=(ADAPTER + "test_forward_uses_one_native_call_with_all_inputs",
                                                    SITE + "test_forward_gradients_through_named_projection",
                                                    SITE + "test_forward_mutates_supplied_hybrid_cache")),
)


NATIVE_PHASE = "test_operation_contracts.BoundaryTests.test_native_steps_observe_source_order_and_published_artifacts"
native_steps = StageBinding("native", "Original request by identity, falling back to the model input mapping. "
                            "Frame artifacts are the live store of named values, and engine is the RA engine or model.",
                            "Execution owner of the compiled step",
                            "Before and after are observation-only. A handler returns to this compiled step. The "
                            "native resume instruction alone constructs a lineage-checked HF continuation. A "
                            "project instruction calls its separately named deployment function.", (NATIVE_PHASE,))
NATIVE_STAGES = (
    *(native_steps.at(op_id, name, "Observe the reached instruction and store before dispatch (value None). After "
                      "observes the step report with the named exports already bound in the same store. " + result,
                      owner=owner, checks=(NATIVE_PHASE, witness))
      for op_id, name, owner, result, witness in (
          ("native.generate", "native", "Transformers model.generate", "The exported raw output retains identity.",
           "test_handoff_cli.HandoffCliTests.test_observed_native_stages_retain_original_and_returned_objects"),
          ("native.forward", "forward", "PyTorch model.__call__", "An output export retains the native forward result.",
           CALL + "test_forward_kwargs_and_opaque_artifacts_keep_identity"),
          ("native.project_artifact", "project", "Host projection",
           "The effective tokens, native-input mapping or opaque artifact is published according to the instruction kind.",
           CALL + "test_resume_uses_original_request_selected_ids_output_and_cache_by_identity"),
          ("native.resume", "resume", "Host cache/prefix validator",
           "The published mapping carries the producer's checked sequence, cache and extended mask.",
           HF + "test_resume_matches_uninterrupted_hybrid_decode_and_extends_actual_mask"),
          ("compose.generate", "generate", "RA decoder",
           "The RA step publishes its token stream and any captured residuals or attention addresses.",
           HF + "test_interleaved_compiled_cli_with_data_only_masks"))),
)


physical = StageBinding("native_sites", "Actual loaded module, positional inputs and whole native output on the "
                        "current forward. A deployment factory may also bind the original request.",
                        "PyTorch/Qwen executes the module. The deployment owns its hook.",
                        "Return directly to the current forward. None preserves output. A replacement is supplied "
                        "to the downstream native consumer in its expected structure. Scope exit removes the hooks.",
                        (SITE + "test_all_sites_and_local_edit",))
PHYSICAL_SITES = (
    *(physical.at("native.site_edit", name, "The forward hook may observe or replace " + value +
                  ". PyTorch passes the handler return to the next consumer. This interface uses the native "
                  "output convention without an interpreter Projection validator.")
      for name, value in (
          ("embeddings", "the embedding module output"),
          ("block[i]", "the whole output of block i"),
          ("block[i].full_attention", "the whole self-attention return at a full-attention block"),
          ("block[i].linear_attention", "the linear-attention return at a linear-attention block"),
          ("block[i].mlp", "the MLP return at block i"),
          ("final_norm", "the normalized body output"),
          ("logits", "the vocabulary-head output"),
          ("token_boundary", "the complete model return, including its cache on a cached forward"))),
    physical.at("native.module_site", "module:<path>", "The exact named_modules path resolves on scope entry. "
                "Observe or replace the entire module return at each reached call. A packed projection exposes "
                "its packed output. Functional splits and reshapes have no separate module callback.",
                checks=(SITE + "test_named_projections_norms_and_forward_intermediates",
                        SITE + "test_stale_or_inexact_paths_and_forward_failure_cleanup")),
)
