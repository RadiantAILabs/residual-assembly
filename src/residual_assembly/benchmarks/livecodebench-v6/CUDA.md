# Original CUDA generation stages

`capture_middle.py` runs the original native sampling loop specialized to LiveCodeBench, the original block-27 rank and matched writer on an existing trusted device. The historical handoff uses the same two-range, first-decision writer with its original cap. Input `public-prompt.json` has only `benchmark` (livecodebench) and `prompt` (the issuer-formatted public prompt). The trusted owner must first review the prompt and whitelist its UTF-8 SHA. Supply the registered 32-bit seed. The historical sampler derived its seed from the first four bytes of the SHA of the publisher identifier. The predictor has no identifier operand.

```sh
python capture_middle.py native --device cuda --model "$CHECKPOINT" --prompt-file public-prompt.json \
  --allowlist reviewed-prompts.sha256 --publisher atcoder --seed "$NATIVE_SEED" --output native-stage
python capture_middle.py writers --device cuda --model "$CHECKPOINT" --prompt-file public-prompt.json \
  --allowlist reviewed-prompts.sha256 --publisher atcoder --native native-stage/native.json \
  --native-allowlist owner-reviewed-native.sha256 --output writer-stages
```

The trusted owner reviews the complete native return before authorizing its content as a writer input. The second allowlist contains complete native receipt-file SHA values. Files stay in private source custody. A non-stalled native produces an empty writer directory. A format-closed stalled native produces only the historical writer. The frozen enrolled-four format uses `--protocol enrolled`. Each emitted record carries the prompt/model identity, dtype, attention implementation, device and stage-specific operands. The native record also carries its seed. The default uses CUDA BF16 SDPA with a CUDA generator, archived EOS union, 1,024-token prefill chunks and greedy writer streams. CPU is available as a different hardware execution. Reproducing historical samples on CPU is unverified. No capture command was run against a model in this delivery.

This entry covers fresh native, historical, ranking and matched writer capture. The inverse/menu CPU read kernels are in `upstream/inverse_logits.py` and `upstream/menu_logits.py`. Publisher execution, authorization, optional earlier alternate production, and assembly/signing of new stage observations are external trusted producer duties. The package itself has no single-step raw-prompt-to-corrected-answer command.
