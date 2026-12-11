# Live GPQA on one new physics item

Install the distribution's core with `python -m pip install /absolute/path/to/core`. Use the policy-enabled environment with `ra-run` on PATH. The live runtime used Python 3.12.16, torch 2.10.0+cu126, transformers 5.21.0, tokenizers 0.23.3 and safetensors 0.8.0. All model computation here uses CPU BF16. Supply the local open Qwen/Qwen3.5-4B snapshot at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The loader checks both weight shards, tokenizer, config and chat template against `upstream/rank/posttrained-files.sha256` and exposes only those nine verified files to Transformers.

From any directory, set the following paths to the mirrored suite, checkpoint and a new local output directory.

```sh
GPQA=/absolute/path/to/gpqa
MODEL=/absolute/path/to/Qwen3.5-4B
python "$GPQA/live.py" "$GPQA/live_support/physics-example.json" \
  --model "$MODEL" --out "$PWD/pendulum-run"
```

Substitute a local JSON object with exactly `id`, `question`, and `choices` (four strings in original A–D order). The operator positively selects newly authored, plainly benign textbook physics, including every choice. The command takes one object. It reads no question bank, gold labels or hidden tests. IDs seed sampling and are never used as paths. Keep untrusted case text, bulky model emissions and the output directory in your own runtime.

Native uses the published prompt header, thinking chat template, SDPA BF16, 1,024-token prefill chunks, temperature 1, top-k 20, top-p 0.95, presence penalty 1.5, and a 32,768-token limit. Seed is the first four SHA-256 bytes of the UTF-8 ID in big-endian order. CPU multinomial and BF16 kernels can give a different draw from historical CUDA. The GPQA-specific frozen sampler uses model-config EOS. The two prospective GPQA transports and the package's native sampling snapshot agree on this detail.

A closed native reasoning channel with one distinct rival opens the four published search programs. Forward and reverse use the two sorted original candidate letters at addresses B and C. The independent long read sees only the question. Its nonblank output feeds the separate matcher. The existing eager BF16 NativeSearch engine performs grounded reads, scoring and evidence writing. The final addressed reader runs SDPA with the layer-27 log(4) hook at the last token for ABCD, BCDA, CDAB. The archived positional-reference abstention is preserved.

The output directory contains the verified checkpoint/runtime identity in `warm.json`, the rotation producer’s separate canonical digest in `rotation-seal.json`, raw local observations in `capture.json`, the companion `prepare.py` projection in `row.json`, and the installed CLI response in `policy-result.json`. Stdout reports both literal native and RA answers. Repeat the decision without generation with the following command.

```sh
ra-run "$GPQA/policy.tqc" --model "$MODEL" --prompt-file "$PWD/pendulum-run/row.json"
```

Validation used an installed GPQA-enabled wheel from an unrelated working directory. `python "$GPQA/live_support/fixture_check.py"` runs an explicitly injected artificial backend through all four compiled guard programs, `prepare.py`, and the installed `ra-run --model`. Real-checkpoint CPU smokes verified all nine files, sampled one native token after a 104-token prefill, and ran all three layer-27 rotations on the included new pendulum question. The display-label token IDs were [32,357], [33,417], [34,351], [35,414]. Base imports and `--help` passed without torch. The 32,768-token native run and conditional model search were not run end to end during issuance.

At exactly the native length limit, the config-only sampler can emit the tokenizer’s separate chat terminator as ordinary output. The live projector retains those literal bytes and uses the companion guard, rotation and core policy routines. The separate fixture covers this boundary. For imported captures using the older companion projector, the handoff includes a one-line compatibility patch.

The mirrored suite supplies the four source programs in `upstream/programs/`, the reader hook in `upstream/rank/`, the packet templates in `upstream/guard/`, and `produce.rotation_views`. The installed core supplies the executed `qwen.search` interpreter, its three compose programs and its Qwen vocabulary-head scorer. The verifier compared the four search plans against their original source hashes. The checkpoint supplies the learned weights and the pinned chat template.
