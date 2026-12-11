# ![residual assembly](docs/images/residual-assembly.png)

Residual Assembly lets you program how Qwen reads its input and produces each output token. A program can use the target’s default attention head or address a block and head directly. The compiler exposes the resolved bindings in a JSON execution plan. [Language reference](docs/language.md)

**Residual Assembly’s two-counter executor is Turing complete** given deterministic Qwen digit operations, growable external storage, and arbitrarily many steps. Frozen Qwen computes the counter updates, zero tests, and branches. The host stores the digits and supplies the clock. [Proof and the 40-case digit check](docs/two-counter-proof.md)

Browse the [feature reference](docs/features.md) for all execution targets, Python operators, memory interfaces, and diagnostics. Use the [.ra target bindings](docs/readable-bindings.md) to write high-level programs over all seven TARDIS dialects. The [TARDIS instruction reference](docs/dialects.md) lists the syntax supported by each dialect.

The stage-cue example uses `qwen.search` to follow a request from performance to arrangement, singer and entrance cue. Run the same program on the winter and summer notes to see whether changing the arrangement changes both the selected note and the generated cue. [Programs, inputs and commands](docs/search.md)

## Find the word before the second bugle

Ignoring integers, which word comes before the second `bugle` in `anthem motif opera 88 bugle 14 jazz opera harp 43 hymn 76 bugle`? Native Qwen answers `jazz`.

<p align="center">
  <img src="docs/media/second-bugle/native-qwen.gif" alt="Native Qwen generates jazz from the original request" width="640">
</p>

Residual Assembly uses a worked version of the request to locate `hymn`, then reads its two token pieces from the original input. Mixing each piece’s block-0 activation into the output state makes Qwen emit `hymn`. With the same address and the mix set to zero, it emits `jazz` again. [Lookup program](examples/lookup/residual-predecessor-v3.ra)

<p align="center">
  <img src="docs/media/second-bugle/residual-assembly.gif" alt="Residual Assembly selects the word before the second bugle and Qwen emits hymn" width="640">
</p>

## Benchmark programs

The seven programs below use the same frozen Qwen3.5-4B checkpoint as native inference. Each row compares the two methods on identical inputs. Scores count correct answers or passing code submissions, except on RULER, whose official score gives partial credit.

| Benchmark and program | Evaluation set | Native Qwen | Residual Assembly |
|---|---|---:|---:|
| RULER | 13 tasks × 100 inputs at 64K context | 95.75% | **97.01%** |
| LongMemEval | 500 oracle histories | 466/500 | **468/500** |
| LongBench v2 · scoped reader | 155 full documents eligible at 48K | 88/155 | **92/155** |
| LongBench v2 · Qwen choice reader | Same 155 documents | 88/155 | **91/155** |
| MMLU-Pro | 70 stratified questions | 52/70 | **55/70** |
| GPQA Diamond | 26 questions with outcomes known during development | 17/26 | **19/26** |
| LiveCodeBench v6 | 58 problems | 27/58 | **33/58** |

To limit compute, we sampled eligible questions for MMLU-Pro, GPQA Diamond and the first 54 LiveCodeBench problems. Sorting public question IDs by hash within each subject or difficulty group gave a reproducible pseudorandom sample, independent of which questions either method solved.

On five separate longer-document questions, the scoped LongBench reader and native Qwen each solved one. On the four fresh coding problems, the previous RA program already achieved the same 2/4. [Evaluation details, transfer checks and resource measurements](docs/benchmarks.md)

After installation, run the MMLU-Pro accounting policy on its portable example from the repository root. The supplied evidence lets you inspect the decision without downloading weights. The returned `value` is `"B"`.

```sh
ra-compile --policy mmlu-pro -o /tmp/mmlu.tqc
ra-run /tmp/mmlu.tqc --prompt-file src/residual_assembly/benchmarks/mmlu-pro/fixtures/cli-example.json
```

## Play Snake

<p align="center">
  <img src="docs/media/snake/snake-demo-2x.gif" alt="Snake running on a compact Qwen3.5 logic unit, with the input registers, decoded output, and pressed arrow visible beside the board" width="560">
</p>

*Recorded at one move per second and shown at 2× speed.* [Original recording](docs/media/snake/snake-screen-recording.mov)

The Snake program uses `target qwen.grid` and an `on tick:` block. By default, a one-layer Qwen3.5 model executes the hand-programmed Boolean gates. Each tick updates the snake on a 15×17 board. The host displays the decoded registers and places food in an empty cell. Run the server and steer with the arrow keys. [Local game](http://127.0.0.1:8768/) · [Snake RA source](examples/snake/snake.ra) · [Play and replay instructions](examples/snake/README.md)

```sh
python examples/snake/play.py
```

The same Snake program also ran its Boolean logic through one attention head in unmodified Qwen3.5-4B-Base, at about 103 seconds per turn on four CPU threads. [Reproduce the frozen-weight run](examples/snake/README.md#replay-with-pretrained-weights)

## Install

Run the examples from the repository root. For live inference, install the Qwen dependencies and point `QWEN_MODEL` to a local Qwen3.5-4B-Base checkpoint. The live examples were tested on Linux x86-64 with Python 3.12, PyTorch 2.10.0, Transformers 5.21.0, and bfloat16 weights on CPU.

```sh
python -m pip install '.[qwen]'
export QWEN_MODEL=/path/to/Qwen3.5-4B-Base
export OMP_NUM_THREADS=4
```

To compile and inspect plans without loading a model, install the compiler with `python -m pip install .`.

## One input, two programs

In all three runs, Qwen3.5-4B-Base receives only the text below, including the newline after `meet`. The input contains no question, instructions, or examples. For the two programmed runs, the runtime loads the `.ra` program separately. The words, read backwards, spell a message. The signed integers sum to a checksum. [Exact input file](examples/mixed-records.txt)

```text
1200 dawn -75 at 0 dock
-1200 north 18 the 75
at -3 meet
```

**Read the message.** `words` selects lowercase ASCII words. `reverse` reverses their order and `join_space` separates them with spaces. Both occurrences of `at` survive the filter.

```text
target qwen.records
emit input.words.reverse.join_space as characters
```

**Compute the checksum.** `integers` selects decimal records, including negative values and zero.

```text
target qwen.records
emit input.integers.sum as decimal
```

| Run | Emitted text before the first newline |
|---|---|
| Native Qwen (greedy continuation) | `-1200 north 18 the 75` |
| [Reverse the words](examples/reverse-records.ra) | `meet at the north dock at dawn` |
| [Sum the integers](examples/sum-records.ra) | `15` |

```sh
ra-compile examples/reverse-records.ra -o reverse-records.tqc
ra-run reverse-records.tqc --model "$QWEN_MODEL" --prompt-file examples/mixed-records.txt
```

```sh
ra-compile examples/sum-records.ra -o sum-records.tqc
ra-run sum-records.tqc --model "$QWEN_MODEL" --prompt-file examples/mixed-records.txt
```

For these two programs, the record backend implements selection, reversal, and arithmetic. It writes each resulting character’s token embedding into Qwen’s final residual. The decoder takes the full-vocabulary argmax. [Record backend](src/residual_assembly/backends/qwen35/record_runtime.py)

[Generation walkthrough](docs/qwen35.md#program-one-output-decision) · [Passing tokens between generations](docs/generation-composition.md#reading-a-token-from-learned-attention) · [Memory, counters and tests](docs/features.md#external-latent-memory) · [Programming challenges](examples/challenges/README.md)

## License

Residual Assembly is licensed under the [Apache License 2.0](LICENSE).
