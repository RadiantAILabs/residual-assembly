# ![residual assembly](docs/images/residual-assembly.png)

[![RA 0.2.0](https://img.shields.io/badge/RA-0.2.0-6545B8)](docs/graphs.md)
[![Python 3.10 or newer](https://img.shields.io/badge/Python-3.10%2B-3776AB)](#install)
[![Model Qwen3.5-4B-Base](https://img.shields.io/badge/Model-Qwen3.5--4B--Base-0F766E)](docs/qwen35.md)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-465568)](LICENSE)

**Residual Assembly (RA) lets you program Qwen without changing a single byte of its weights.**

## How It Works

With RA, you can **literally program** multi-hop reasoning for Qwen.

Qwen already contains computational building blocks learned during pretraining. RA lets you invoke some of them like functions, pass their results directly to one another through Qwen’s internal activations, and even [rewire how individual neurons combine information](examples/graphs/gate.ra).

**You write the program. The neural network executes it.**

On 320 held-out cases from the [Depots stress and replication tests](#structured-specialization-benchmarks), **Qwen reached 60.3% accuracy with one prompt, 72.5% with LoRA fine-tuning, and 99.4% with RA**. RA took about 2.2 times as long as LoRA in batched CPU evaluation. A follow-up using the same three steps with text between calls also reached **99.4%**.

With RA 0.2.0, the entire three-step workflow fits in [a single program file](examples/graphs/depots.ra). **No adapters required. No fine-tuning required.**

## RA as an Alternative to LoRA

On Qwen3.5-4B-Base, frozen RA scored higher than LoRA on **4 of 7 public tasks** and **all 6 structured panels**. Scores use a 0–100 scale. A dash means no score was recorded for that comparison.

### Public fine-tuning benchmarks

| Benchmark | Baseline | Original prompt | LoRA | Frozen RA | RA − LoRA |
|---|---:|---:|---:|---:|---:|
| LogiQA | 49.62 | 49.62 | 54.07 | **56.37** | 🟢 +2.30 |
| ANLI R3 | — | 56.00 | 53.83 | **56.83** | 🟢 +3.00 |
| SuperGLUE WiC | 62.23 | 62.23 | **62.85** | 62.07 | 🔴 −0.78 |
| GLUE MRPC | 72.06 | 75.18 | 80.37 | **82.41** | 🟢 +2.05 |
| GLUE CoLA | 52.64 | 55.80 | 53.39 | **56.38** | 🟢 +2.99 |
| GLUE RTE | 84.84 | 88.09 | **89.17** | 88.81 | 🔴 −0.36 |
| GLUE SST-2 | 91.74 | 91.74 | **92.32** | 91.63 | 🔴 −0.69 |

These are public validation scores. MRPC averages accuracy and F1, CoLA uses Matthews correlation, and the remaining tasks use accuracy. Differences use unrounded scores.

**Baseline** uses the default answer order. **Original prompt** uses the best order on 96 separate examples. **LoRA** trains a rank-16 adapter on the final MLP using 480 examples per task and the selected order.

For MRPC, RTE, WiC and SST-2, **Frozen RA** reports the highest-scoring program on public validation. The follow-ups improved on the original programs for MRPC, RTE and WiC. The original scored higher on SST-2. Reusing validation scores for this choice makes these comparisons exploratory.

On MRPC, RTE and WiC, RA steers Qwen’s internal state away from a fixed reference example. On the other tasks, RA rotates the answer options and combines the aligned answers. On LogiQA, averaging ordinary answer scores across the same four orders recovered nearly all of the gain.

### Structured specialization benchmarks

Each task gives Qwen four single-digit inputs. The programmer specifies which operations to run. Qwen computes two intermediate values, then RA passes their activations into a third call for the answer.

- **[Ledger](examples/graphs/ledger.ra)** asks for the remaining balance after two inflows and two charges. With a credit of 4, a fee of 7, a deposit of 5 and a refund of 1, Qwen adds the inflows (`4 + 5 = 9`) and the charges (`7 + 1 = 8`), then returns `9 − 8 = 1`.
- **[Depots](examples/graphs/depots.ra)** asks which depot can ship more after subtracting held items from stock. Depot A has 7 items with none held. Depot B has 8 with 5 held. Qwen compares `7 − 0 = 7` with `8 − 5 = 3` and answers **A**. Prompted Qwen and LoRA both chose B.

| Benchmark | Baseline | Prompted | LoRA | Frozen RA | RA − LoRA |
|---|---:|---:|---:|---:|---:|
| Ledger | — | 88.75 | 92.50 | **100** | 🟢 +7.50 |
| Ledger stress | — | 93.75 | 98.13 | **100** | 🟢 +1.87 |
| Ledger replication | — | 96.25 | 98.13 | **100** | 🟢 +1.87 |
| Depots | 0 | 80.63 | 85.00 | **100** | 🟢 +15.00 |
| Depots stress | — | 58.13 | 73.75 | **98.75** | 🟢 +25.00 |
| Depots replication | — | 62.50 | 71.25 | **100** | 🟢 +28.75 |

Each row reports accuracy on 160 distinct held-out inputs. The instruction-only Depots baseline emitted whitespace on every case. Prompted Qwen and LoRA used the same few-shot prompt. Frozen RA used typed digit inputs and three model calls, taking about 2.2 times as long as LoRA on CPU with batches of 16.

We selected the **stress** conditions after the original evaluation. Ledger requires a positive final balance even though one inflow falls short of its paired charge. In Depots, stock counts tie or favor the wrong depot. **Replication** uses fresh inputs under the same conditions with the programs, prompts and adapters held fixed.

Across the two harder Depots panels, Frozen RA answered **318/320** correctly, compared with **232/320** for LoRA and **193/320** for prompted Qwen. RA corrected 86 LoRA errors without losing a correct answer.

**Does passing activations improve accuracy here?** We reran RA alongside a [matched three-call text program](examples/specialization/README.md#three-call-text-control) on a Tesla T4 in FP16. Both answered **318/320** correctly and made identical decisions on every case. Splitting the problem into three calls was enough to reproduce the gain on these panels.

[Check all 960 structured predictions and run the original programs](examples/specialization/README.md) · [Gate rearrangement and structured generation results](docs/specialization.md)

### Efficiency comparison

| Metric | LoRA | Frozen RA |
|---|---:|---:|
| Additional learned parameters per task | 565,248 | 0 |
| Gradient-training examples per task | 480 | 0 |
| Optimizer steps per task | 100 | 0 |
| Adapter storage per task | 2.16 MiB | 0 |
| Fine-tuning time across seven public tasks | 31m 19s | 0 |
| Fine-tuning time across two structured tasks | 36m 34s | 0 |

The CPU times include caching training inputs and fitting the adapters. They exclude prompt and program selection, development work and inference. Frozen RA uses no gradient training. We used labeled development examples to select programs.

## RA vs. Native Qwen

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

## Examples

### Find the word before the second bugle

Ignoring integers, which word comes before the second `bugle` in `anthem motif opera 88 bugle 14 jazz opera harp 43 hymn 76 bugle`? Native Qwen answers `jazz`.

<p align="center">
  <img src="docs/media/second-bugle/native-qwen.gif" alt="Native Qwen generates jazz from the original request" width="640">
</p>

Residual Assembly uses a worked version of the request to locate `hymn`, then reads its two token pieces from the original input. Mixing each piece’s block-0 activation into the output state makes Qwen emit `hymn`. With the same address and the mix set to zero, it emits `jazz` again. [Lookup program](examples/lookup/residual-predecessor-v3.ra)

<p align="center">
  <img src="docs/media/second-bugle/residual-assembly.gif" alt="Residual Assembly selects the word before the second bugle and Qwen emits hymn" width="640">
</p>

### Structured generation

For structured generation, the [live stopping example](examples/structured/README.md) ends each response independently. All 64 SQL responses parsed as single JSON objects after the change. Of those, 50 matched the requested object exactly.

### Play Snake

<p align="center">
  <img src="docs/media/snake/snake-demo-2x.gif" alt="Snake running on a compact Qwen3.5 logic unit, with the input registers, decoded output, and pressed arrow visible beside the board" width="560">
</p>

*Recorded at one move per second and shown at 2× speed.* [Original recording](docs/media/snake/snake-screen-recording.mov)

The Snake program uses `target qwen.grid` and an `on tick:` block. By default, a one-layer Qwen3.5 model executes the hand-programmed Boolean gates. Each tick updates the snake on a 15×17 board. The host displays the decoded registers and places food in an empty cell. Run the server and steer with the arrow keys. [Local game](http://127.0.0.1:8768/) · [Snake RA source](examples/snake/snake.ra) · [Play and replay instructions](examples/snake/README.md)

```sh
python examples/snake/play.py
```

The same Snake program also ran its Boolean logic through one attention head in unmodified Qwen3.5-4B-Base, at about 103 seconds per turn on four CPU threads. [Reproduce the frozen-weight run](examples/snake/README.md#replay-with-pretrained-weights)

## Programming with Residual Assembly

**0.2.0** · [Compare capabilities with 0.1.0](docs/graphs.md) · [Browse the graph examples](examples/graphs)

Write a [three-call depot comparison](examples/graphs/depots.ra) or [recombine parts of a frozen MLP gate](examples/graphs/gate.ra) directly in `.ra`. The compiler checks the connections and exposes them in the plan. The 20 new operations are experimental.

Residual Assembly lets you program how Qwen reads its input and produces each output token. A program can use the target’s default attention head or address a block and head directly. The compiler exposes the resolved bindings in a JSON execution plan. [Language reference](docs/language.md) · [Language versions and changes](CHANGELOG.md)

**Residual Assembly’s two-counter executor is Turing complete** given deterministic Qwen digit operations, growable external storage, and arbitrarily many steps. Frozen Qwen computes the counter updates, zero tests, and branches. The host stores the digits and supplies the clock. [Proof and the 40-case digit check](docs/two-counter-proof.md)

See the [feature reference](docs/features.md), [.ra target bindings](docs/readable-bindings.md), [operation contracts](docs/operation-contracts.md) and [native Qwen handoffs](docs/native-handoffs.md).

## Install

Run the examples from the repository root. For live inference, install the Qwen dependencies and point `QWEN_MODEL` to a local Qwen3.5-4B-Base checkpoint. The live examples were tested on Linux x86-64 with Python 3.12, PyTorch 2.10.0, Transformers 5.21.0, and bfloat16 weights on CPU.

```sh
python -m pip install '.[qwen]'
export QWEN_MODEL=/path/to/Qwen3.5-4B-Base
export OMP_NUM_THREADS=4
```

To compile and inspect plans without loading a model, install the compiler with `python -m pip install .`.

### Run a benchmark example without model weights

Run the MMLU-Pro accounting policy on its portable example from the repository root. The supplied evidence lets you inspect the decision without downloading weights. The returned `value` is `"B"`.

```sh
ra-compile --policy mmlu-pro -o /tmp/mmlu.tqc
ra-run /tmp/mmlu.tqc --prompt-file src/residual_assembly/benchmarks/mmlu-pro/fixtures/cli-example.json
```

### One input, two programs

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

[Stable and experimental operations](docs/operation-stability.md) · [Generation walkthrough](docs/qwen35.md#program-one-output-decision) · [Passing tokens between generations](docs/generation-composition.md#reading-a-token-from-learned-attention) · [Memory, counters and tests](docs/features.md#external-latent-memory) · [Programming challenges](examples/challenges/README.md)

## License

Residual Assembly is licensed under the [Apache License 2.0](LICENSE).
