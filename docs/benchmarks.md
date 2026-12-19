# Benchmark programs on frozen Qwen3.5-4B

Compile any name in the table with `ra-compile --policy NAME -o policy.tqc`. Each name resolves to the readable source below. The normal `ra-run` executor returns both the answer and the decisions that produced it. The measurements used post-trained BF16 Qwen3.5-4B at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Some operators read model activations, while others execute host logic such as integer scans or checking published examples. [Policy semantics](policy.md)

For the separate Qwen3.5-4B-Base experiments, see [arithmetic programs versus LoRA](../examples/specialization/README.md) and [generation quality and stopping](specialization.md#when-does-the-answer-end).

## Paired results

| Program | Evaluated inputs | Native | RA | What the program does |
|---|---|---:|---:|---|
| [ruler](../src/residual_assembly/benchmarks/ruler/ruler.ra) | 13 tasks × 100, 64K | 95.7538% | 97.0103% | Read eight retrieved documents on QA, fall back on a QA1 refusal, and repair a verified frequent-word copy. The official metric awards partial credit. |
| [longmemeval](../src/residual_assembly/benchmarks/longmemeval/longmem.ra) | 500 oracle histories | 466 | 468 | Read a source-supported historical measurement or use the native answer. An empty native answer can trigger a checked read from a user turn. |
| [longbench-scoped](../src/residual_assembly/benchmarks/longbench-v2/scoped.ra) | 155 full documents eligible at 48K | 88 | 92 | Combine game totals, named-subject phrase matching and native fallback. Four development gains and one archival loss relative to the previous program. |
| [longbench-qwen-choice](../src/residual_assembly/benchmarks/longbench-v2/qwen-choice.ra) | Same 155 | 88 | 91 | Use two excerpts and Qwen's trained choice head on the passage branch. Preserved archival accuracy. |
| [mmlu-pro](../src/residual_assembly/benchmarks/mmlu-pro/policy.ra) | 70 stratified questions | 52 | 55 | Ground option evidence. On the accounting branch, apply a GDP rule to source-bound events and amounts. |
| [gpqa-diamond](../src/residual_assembly/benchmarks/gpqa-diamond/policy.ra) | 26 stratified questions | 17 | 19 | Combine independent prediction, option matching and a runner-up rule across rotated choices. All 26 outcomes were known during development. |
| [livecodebench-v6](../src/residual_assembly/benchmarks/livecodebench-v6/policy.ra) | 30 original / 24 earlier confirmation / 4 fresh | 13 / 13 / 1 | 15 / 16 / 2 | Retrieve a passage from the reasoning prefix for a code writer and screen eligible edits on publisher examples. Hidden tests score the sealed submission. |

The six strongest programs improved their original panels relative to their previous policies. The disjoint checks found no further improvement over the relevant previous policy or matched control. In particular, the previous coding policy already solved two of the four fresh problems. The newer edit rule triggered on none. The scoped LongBench program and native Qwen each scored 1/2 on the disjoint primary pair and 0/3 on the supplemental questions. The prospective GPQA comparison tied at 10/12. MMLU's separate quantitative and economics comparisons tied at 4/4 and 2/2.

## Seconds, tokens and cost

Each pair below is **native / RA per attempted question**, including failures. Seconds sum timed stages. Tokens count generated tokens including reasoning. Costs use $1.56003 per active H100-hour and $0.53 per timed CPU machine-hour. They exclude provisioning, idle time, judges and hidden-test grading. A ≥ value counts the stages with receipts and omits unmetered work. For coding, ≈ estimates prefix duration from the same question's full native time and excludes downstream edit generation and public-example checks. [Aggregate counts, including input tokens and correct answers](benchmark-resources.json)

| Population | Mean seconds | Mean generated tokens | Estimated USD |
|---|---:|---:|---:|
| RULER | 9.12 / 9.17 | 30.5 / 31.4 | 0.00395 / 0.00397 |
| LongMemEval | 71.16 / ≥70.84 | 2,694 / 2,677 | 0.03083 / ≥0.03066 |
| LongBench scoped | 172.29 / ≥152.02 | 6,468 / 5,711 | 0.07466 / ≥0.06587 |
| MMLU-Pro | 120.67 / ≥120.67 | 4,602 / 4,606 | 0.05229 / ≥0.05229 |
| GPQA Diamond | 242.27 / ≥242.27 | 9,218 / 9,233 | 0.10499 / ≥0.10499 |
| LiveCodeBench original | 487.36 / ≈484.90 | 18,656 / ≥18,548 | 0.21119 / ≈0.21013 |
| LiveCodeBench confirmation | 560.08 / ≈555.93 | 21,453 / ≥21,275 | 0.24270 / ≈0.24091 |
| LiveCodeBench fresh | 753.68 / ≈735.30 | 29,509 / 28,710 | 0.32660 / ≈0.31863 |

For example, RULER delivered 1,241 full-credit native answers and 1,258 full-credit RA answers. Charging failed and partial-credit attempts to the total gives 9.55 versus 9.48 measured seconds per full-credit answer. On LongBench the 11.7% reduction in generated tokens is measurable. The game-reader and write timers are incomplete, so an end-to-end speed comparison remains open.

## Replay and fresh inference

Install the repository root with `python -m pip install .`. The wheel includes the seven programs, their runtime bindings and a portable input for each benchmark. From a checkout:

```sh
ra-compile --policy mmlu-pro -o /tmp/mmlu.tqc
ra-run /tmp/mmlu.tqc --prompt-file src/residual_assembly/benchmarks/mmlu-pro/fixtures/cli-example.json
```

This example returns `B` by replaying supplied model evidence. To inspect a program before running it, use `ra-compile --policy mmlu-pro --inspect`. To modify one, copy the linked source and pass its path to `ra-compile`. The checkout also contains the original live producers, verification scripts and release receipts. In the companion notes, installation of the distribution's `core/` means installing this repository root.

| Suite | Live or historical execution guide | Portable example input |
|---|---|---|
| RULER | [Model reads, copy trace and archived replay](../src/residual_assembly/benchmarks/ruler/README.md) | [Frequent words](../src/residual_assembly/benchmarks/ruler/tests/fwe-closed.json) |
| LongMemEval | [Oracle input, scalar read and judge](../src/residual_assembly/benchmarks/longmemeval/README.md) | [Oracle history](../src/residual_assembly/benchmarks/longmemeval/tests/native.json) |
| LongBench v2 | [Game, passage and native routes](../src/residual_assembly/benchmarks/longbench-v2/README.md) | [Native fallback for both programs](../src/residual_assembly/benchmarks/longbench-v2/tests/bypass.json) |
| MMLU-Pro | [New economics inputs and verified original outputs](../src/residual_assembly/benchmarks/mmlu-pro/README.md) | [Accounting evidence](../src/residual_assembly/benchmarks/mmlu-pro/fixtures/cli-example.json) |
| GPQA Diamond | [Generate the readings for a new physics question](../src/residual_assembly/benchmarks/gpqa-diamond/LIVE.md) | [Option readings](../src/residual_assembly/benchmarks/gpqa-diamond/fixtures/cli-example.json) |
| LiveCodeBench v6 | [Native and RA on a public problem using an isolated publisher-example runner](../src/residual_assembly/benchmarks/livecodebench-v6/LIVE.md) | [Code-selection evidence](../src/residual_assembly/benchmarks/livecodebench-v6/fixtures/cli-example.json) |

Fresh model calls require the checkpoint and the runtime specified by each suite. Historical private grading joins and full corpora remain in the research archive. The measured release archive has SHA-256 `22da735d3b176d2954c72944be031980a1bb6e08122c9ad61645b2395c63fba3`.

Historical receipt verification uses the original deployment artifacts. For legacy MMLU ledgers set `RA_MMLU_ARCHIVE_HOST` to the recorded host label. For LongBench signature verification, pass the original receipt with `verify_release.py --signed-summary FILE`. It contains deployment metadata and is distributed separately. The public fixtures and policy examples run without those artifacts.
