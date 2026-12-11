# LiveCodeBench residual-assembly policy

From the distribution ZIP root install the shared core with `python -m pip install ./core`. Then run the following commands from this benchmark package.

```sh
python3 -B verify.py
python3 -B test_policy.py
ra-compile policy.ra -o /tmp/livecode.tqc
ra-run /tmp/livecode.tqc --prompt-file fixtures/cli-example.json
```

The policy source and compiled `livecode.tqc` are shipped together. The verifier loads that artifact, verifies it against the source and executes the installed normal runtime for each row. The CLI response's `value` contains the text. The tiny literal example returns the 134 UTF-8 bytes checked in `fixtures/cli-expected.json`. Its index task, native parent and fence are illustrative. Its constrained scores and isolated publisher results come from the archived synthetic trial. The separate literal-empty example returns `""`.

The normal JSON entry point accepts exactly `{"row": ...}`. Each line in `fixtures/archive.jsonl` is a complete single-row input. To reproduce the winning archival correction:

```sh
sed -n '7p' fixtures/archive.jsonl > /tmp/livecode-row.json
ra-run livecode.tqc --prompt-file /tmp/livecode-row.json
```

Archive mode returns the string `sha256:<64 lower-case hex digits>` identifying the entire original UTF-8 submission, including whitespace and fences. Literal mode returns the entire submission as text, including an empty string for a native generation with no final channel. The parser for public Python examples extracts the last pair of fence lines using the original judge convention. Empty extraction preserves the original raw output when no edit qualifies. This is a Python generation and public-edit study of AtCoder stdin and LeetCode functional tasks. The package has no C++ compilation, execution or C++ repair path. A C++-tagged fence does not establish Python validity.

## Observed results

| Cohort | Native | Historical head/tail | Matched head/tail | Middle | Targeted composition | Output hash parity |
|---|---:|---:|---:|---:|---:|---:|
| Original 30 | 13 | 14 | 14 | 14 | 15 | 30/30 |
| Earlier confirmation 24 | 13 | 15 | 15 | 16 | 16 | 24/24 |
| Later four | 1 | 2 | 2 | 2 | 2 | 4/4 |

The first two cohorts had prior development and grading exposure. A known publisher failure motivated the menu. The prespecification for the union preceded the coordinator's stated reading of the component verdicts. Independent observation came after those verdicts were on disk. The later four had a prior middle evaluation and a subsequent menu transfer. Three nonempty sources produced two publisher passes and one mismatch. The fourth had an empty extraction and no earlier qualified alternate. No corrective menu opened. The later four are a separate denominator. Official correctness totals come from the archived owners. Local verification compares independently selected raw-output hashes and does no grading.

## Decision stages

1. The frozen Qwen3.5-4B native sampler generated through EOS or 32,768 decisions. A length-30,720 prefix with no closing-thought or EOS marker triggers a handoff. The historical writer receives the run-clipped head 384 and tail 1,408, three opener IDs and up to 2,045 greedy tokens. A closed prefix returns the complete native prediction. Four archival format-closed stalled rows retained the historical handoff. The archive's numerical-sample or explicit-structure screen applied before the new middle read. The later enrolled protocol applied the prefix guard directly.
2. For 16 archived and three later stalled middle reads, the host constructs the admissible 512-ID windows between retained ends at stride 256, including the last legal start. The tokenizer checks draft length, tensor ranges and unchanged surrounding IDs. The last token of the 17-ID cue reads block 27 attention mass over each window, with all keys in the softmax denominator. The host takes highest mass, then earliest start. It joins the resulting input tensor SHA to the actual writer request. Both matched writers use one block-27 ×4 intervention over prompt and draft at the first decision. Each arm charges 30,720 + 17 + 1 + 3 + 2,027 decisions. An empty candidate list uses the matched head/tail writer.
3. On a publisher mismatch, the inverse AST transform can nominate a single stable permutation inversion. The addressed Qwen A/B read uses two producer/consumer pairs at layers 15 and 23 with +6 bias. The edit requires a strictly higher B logit and a valid, complete public pass. The one real read scored 17.25 versus 16.5 and kept the source even though its inverse passed the two examples.
4. A nonempty middle extraction has source priority. An empty extraction permits an earlier addressed-repair, then zero-bias-retry return when the historical extraction had a syntax failure and the actual alternate had a parse-valid, reached IndexError. The host enumerates (0, −1, +1) offsets on one or two bare index operands of a single comparison at the authenticated failing line. Two real alternate writer receipts produced the same base bytes. Every fixed menu candidate is bound to its own full ordered publisher return. The policy sorts the genuine constrained Qwen logits with ascending-digit ties and takes the highest ranked full pass. Label zero, an empty menu or no survivor preserves the whole middle submission. The real nine-label menu had one survivor, digit 4, with offsets (−1, −1). The top logit belonged to digit 3, which failed. Fixed enumeration and the matched generic Qwen read yielded the same submission.
5. Both arms read the same middle incumbent. One change takes effect, equal changes agree, and two different changes retain middle. RA exposes source choice, writer fallback, inverse preference, public acceptance, menu ranking and union as separately callable stages.

The deployment consumes genuine upstream observations. It does not start a model or a sandbox. Model parent bytes, raw token IDs, tokenizer files, bulk questions, actual submissions, public input values and private tests stay with their respective custodians. The archive verifies source equality after tokenizer replay and hashes of the real producer bytes. Per-case official outcomes are excluded. The targeted union, matched generic union and host menu control agreed on all 54 archival output addresses. These data establish no unique Qwen contribution to the extra menu pass.


## Producer and verification contracts

For the trusted future-batch schema, exact commands, model manifest and publisher authentication, see [LIVE.md](LIVE.md). The installed runtime reads no verification ledgers. Verifier inputs include individual intermediate and final output references and original aggregate reports. The independent custody reconstruction and CLI results are described in [verification/REPORT.md](verification/REPORT.md).
