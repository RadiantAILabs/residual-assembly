# RULER 64K

The whole composition runs one native generation for each input. QA1 and QA2 then run the top-eight reader. QA1 retains the native string when the reader emits the historical refusal. FWE runs the posttrained source-copy writer when its host selector binds exactly one legal candidate. The ten other tasks return the native string. Every return preserves UTF-8 answer content, including leading whitespace, Markdown and internal control-token spellings.

## Run

Use the integrated policy core supplied with the distribution. From the standalone distribution root, follow the top-level README and install the local core with `python -m pip install ./core`. In a source checkout the corresponding project is the sibling `residual-assembly-core`. The lane tar contains the RULER portion of that core. All commands below start in this benchmark directory. [Distribution README](../README.md)

```sh
ra-compile ruler.ra -o /tmp/ruler.tqc
ra-run /tmp/ruler.tqc --prompt-file tests/qa-refusal.json
python tests/check_cli.py
```

The first run uses two caller-supplied, synthetic UTF-8 generation streams and needs only the installed core. The returned `value` in JSON escaping is `"  Iris\n"`, SHA-256 `869341401535f78be5a4a548ff4bab9b5fee9076f689f2e636ba1bee45667b53`. The token marker terminates each input stream. The refusal causes the policy to return the native continuation. The CLI also returns an execution trace. The four source/fixture pairs and expected value hashes are in [the CLI receipt](receipts/cli-tests.json).

For live generation, set `QWEN_CHECKPOINT` to the verified, local posttrained checkpoint directory. The native and reader adapters require CUDA, BF16 and the Qwen generation dependencies. The source-copy adapter runs on CPU with eager BF16. The scientific checks ran under Python 3.12 with Torch 2.10.0+cu126, Transformers 5.21.0, Tokenizers 0.23.3, NumPy 2.5.5 and Safetensors 0.8.0. The CPU copy and host replay also need NumPy. The archive verifier uses Ed25519 from `cryptography`.

```sh
ra-run /tmp/ruler.tqc --model "$QWEN_CHECKPOINT" --prompt-file tests/live-row.json
ra-run /tmp/ruler.tqc --model "$QWEN_CHECKPOINT" --prompt-file tests/fwe-live-copy.json
```

The first command requests a native draw and a top-eight draw on a new QA2 question. The second uses an explicit synthetic native draft and runs the physical copy on a new FWE source. The second worked on CPU and produced `"\n1. **plum**\n2. **pear**\n3. **mint**\n"`. CUDA generation was unavailable on the test host. Missing model configuration, incompatible bytes or unavailable hardware raise errors at the requested stage. The core also accepts `QWEN_MODEL` as its default model path.

## Public row and generation observations

The input packet is `{"row": {...}}`. The row requires `task`, unmodified `input` text and `answer_prefix` text. Optional `seed` is an unsigned 32-bit integer. Without it, both generation stages use the first four big-endian SHA-256 bytes of the canonical public row, excluding `samples`. The archive verifier supplies the original seed from the historical ID-derived RNG convention. IDs have no policy input or routing role.

Supported tasks are `niah_single_1`, `niah_single_2`, `niah_single_3`, `niah_multikey_1`, `niah_multikey_2`, `niah_multikey_3`, `niah_multivalue`, `niah_multiquery`, `vt`, `cwe`, `fwe`, `qa_1` and `qa_2`. One row is a complete execution. QA expects the original document headers, answer instruction and question delimiter. FWE expects the literal header and question defined in the frozen census and a space-delimited coded corpus. Invalid source grammar fails explicitly.

The default generation provider uses local Qwen. A caller with a lower-stage observation can supply `samples.native` or `samples.top8` independently. These are generation operands. The runtime accepts two exact schemas.

| Input | Fields and binding |
|---|---|
| Decoded raw generation | `request_sha256`, `raw_generation`, `stop`, `terminal_id`. Hash the complete stage request before adding its `sample` field. The request includes stage, public row digest, seed, selected user text, stripped assistant prefix, two addressed character ranges and document numbers for top-eight, EOS IDs, checkpoint manifest and deployed sampler hash. For EOS, include the terminal marker in the raw stream. For length, supply `null` as terminal ID and the entire raw stream. |
| Generated ID tape | `stage`, `row_sha256`, `prompt_sha256`, `input_ids_sha256`, `seed`, `ranges`, `token_ids`. Use the verified tokenizer and current generation request. Hash the rendered UTF-8 prompt and canonical encoded IDs. Supply half-open attended token ranges for top-eight, or an empty list for native. EOS and the 512-token cap are checked before decoding. |

Canonical JSON uses sorted keys, compact separators, ASCII escapes and finite numbers. SHA-256 hashes bytes. The raw form trusts the named caller-supplied generation. A request digest checks attachment, while authentication of its producer is the caller's responsibility. The public fixtures use hand-authored protocol inputs. The full archive harness independently authenticates original sources and uses generated IDs and head observations exclusively.

For external producers, `requests.native_request(row)` and `requests.reader_request(row)` build stage operands. The latter returns `None` for tasks outside QA. `adapters.encode_request(tok, request)` returns the rendered prompt, input IDs and attended token ranges. `adapters.using_provider(provider)` scopes a Python provider to a single context. Its `tokenizer` is the pinned fast tokenizer, `tokens(request, prompt, ids, ranges)` returns generated integer IDs, `observe_copy(ticket, spec)` returns the physical observation structure and `disk_row(token)` returns the BF16 checkpoint embedding row digest. These modules live under `residual_assembly.policies._ruler`. The release scorer and expected portfolio stay outside this interface.

## Executable source and operators

`ruler.ra` declares `target qwen.policy`, `policy ruler` and a single JSON row. Its SSA guards precede the conditional Qwen call. Subordinate programs run the native baseline, the QA composition and the FWE composition separately. The packaged physical source `residual_assembly/policies/_ruler/posttrained-copy.tq` is read, expanded and validated by the writer at load time against its explicit posttrained target. It uses the historical occurrence machine already in core.

| Registered port | Inputs → result | Operation |
|---|---|---|
| `native_request`, `reader_request` | json → json | Prepare a generation operand from public fields. The reader ranks and reformats documents. |
| `sample_completion` | json → text | Run or consume the specified single generation stage. |
| `uses_reader`, `is_qa_two` | json → bool | Inspect the public task name. |
| `singleton_ticket` | json, text → json | Census the original FWE input and the native draft. Return the host operands or null. |
| `has_ticket` | json → bool | Check the presence of a singleton. |
| `either`, `both` | bool, bool → bool | Combine the guard operands. |
| `qwen_read` | json → json | Execute the selected reader or physical copy request. Each produces an observation. |
| `observed_text`, `copy_verified` | json → text, json → bool respectively | Access emitted text and the verified physical endpoint. |
| `literal_refusal` | text → bool | Apply the historical case-insensitive full match after stripping the comparison string. |
| `splice_word` | json, text, json, text → text | Recheck the draft interval and the original source bytes, then splice the emitted interior. |

**Native and top-eight.** The deployed runner seeds a final assistant message with `answer_prefix.strip()` and continues it with thinking disabled. Tokenization adds no special tokens. Sampling uses SDPA on CUDA, 1,024-token prefill chunks, temperature 0.7, top-k 20, top-p 0.8, presence penalty 1.5 and at most 512 new tokens. Generation uses posttrained Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The historical worker included model EOS 248044 and tokenizer EOS 248046. One earlier two-row native shard stopped only at 248044. The verifier identifies its deployed revision by shard hash. The optional `native_decoder` field accepts `both_eos` (default) or `model_eos`. Both live and replay modes implement this difference.

The native stage uses the whole public input. The reader uses the actual archived worker's lexical score, title bonus, second-hop title match and stable original document order for ties. It takes at most eight documents and rebuilds the chat prompt with the original document numbers. The first two selected passages receive a fourfold pre-normalization attention multiplier at block 27 for the first cached decision. The worker constructs the bias in float32 and casts it to the hidden dtype. The remaining decoding steps use the ordinary model. QA1 matches either form of the frozen refusal expression against the full stripped reader continuation. No semantic classifier, answer cleanup or additional eligibility condition participates.

**FWE host.** A strict numbered list must name three distinct lowercase terms. The census skips literal `...` placeholders, counts whole words in the framed corpus, and requires exactly one absent draft word. The draft and candidates have at most eight letters. A candidate needs at least 1% support, a shared deletion signature and a name outside the native list. More than two coarse candidates closes the gate. Candidates come in lexical order. Exact insertion, deletion, substitution or adjacent transposition leaves the legal set. Exactly one legal candidate opens the writer. Its one-based ordinal is its index on the full coarse table plus two, including the draft record. A second legal candidate retains native, independent of relative support.

**FWE Qwen.** The compiled predecessor lookup binds the host ordinal on the staged token board. The host verifies whole-source, table and token intervals. The physical decoder reads staged embeddings, writes the selected piece to the final residual before RMSNorm and takes the unrestricted tied-head winner. LF closes the run. Replay verifies cache feedback, checkpoint embedding row hashes, the norm-to-head handoff, vocabulary width, unique finite maxima, exact piece IDs, LF and emitted bytes. Only the selected native word interval can change. The archive receipt commit is `a1cf23fd6102d4c156be4274e50088ca1eba1d9c6b5a2ac0b39f38c86261a1b7`. The source spelling and ordinal are host work. The physical operation spells the selected word.

## Reproduce the archive and tests

Set `BENCH` to the pilot benchmark directory, `FWE_LIVE` to the posttrained FWE receipt directory, and `QWEN_TOKENIZER` to the verified tokenizer/config directory. These roots may be relocated independently. The tokenizer directory needs the original revision marker, configs, template, vocab, merges and tokenizer JSON. Archive replay uses nine pinned embedding row digests (eight distinct board tokens and LF) and requires no model shards. The archive and grading inputs are externally supplied.

```sh
python archive_parity.py --bench "$BENCH" --tokenizer "$QWEN_TOKENIZER" \
  --copy-receipt "$FWE_LIVE/original.signed.json" --expected "$FWE_LIVE/suite-1300.jsonl.gz"
python score.py --expected "$FWE_LIVE/suite-1300.jsonl.gz" \
  --reference-root "$BENCH/incoming/ruler-gym-64k/data"
python -m unittest discover -s tests -p test_ruler.py -v
python tests/check_tokens.py --tokenizer "$QWEN_TOKENIZER"
python tests/check_copy.py --model "$QWEN_CHECKPOINT"
```

The harness verifies 76 input shards, renders and encodes every native and QA reader prompt, checks the selected documents and attended ranges, and decodes the 1,500 generated streams. For the one open FWE gate it authenticates the signed receipt and recomputes all five unrestricted maxima from its BF16 projections. The expected suite opens after all executions. The comparison checks every UTF-8 byte string directly, verifies the historical byte length and digest, and compares the executed route. The separate scorer checks the public row/key binding, cuts at the first `<|im_end|>`, strips and lowercases for grading, then counts any reference substring for QA or the fraction present for other tasks. Its credits are exact fractions.

The deployed source hashes cover all 53 native requests and all ten top-eight requests. The source map includes the common code bundle, selector, worker, physical program, compiler and tested core files. All raw data, historical model outputs, reference answers, checkpoint shards and full vocabulary projections remain external. [Source pins](source-pins.json) · [Archive re-execution](receipts/archive-parity.json) · [Independent grading](receipts/archive-grade.json) · [Synthetic physical result](receipts/synthetic-copy.json)

Verify the test summary from this directory with the following command. The public key belongs to this packaging run. The historical copy receipt has a distinct pinned producer key.

```sh
openssl pkeyutl -verify -pubin -inkey receipts/packager.pub.pem -rawin \
  -in receipts/test-summary.json -sigfile receipts/test-summary.sig
```
