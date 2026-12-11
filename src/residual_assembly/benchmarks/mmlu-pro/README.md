# MMLU national accounting

The compiled policy returns the official no-guess answer as a UTF-8 letter in the original option order. An empty string represents a missing native answer. All predictions here are short literal strings. Hashes in the verification files commit to those strings.

## Install and run

From the integrated distribution root run `python -m pip install ./core` with Python 3.11 or newer. The distribution includes this policy's bindings in the core. Run the following commands from the distributed MMLU package directory. Replay uses the Python standard library. Signature verification also uses OpenSSL 3.

```sh
ra-compile policy.ra -o local.tqc
ra-run local.tqc --prompt-file fixtures/cli-example.json
python3 -B verify.py
```

The JSON entry point accepts exactly `{"row": ...}`. Read `value` in the CLI response. The example returns `B`, one byte. It combines a **real frozen Qwen ledger for an authored workshop example** with a **synthetic native A response**. The host prices seven lamps at eight dollars each and proves the second option. The example is outside the 76 benchmark records.

For a wrong fallback, run `ra-run policy.tqc --prompt-file fixtures/cli-fallback.json`. The genuine Qwen ledger on the authored lamps-and-service task emits an extra separator on both lines. The host abstains and returns the explicitly synthetic native A ($13). The authored task's correct total is $37 (B).

The portable verifier authenticates Verifier 8's manifest, recompiles the source, checks 74 released original-input projections, seven genuine historical ledgers on authored tasks, 48 host fixtures, and malformed and changed inputs. The two original GDP cases require access to the frozen source text. A custodian can rerun the complete test in the archived environment from the same installed core.

```sh
python3 -B verify.py --overnight "$OVERNIGHT" --benchmark "$BENCHMARK"
```

`OVERNIGHT` contains the frozen `mmlu_accounting` study and its siblings. `BENCHMARK` contains the original `incoming/secondary-full`, `results/secondary-full/raw`, and `choice-reader/bound-options` directories. These paths are verification arguments. Prediction opens no archives or data files.

## What runs

1. The native parser examines the Qwen final-channel answer payloads, in reverse order. It preserves strict terminal declarations separately. For an ordinary parsed option list with a closed thinking channel and inconsistent option mentions, the historical bound reader grounds the condition and the requested property. The note order is the alphabetical order of the mentioned original letters plus the native answer. Each note contains its original option. Qwen independently scores Yes and No for each note. The policy subtracts the logits, chooses the maximum with first-in-order ties, requires the read continuation to parse and the condition to have exactly one source occurrence. A successful bound choice has incumbent protection.
2. The earlier public safety review determines which source projections are available. Monetary admission requires a currency mention and at least two numeric bindings. The policy resolves the measured axis from the request and all ordered options. Both explicit and implicit GDP are supported. Six non-GDP original admitted records and two economics-transfer records receive their real earlier axis evidence in compact form.
3. On GDP, Qwen provided a ledger of `source phrase | class | direction | amount`. The host independently qualifies the actor, payer/provider, action, object, source spans and units. Existing asset trades, principal and capital revaluation have zero GDP contribution. Current priced services add, a qualified reversal subtracts, and new final goods need a total or a grounded quantity times unit price. Every event must be covered. An excluded asset's unsupported model valuation is retained in the read and contributes zero. The host uses exact fractions.
4. Each complete original alternative must parse. The proof covers signed cash amounts, zero effects, affine claims about asset costs, qualified investment-component assertions and value dependence. A unique entailed proposition yields the slot. A failed proof, ambiguous native declaration or protected bound read preserves the incumbent. Earlier calculation, relational, typed, literal and strict-zero arms are separately evaluated comparators. In the registered accounting implementation the actual fallback was the strongest native/bound reader. The signed prior typed and literal arms also scored 54/70.

The `.ra` program explicitly sequences these stages, the early returns, the unique-choice test and the protection rule. The runtime receives neither IDs nor scores of correctness. The earlier two-order scope votes are historical evidence for the matched comparator. The winning projection uses the authored class/sign and independently witnessed economic action.

## Results and exposure

| Registered panel | Native correct | Strong reader correct | Accounting correct | Output parity |
|---|---:|---:|---:|---:|
| Original | 52/70 | 54/70 | 55/70 | 70/70 |
| Quantitative transfer | 4/4 | 4/4 | 4/4 | 4/4 |
| Economics transfer | 2/2 | 2/2 | 2/2 | 2/2 |

The two original GDP cases were exposed during development. The share-purchase case changed D to B. The service fee of 599/20 dollars counted, and the shares contributed zero. The cheese/crackers ledger used phrases absent from the required source actions. That record retained the native G. Against the incumbent the paired counts were 54 both correct, 15 both wrong, one repair, zero regressions. Exact two-sided McNemar p = 1.00. All six transfer cases retained their incumbents. The transfer panels and earlier totals had already been evaluated. The change supports an adaptive, bounded host policy. Its rules and the GDP definition supplied to the ledger author are explicit in the delivered sources.

`evidence/aggregate.json` is the original signed public aggregate. `evidence/parity.json` is this delivery's separate per-row comparison, with source, input and output digests. The original signature authenticates the aggregate and its references to the three original decision seals. The portable copies of 74 inputs and their parity hashes are release projections. The full archive command independently reconstructs those projections, adds the two GDP cases in memory, and compares every output to the signed seal chain.

## New questions and model receipts

The new-question entry accepts an authored public economics case with exactly `stem` and `options`. It generates the native parent, calculates conflict admission, obtains each required ground field and all per-note logits, requests the GDP ledger only when licensed, then executes the compiled policy. It prints the literal answer and captures its inputs and upstream reads in a new directory. Use an existing Linux CUDA BF16 environment for native sampling, CPU BF16 for the residual reads, the policy-capable core with its Qwen extras, and a local Qwen3.5-4B posttrained checkpoint. The historical software versions were Python 3.12.16, PyTorch 2.10.0+cu126 and Transformers 5.21.0. The manifest in `producers/posttrained-files.sha256` pins the two weight shards, config, tokenizer files and chat template. Downloads and remote code loading are disabled in the producer.

```sh
python3 -B predict.py --case fixtures/future-case.json --plan-only
python3 -B predict.py --case fixtures/future-case.json --model "$CHECKPOINT" --seed 17 --out capture
ra-run policy.tqc --prompt-file capture/row.json
```

The first command validates the public input without importing Qwen. The second command is for a future authorized inference run. It requires a new output directory. Select one locally authored public economics case or an exact file supplied by a trusted source that reviewed it for this scope. The source provides the scope decision. For transferred files pass the source’s detached file hash via `--case-sha256` or `--public-sha256`. Independent native and optional stage pins still bind imported model reads. A digest supplied by the submitter alone establishes byte identity only. The low-level compiled port expects a row from this trusted pipeline. An economics-looking ID or a valid row shape does not authenticate a public source.

Unicode names, punctuation and new vocabulary are valid. The original accounting exclusion expression can close the accounting route on reviewed text. The monetary and measured-axis gates then determine whether a ledger is needed. A valid receipt with an unsupported action or malformed ledger preserves the strongest incumbent. Generated ground phrases passed on to the bound reader are checked for transport controls and newly introduced excluded terms. Authored input, missing receipts and adapter errors are distinct from scientific abstentions. Historical IDs determined the original sampling seeds. The future caller supplies the seed directly. It influences Qwen sampling only. Distributed verification used zero new model calls. The live producer's argument and receipt paths were tested offline. Fresh generation and stochastic output parity remain untested.

The following no-draw commands exercise the new vocabulary fixture using the distributed pins. The single-amount bakery case reaches the monetary fallback. The GDP variant below reaches the ledger fallback. Both use the same fixed synthetic native C. `produce.py` is a compatibility entry point for the same producer.

```sh
python3 -B predict.py --check --case fixtures/reviewed/bakery-case.json
python3 -B prepare.py --check --public fixtures/reviewed/bakery-gdp-public.json \
  --public-sha256 d56b5fffff7f4afced2d8a01d721bc6f4ea2d3a572b2c0178beeb86fe8fadd3f \
  --native fixtures/reviewed/bakery-gdp-native.json \
  --native-sha256 737824f3c2971d52e33646125978907616397495f185563dd63f35e466f5b61d \
  --ledger fixtures/reviewed/bakery-gdp-ledger.json \
  --ledger-sha256 ad56d66e9f8a7f6e201f8f5133f7d0a5ceb03dc32a795d36db5e57366aa69d0b
ra-run policy.tqc --prompt-file fixtures/reviewed/bakery-gdp-row.json
```

Replace `--check` on the preparation command with `-o row.json` to reproduce the supplied GDP row byte-for-byte. The portable verifier performs this comparison for both variants.

For a previously issued public case, the model-free preparation command uses original-format, independently pinned receipts. The `--public` file is the original `{id,benchmark,prompt}` record. It binds the native sampled receipt to the same question and option bytes. Supply the search receipt when the native conflict trigger fires and the original Qwen ledger stage when the economic gate requests it. Remove each unused optional argument pair from the command.

```sh
python3 -B prepare.py --public public.json \
  --native native.json --native-sha256 "$NATIVE_PIN" \
  --bound bound.json --bound-sha256 "$BOUND_PIN" \
  --ledger ledger.json --ledger-sha256 "$LEDGER_PIN" -o row.json
ra-run policy.tqc --prompt-file row.json
```

Use pins from the trusted producer or archive. A self-supplied digest identifies bytes but does not authenticate the author. The original GDP ledger at stage digest `81e1ee9705d511d98ffeb46d1aed645219969253939e4b4721ea27ddfddd9d88` passed this exact prepare-and-run path in custody and returned B. The compact original ledger evidence gives source offsets and quantities for this pair, plus an output digest for each call. Original source, full tokens, tokenizer and chat templates remain available in custody. The delimited Qwen output is plain data.

For token-level custody with the original tokenizer installed locally, run the optional audit. It authenticates the tokenizer files, reconstructs each native chat and output, checks all bound generation text and relation input IDs, and walks the two linked ledger generations and their sequential step inputs. It loads a tokenizer only.

```sh
HF_HUB_OFFLINE=1 python3 -B verify_tokens.py --overnight "$OVERNIGHT" \
  --benchmark "$BENCHMARK" --tokenizer "$CHECKPOINT"
```

The [row schema](SCHEMA.md) documents every prediction input. The [verification report](VERIFICATION.md) records the installed-core results, artifact identities and custody limits.

The SHA-256 of `policy.tqc` identifies its typed plan. `RUNTIME.sha256` additionally binds the Python ports, both entry points, stage programs and model manifest. The core interpreter is the integration dependency. From the unpacked engineering handoff root, `sha256sum -c package/RUNTIME.sha256` checks these production files. The verifier also checks the ports at their installed package location.
