# GPQA delivery verification

| Cohort | Native | Option-blind and order guard | Common runner-up stack | Verified output |
|---|---:|---:|---:|---|
| Original development | 17/26 | 18/26 | **19/26** | All 26 decision letters in order and all four archived arm vectors |
| Disjoint benign physics transfer | 10/12 | 10/12 | **10/12** | All 12 prior/rank UTF-8 output hashes and the ordered pregrade seal |
| Earlier disjoint benign physics study | 3/3 | **3/3** | Unmeasured | All three full native/prior output hashes |

The two development repairs occurred on different rows, with zero harms. The guard changed row 25 from A to D. The rank stage changed row 24 from D to B. Of the 26 rows, 25 supplied all three rotations and one had a recorded schema abstention. Four panels put the post-guard incumbent first on every rotation. Only row 24 also had a common second. A standalone native-relative ranking scores 18/26. [Compiled replay and paired counts](replay.json)

On the twelve, zero rank proposals fired. Row 7 retained its native bytes because its rotations put C first, with A/D/D second. Row 9's two writers emitted C and A although the match score preferred C. Each writer has its own measured call. On the three, the earlier study compared native, strongest prior and a different physics treatment. Its archived 3/3 establishes the native/prior result for this release. No rotations were imputed. [Twelve-row grade evidence](physics12.grades.json) · [Three-row grade evidence](physics3.grades.json)

## Exposure and score basis

The original 26 were development records. All 26 outcomes were visible; the Dec 9 native-relative audit used gold during development. The exact strongest-relative 19/26 stack was measured retrospectively on Dec 11. Its paired +1 over 18/26 is a development result. The disjoint 12 were measured with the frozen rotation rule and independently graded after the candidate seal. That transfer retained both earlier errors. All 41 record IDs are distinct.

A custody-side check first reproduced the original ordered decisions and correctness commitments using the scored native/guard outputs and the dated certificate for a new rank letter. Every repeated-top native error in that audit had the correct letter second in all three views. Individual grades remain in external custody. The public verifier recomputes every decision from the ungraded readings, compares the ordered output vector against the commitment for the originally graded run, and reports its pinned aggregate. For the twelve this commitment includes each full output hash. For the three the native/prior byte-hash vector is committed separately. Recomputing individual correctness would require the custodian's grades. [Original scoring source slice](../upstream/custody/original26.py.txt) · [Development aggregate](development26.grades.json)

| Receipt | SHA-256 |
|---|---|
| Production compiled policy | `b65c89168f3f61a66d54578c2aee3070519a88c9c1ef6815ba4ceba6f86b9187` |
| Production policy source | `d003a7ee638febc0385b12db4fc475ff32d0fba91969b940d858271ec8bdfdeb` |
| Original decision vector | `729cca1af5210eb7941697b5d6c25f5258d1b91f6ec7c365c0f6b1cc376af9e6` |
| Original correctness vector | `14fb87827b5f5bc5a3faad63c4ec114f97d3b729fe0f358c48e1ec377488956d` |
| Physics12 ordered pregrade decision vector | `58f6d7293392d4e70a2977df53b924e3a91b4dbf7b9f689457609de5609ef5da` |
| Physics12 external candidate seal | `9997884f231cd92f97f5e9453ad8f4e3fd2de9c60ba85551e579ca3945938281` |
| Physics12 external independent grade | `0574226f94186e31ef0a03dac78a55c6cf3d3710847305e16a3813a94ff1ce33` |
| Machine-readable compiled replay report | `fca8f07af6f3ee8e7b5b60c27aec06b72894ac933ec866beb6fc21fcaafbe457` |

The compiled file encodes the stage graph and port types. `production.sha256` additionally identifies the Python binding, its helpers and the source. From the handoff root run `sha256sum -c package/production.sha256`. The historical identifiers and byte ranges of the individual producer/decision sources are in the source ledger. [Production hashes](../production.sha256) · [Installed module hashes](shared-core.json) · [Legacy sources](../upstream/SOURCES.json)

## Execution and custody checks

* Built and installed the shared core plus the delivered bindings from an offline wheel. From an unrelated directory, the ordinary installed CLI recompiled both artifacts byte-for-byte. The synthetic example returned `Answer: B` (9 UTF-8 bytes). All 26+12 full-stack and three prior-only CLI runs with full traces matched the verifier. An altered literal-native marker was rejected with exit code 2. Pure-Python and compiled tests exercised abstentions, tied margins, partial and full logit ties, corrupt order, missing rows/views, nonfinite logits, mismatched source bytes and injected outcome fields. Nineteen unit tests passed on both engines. [CLI evidence](cli-audit.json) · [Tests](../test_policy.py)
* The source audit reprojected all 41 native parents, two original four-call guard sets, one embedded four-call physics guard set, and all 111 genuine rotated score views. It compared both per-writer votes with the original bound/ground routines and each available rank decision with the recovered archived rule. All 12 full transfer sources also passed the normal capture adapter. Outside custodians can repeat this read-only check with `python3 verification/check_sources.py --benchmarks "$BENCHMARK_ARCHIVE" --overnight "$OVERNIGHT_ARCHIVE"` from the package directory. Output contains equality counts only. The distributed verifier works without either external archive. [Audit source](check_sources.py) · [Sealed numerical fixture digests](ARCHIVE.sha256)
* Native generation, independent prediction, the two order-specific writer emissions, binary relation logits and final-token rotation scores came from Qwen calls made during the archived studies. The delivered host code parses native markers, verifies grounding and source order, computes the prior, ranks the displayed logits, maps addresses and renders the answer. Independent prediction text and native tokens remain in external custody. SHA-only passthrough verifies the original bytes by address. It cannot reconstruct those bytes. The original26 archive compared single-letter outputs. The twelve-row archive compared full written outputs.
* The new local-checkpoint producer compiles the four archived search programs, takes an explicit sampling seed and uses the pinned tokenizer/weight manifest. Its no-draw compilation, EOS handling and packet routing were tested. No fresh model inference, cloud provisioning or calls occurred in delivery. Fresh device-dependent numerical and sampling parity remains untested. [Producer command and dependencies](../README.md) · [Capture schema](../SCHEMA.md)
## CUDA native stopping check

At 11:01 UTC the installed shared core passed all 19 tests in `GPQA_TEST_CORE=1 python3 -B test_policy.py`. The case `test_native_stopping_conventions_without_a_draw` checked the canonical model-config-only stop, the opt-in model-and-tokenizer stop, and the distinct 32,768th-token chat boundary. The default matches the original and prospective sampler source digest `09bb06729ad804691c9f2634f4f478c36f0fcc5d43200bb2813e4a36eb6c98b2`. Fresh preflight produced zero model calls. No fresh CUDA generation was used in this check.

`python3 -B verify.py --core` reproduced 17/18/19 native/prior/rank on the 26-question development panel, 10/10/10 on the separate 12 and 3/3 native/prior on the separate three. The verifier output SHA-256 was `fca8f07af6f3ee8e7b5b60c27aec06b72894ac933ec866beb6fc21fcaafbe457`. The raw-case `produce.py --check` output SHA-256 was `e04ba69444b6c8a30ef26a4657054b6d4762543eb2214a0c9a8a8fd39f27200a`.
