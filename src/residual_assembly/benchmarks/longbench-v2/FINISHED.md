# LongBench packaging verification

Both programs ran through the supplied policy compiler and runtime. Exact UTF-8 comparisons and Gym grading completed in Azure custody for all 155 historical inputs, including protected row 79. Both ordered baseline stream commitments matched.

| Program | Exact historical outputs | Official correct | Development | Archive | Gate | Exact incumbent carries |
|---|---:|---:|---:|---:|---:|---:|
| Scoped deterministic | 155/155 | 92/155 | 34/55 | 58/100 | 4/6 | 149/149 |
| Unscoped Qwen choice | 155/155 | 91/155 | 32/55 | 59/100 | 3/6 | 149/149 |

Each program made 11 game returns and 138 direct native returns. Both parsed 155/155 under the original official grader. Native alone scored 88/155 and the game/native incumbent scored 89/155. Each execution used 15 bound measure reads and 140 observed decimal emissions. The Qwen comparison additionally consumed six matching unscoped BF16 reads. Both-view geometry matched for 6/6 pairs. All 12 original head witnesses and 72 trained-row dot products verified. Archive replay made zero new model forwards.

## Fresh software checks

| Check | Passed | Skipped |
|---|---:|---:|
| Synthetic compiler, policy and grading tests | 19 | 0 |
| Physical CPU writer and game tests | 4 | 0 |
| Installed-wheel CLI fixture executions | 3 | 0 |
| Historical subordinate compound plans compared with frozen operands and targets | 5 | 0 |
| Supplied core regression suite | 185 | 12 |

The physical tests used the existing pinned posttrained checkpoint on a provisioned CPU. The writer returned option C from ordered logits [16.5, 15.625, 23.875, 15.375]. The compiled game returned B on the offered-player scope. Named-game tests verified the raw native carry on incompatible records and tied totals. The release fixture tests include four novel subject/option permutations, byte-preserving native whitespace, malformed-box grading and explicit missing or mismatched checkpoint failures.

The official scores describe the historical 55 development and 100 archive rows. Fresh tests exercise software behavior. Full-context CUDA native generation was not rerun. Its original checkpoint, template, sampler and raw predictions were checked from independent source receipts. All 155 prior native strings remained under custody. No new paid resource was provisioned.

## Payload

The lane tar contains **57 regular files**. The core overlay has 21 files and the benchmark directory has 36. Published tests use safe synthetic fixtures. The tar excludes original rows, answers, observed head tensors, model weights and private keys.

| SHA-256 subject | Digest |
|---|---|
| Scoped program | `0290e386b6f44017ef7f37097c3031ff3b9874de0d3facc38023f3cd0207187f` |
| Unscoped Qwen program | `f12a4a8ae2b5fb66cd34ea094bdfbe0660f2223a0b32374feff04da5954e4fd6` |
| Source pins and compiled-operand comparison | `98c2b2c924e08b3d162ed68f4eb1fdc364dc6cac74b4f89d56f34ec92c25313d` |
| Full archive parity receipt | `767a09a7f583dbd46a67db3217cbcd18e09aa468d8f6024db92c4621a622fcd0` |
| Fresh CLI receipt | `cc49d49a0ad44c07f9181f03bf90c68ea43968efa1a4b80b7d7f18f1405c423e` |
| Local QA Ed25519 public PEM | `593b9dfa336751fe80e5a42f27c8e4285c94bde54ac1452ee071c1f76c4e068c` |

The signed summary commits the complete SHA-256 inventory. This new QA key records packaging verification. Original historical signatures are verified independently by the archive harness. The outer handoff records the compressed tar hash.

```sh
python verify_release.py --signed-summary /path/to/original-signed-summary.json --key-sha256 593b9dfa336751fe80e5a42f27c8e4285c94bde54ac1452ee071c1f76c4e068c
```
