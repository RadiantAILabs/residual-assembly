# Residual Assembly language changelog

The RA language version identifies the source language and its stable operation contracts. Check the version of the tools on your path with `ra-compile --language-version` or `ra-run --language-version`. To reproduce a program, pin the corresponding Git tag and record the checkpoint and execution settings used for that run.

Language revisions use `MAJOR.MINOR.PATCH`. An incompatible change to a stable contract increments the major version. A compatible addition or admission increments the minor version. A compatible correction increments the patch version. Record the affected source form, observable behavior and any migration here. Each release uses the tag `ra-language-v<version>`.

The Python distribution has its own version (currently `0.2.0`). Each compiled `.tqc` carries its target's plan-format identifier. Existing plans continue to use their original formats. The CLI reports the language supported by the installed tool; it cannot identify which compiler originally produced an older plan.

## 0.2.0 · 2026-12-19

This release brings the frozen specialization experiments into the language. The [capability catalog](docs/graphs.md) compares the 360 contracts in 0.1.0 with 380 in 0.2.0.

- Start a `qwen.compose` graph with typed `input` declarations. Bind intermediate results with `let` and select the final result with `emit`.
- The 20 experimental `graph.*` contracts cover arithmetic composition, gate recombination, state transformations, label selection, bounded generation and guarded returns.
- The new `ra.composition/4` plan records types, ordering and operand bindings. Existing sources and plans require no migration. Earlier runtimes cannot execute graph plans.
- The Python distribution moves from `0.1.0a3` to `0.2.0`. No stable contract changes.

## 0.1.0 · 2026-12-13

First explicitly versioned language baseline. The catalog records `stable_since: "0.1.0"` for the three admitted contracts on Qwen3.5-4B-Base.

| Operation | Contract adopted in this revision |
|---|---|
| `literal.return_lf` | At the first exhausted source decision, propose the checkpoint's LF embedding once and decode greedily. On a nonterminal miss, release on later decisions. [Example](examples/literal/mixed-reversal-return.ra) |
| `literal.retry_fitted` | Compare the primary winner with the addressed input token. On a mismatch, rerun that decision once with the fitted writer from the original prefix and cache. Commit one token. [Example](examples/literal/pair-swap-retry.ra) |
| `search.read.relation` | Rank eligible notes by their Yes-minus-No scores for the supplied relation. Pass the winning label to the value writer. [Example](examples/search/stage-cue.ra) |

The catalog distinguishes stable, experimental and previously unreviewed operations. The standalone single-head literal proposal remains experimental. The measurements and failure cases are scoped to their tested bindings. [Admission rules and evidence](docs/operation-stability.md)
