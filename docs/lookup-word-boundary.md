# Standalone ASCII spaces in residual lookup

A Qwen token can contain a word with an attached leading space. In other words, such as `icaob` after `ship`, the tokenizer emits three pieces, `" "`, `"ica"` and `"ob"`. Insert this instruction immediately after `read identity scores from canonical worked request` to tag those pieces as outside, start and continuation.

```ra
reset on standalone space
```

The instruction compiles to the additional operand `word_boundary="literal_space_reset"` on `qwen.residual_lookup`. The plan identifies the common Base deployment in `base_deployment_sha256` and describes the installed rule in `source.word_boundary`. Omitting the instruction compiles the original v3 plan. Both programs accept one complete request ending in LF. [Opt-in program](../examples/lookup/standalone-space.ra) · [Original v3 program](../examples/lookup/residual-predecessor-v3.ra)

## Execution

- **Host.** The binder parses the request, renders the canonical question and tokenizes both prompts. The installed rule also asks the checkpoint tokenizer to encode the fixed one-character literal U+0020 without special tokens. Its encoding must contain exactly one ID. The host later uses the document extent and offsets to transport the selected source pieces to the original prompt.
- **Frozen inputs and readouts.** The Base input embedding layer supplies the literal's reference vector and the uncontextualized prompt vectors in the same representation. The released weights supply the digit, attached-space and LF signals. The literal requires no fitted weights.
- **Installed tensor operation.** For each prompt embedding, compare all components to the reference. Union exact matches with the existing LF mask. Mark each masked position outside (0) and the next position start (1) when it has a lexical v3 tag. The existing cached rules handle first positions, spacing and digit exclusions. Other continuation positions keep tag 2. The boundary operation consumes embedding vectors, digit bits and the frozen lookup bank. It runs before ordered selection and uses no per-request text classification or token decoding.
- **Lookup and generation.** The existing identity and pointer operations select a start using the canonical Qwen attention and tags. The writer reads one contextual residual per selected piece and Qwen greedily emits from the full vocabulary until release and the normal LF, EOS or length stop. The output trace records `canonical_scores.word_boundary` for the opt-in, the scoped tags, selected source positions and the source and emitted token IDs.

## Run the comparison

From the checkout root with the Qwen extra and a local Base checkpoint, run the two plans in sequence.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ra-compile examples/lookup/residual-predecessor-v3.ra -o /tmp/lookup-v3.tqc
ra-compile examples/lookup/standalone-space.ra -o /tmp/lookup-reset.tqc
ra-run /tmp/lookup-v3.tqc --model "$QWEN_MODEL" --prompt-file examples/lookup/standalone-space.txt
ra-run /tmp/lookup-reset.tqc --model "$QWEN_MODEL" --prompt-file examples/lookup/standalone-space.txt
```

The fixture asks for the word before the second `box` in `oak 3 box ship icaob 8 box`. Its expected source occupies document characters [15, 20). Compare `source_char_ranges` to that span and `first_line` to `icaob`. The tag study scores complete masks on space-separated lowercase ASCII words and unsigned integers. Greedy answer text is a separate measurement. [Request fixture](../examples/lookup/standalone-space.txt) · [Behavioral evidence and bounds](operation-reliability.md)
