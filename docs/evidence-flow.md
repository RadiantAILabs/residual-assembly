# Check a stage cue against its sources

The caller asks “Is the second drumbeat the entrance cue for tonight's final verse?” The first three packets contain the same question and two reports. A fourth packet contains only the conductor’s explicit denial from the third packet, so it can exercise the contradiction branch on its own. [Denial-only input](../examples/search/report-04.json)

| Input | Stage manager (A) | Conductor (B) | What the two reports establish |
|---|---|---|---|
| [Report 01](../examples/search/report-01.json) | Cues the second drumbeat | Assigns the singer | The proposed cue is supported. |
| [Report 02](../examples/search/report-02.json) | Places the singer downstage | Assigns the singer | The cue is missing. |
| [Report 03](../examples/search/report-03.json) | Cues the second drumbeat | Cues the bell and explicitly rules out the second drumbeat | The reports conflict. Keep both. |

## Find one witness with a bounded retry

```text
target qwen.search
read cue = "What does the selected report say about tonight's final verse?" by "the conductor's report on tonight's final verse" for 32 tokens
check verdict = input.question against cue
retry cue if verdict is insufficient up to 1
if verdict is supported goto cite
if verdict is contradicted goto review
if cue is ok goto explain
return verdict
cite:
return cue
review:
collect dissent = cue
return dissent
explain:
collect report = cue
write reply = "Answer from this report. If it does not give the requested cue, reply exactly 'Cannot confirm.' Do not invent a cue." from report
return reply
```

The caller’s yes/no question is the proposition to check. The relation read looks for the conductor’s report first. The check uses the question verbatim and judges the **original selected note**. A supporting verdict returns the read’s generated field and address. An explicit contradiction returns the cited note for review. If both attempts are inconclusive, a successful last read goes to the writer. An unavailable last read yields the verdict. The first decisive witness can end this program before it sees a conflicting report. [Runnable program](../examples/search/cue-check.ra)

`retry` must immediately follow its read and the check against that read. The positive limit counts **additional** read/check pairs. The host excludes every attempted address on replay and stops on the limit, exhaustion or lack of a selected address. It retains each attempt in the trace. Later `from unread` reads use the visited addresses, including a valid address whose generated field failed to parse. An `if` tests a check for `supported`, `contradicted` or `insufficient`, or a read for `ok`, `empty` or `invalid`. Labels are forward destinations. An operand must be bound on every path to its use. Checking an unavailable read yields `insufficient` without a model judgment. An unhandled failed read can terminate the run.

## Keep both reports before deciding to write

```text
target qwen.search
read first = "What does the first selected report say about tonight's final verse?" from unread for 32 tokens
read second = "What does the other report say about tonight's final verse?" from unread for 32 tokens
collect reports = first, second
check joint = input.question against reports
if joint is supported goto announce
return reports
announce:
write answer = "Quote the complete sentence that gives the entrance cue in the question." from reports
return answer
```

The two unread reads select distinct addresses on these two-note inputs. The host collects both full notes in selection order. Only a `supported` verdict opens the writer branch. Every other verdict returns the typed evidence set, including both labels and verbatim texts in `value.sources`. Thus a caller can inspect the disagreement in report 03. On a writer return, the same collection is available in `artifacts.reports`. [Runnable program](../examples/search/cue-reports.ra)

Qwen scores `Yes`, `No` and `Unknown` at the end of a prompt containing the rendered claim and selected text. They mean support, explicit contradiction under the same conditions, and insufficient evidence. A tie for first gives `insufficient`. For a collection, each snippet gets its own decision. Opposing decisive readings yield `insufficient` immediately. Otherwise Qwen also reads the snippets together when there is more than one. If that joint decision opposes a decisive individual reading, the host returns `insufficient`. In the trace, `reason: "conflicting_sources"` distinguishes detected opposition from an ordinary inconclusive judgment. A misclassified report can still open the writer branch.

`collect refs = first.span, second` takes the unique case-insensitive literal match for the first read’s value and the entire second note. The slice retains the original spelling. Missing or ambiguous spans raise an error. The selected-sentence handoff preserves operand order and duplicates. Its canonical document joins note texts in packet order with one newline between notes. Sources carry note-local character ranges. Witnesses carry document-relative character and UTF-8 byte ranges, token indices and the document digest. [Evidence handoff](evidence.md)

A check accepts a read or a collection. Its claim may interpolate earlier scalar fields. A writer takes a collection and a literal instruction. The compose backend receives the question, instruction and exact selected snippets, and greedily generates up to 64 tokens across two calls. Returning a verdict or writer result yields a string with a null address. Returning a collection yields an `evidence_set` object with a null address. [Generation composition](generation-composition.md)

## Run and read the trace

Use `check verdict = input.question against refs` when the caller already supplied a yes/no proposition. This preserves the entire question, including its subject and qualifiers. For a derived claim, use a quoted template such as `check v = "The entrance cue is {cue}." against refs`. Inspect `rendered_claim` to see exactly what Qwen judged.

### Pass a selection through external memory

```text
collect cited = report
store cited at D
recall restored from D
check verdict = input.question against restored
```

The memory consumer stores an ordered set of source references, encoded as bytes in a Qwen-width tensor row. Qwen routes the read and write using the same loaded checkpoint. On recall, the runtime uses the input document and its tokenizer to reconstruct and validate the exact slices. The five slots for this interface are D, I, J, K and M. A fresh program starts with an empty bank. Recalling an empty slot returns `status: "empty"`; a reference set too large for one slot raises an error. This representation preserves citations and does not encode their semantic meaning as a learned vector. [Runnable memory program](../examples/search/cue-memory.ra)

### Budget a read that quotes a source

The optional `for 32 tokens` on a read budgets the generated value after the single address token. The default is 18. The original conductor’s denial fit in 18 tokens only up to its final period. The field also needs a newline or end-of-turn token to distinguish a complete answer from a clipped one. Increasing the budget leaves the source text, address decision and parsing rule intact.

```sh
for program in cue-check cue-reports; do
    ra-compile "examples/search/$program.ra" --inspect
    ra-compile "examples/search/$program.ra" -o "/tmp/$program.tqc"
    for packet in examples/search/report-0[123].json; do
        ra-run "/tmp/$program.tqc" --model "$QWEN_MODEL" --prompt-file "$packet"
    done
done
```

The table gives expected evidence judgments. To assess control, compare the observed verdict with `if.taken`, the eligible addresses on each retry, the returned name and its source slices. To assess Qwen, inspect the rendered claim, selected address, per-source verdicts and returned text. In report 02 the refusal is an instruction to a generative writer. Read the emitted answer and token IDs to see whether it followed that instruction. [Installation](../README.md#install) · [Search input and read modes](search.md)

## What happened on frozen Qwen

On the two-report program, Qwen quoted the complete second-drumbeat sentence for report 01 and returned the two original sources for report 02. On report 03 the program retained both conflicting accounts. Inspect the individual judgments before interpreting that last outcome. Qwen classified the conductor’s explicit denial as `insufficient`, even in isolation on report 04. Its scores for that note were 20.375 for Unknown, 20.125 for No and 19.75 for Yes. On report 03 the one-witness program selected the stage manager and returned support before it saw the conductor. Programs that need to surface disagreement should collect the relevant witnesses before branching.

The memory example on report 01 restored the same citation, source ranges and text that it stored. Qwen then quoted the stage manager’s cue. These are development cases using the same question. Generalization to other claims and source formats remains unmeasured.
