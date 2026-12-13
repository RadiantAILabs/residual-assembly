# Search over lettered notes

The `read … by "relation"` form has a stable contract on the stock CPU BF16 Qwen3.5-4B-Base reader. The contract covers candidate scoring, address selection and delivery of the selected label to the value writer. [Scope, cost and measured outcomes](operation-stability.md#stable-relation-directed-read)

`qwen.search` runs a program over lettered notes on a local Qwen3.5-4B-Base checkpoint. The caller supplies one JSON object with a nonempty `question` string, an ordered `notes` object mapping single uppercase ASCII letters to nonempty strings, and an optional string `id` for tracking the result. Each successful read binds a generated value and the label of the note Qwen selected. Later reads can use those bindings. A program can also check a claim, branch or retry, and pass selected source text to a writer. [Evidence flow and conflict handling](evidence-flow.md)

## Find the entrance cue

The request is “Which cue should I give for tonight's final verse?” Only note A changes between the two inputs. It assigns tonight's performance to the winter or summer arrangement. B names the singer for each arrangement, and C and D give the singers’ cues. Both inputs contain the same two cue sentences. [Winter input](../examples/search/winter.json) · [Summer input](../examples/search/summer.json)

```text
target qwen.search
ground performance = "Which performance does the request refer to?"
ground part = "Which part of the performance is the request about?"
read assignment = "Which arrangement is assigned to the performance in the request?" using performance, part
read singer = "Under that arrangement, which singer takes the requested part?" using performance, part, assignment
read cue = "What entrance cue does that singer use?" using performance, part, assignment, singer by "entrance cue of the singer identified by: {singer}"
return cue
```

The two programs differ only in the final read. The one above scores each note against a relation. The other ends the same read with `from unread`. Both use ordinary reads for `assignment` and `singer`. Names such as `singer` are chosen by the program author. A `using` clause lists previously bound names in the order the model will see them. Omit it when the read takes no prior fields. [Relation-scored program](../examples/search/stage-cue.ra) · [Unread program](../examples/search/stage-cue-unread.ra)

With the Qwen extra installed and `QWEN_MODEL` set to the local checkpoint, run these commands from the checkout root. Each `ra-run` starts at the first grounding. [Installation](../README.md#install)

```sh
ra-compile examples/search/stage-cue.ra --inspect
ra-compile examples/search/stage-cue.ra -o /tmp/stage-cue.tqc
ra-compile examples/search/stage-cue-unread.ra -o /tmp/stage-cue-unread.tqc
for plan in /tmp/stage-cue.tqc /tmp/stage-cue-unread.tqc; do
    for input in examples/search/winter.json examples/search/summer.json; do
        ra-run "$plan" --model "$QWEN_MODEL" --prompt-file "$input"
    done
done
```

Check both `address` and `value` when `status` is `returned`. An address is a label in this input’s notes. Each space-prefixed label must encode as one distinct token after `Note`. The expected winter pair is C and “The contralto enters when the blue lantern goes dark.” The expected summer pair is D and “The tenor enters on the second drumbeat.” Inspect `artifacts.assignment` and `artifacts.singer` to see which values and source notes reached the cue prompt.

## What each pass reads

| Pass | Model input | Result |
|---|---|---|
| `ground` | The original request and the program’s grounding question. Each ground runs independently, with no notes or earlier fields. | Qwen is asked to copy a short phrase. The first generation emits one token. A second takes the original prompt plus that token and generates up to 12 more. The parsed field has a null address. |
| Plain `read` address | The original request, the named facts in hand, **all** notes in input order and the read question. Each fact carries its name and generated value. A fact from a read also carries the entire original note at its address. | The prompt ends in `Note`. Qwen takes one unrestricted greedy vocabulary decision for the letter. A valid address identifies a note in the packet. Previously selected notes can win again. |
| `read … from unread` address | The same plain-read prompt, including every note. For the address decision the host removes every label selected by any earlier read from the eligible labels, including reads omitted from `using`. | The host selects the eligible space-prefixed letter token with the highest Qwen logit. Input order breaks ties. An exhausted set ends the search with an empty result. |
| `read … by "…"` address | The scorer's shared prefix contains the request, the named facts with their source texts as above, and the rendered retrieval target. Each branch adds **one** candidate note’s text and the same Yes/No relevance question. All notes compete, including earlier winners. | At the last prompt position for each candidate, Qwen supplies scores for the single tokens `Yes` and `No`. The host ranks their logit differences (`Yes − No`) and takes the first maximum in note order, even when every difference is negative. |
| Value generation for any read | The ordinary read prompt ending in `Note` plus the exact selected letter token. The writer sees the request, named facts, all labeled notes and the read question. The retrieval target and binary scores belong only to the relation scorer. | Qwen greedily generates from the full vocabulary, with an 18-token default that a read can override using `for N tokens`. The host parses the first terminated `<letter>: <short answer>` field and records its value, address and original source text. |
| `return name` | The named artifact. | The host returns its already bound value and address without a further model decision. |

For `by`, the author supplies either literal text or a template with simple `{name}` placeholders drawn from that read’s `using` list. The host substitutes the complete generated field verbatim. For example, a singer value of `tenor.` yields the target `entrance cue of the singer identified by: tenor.`, including the period. The compiler rejects expressions, attribute and index access, and references to names outside `using`. In the inspected plan, `operands.search_steps` records these bindings and the read mode (`direct`, `unread` or `relation`).

## Interpreting a run

Each bound artifact includes its original source text. When its generated value matches exactly one substring ignoring case, `value_span` gives the half-open character range within that text. Ambiguous matches and paraphrases yield `null`. This trace field never decides which note to read.

In the two programs above, the author fixes the decomposition, order, relation wording, candidate policy and stopping point. The host renders prompts, retains generated fields, dereferences source labels, applies the chosen ranking and parses the output. The model supplies the field text even when the instructions ask it to copy. A well-formed field can paraphrase its source, repeat an earlier fact or answer a different question. An unhandled malformed field yields `status: "invalid"`. An unhandled read with no eligible note yields `status: "empty"`. Both identify the failed stage. In a read’s `trace` entry, compare `eligible`, `selection` and `raw_text` with the parsed `address` and `value`.

Both example programs ran end to end on frozen Qwen3.5-4B-Base with empty initial history. Each selected A for the arrangement and B for the singer. Each then selected C in winter and returned “The contralto enters when the blue lantern goes dark.” In summer each selected D and returned “The tenor enters on the second drumbeat.”

In the original comparison an unrestricted final read selected B twice and repeated the singer assignment. The unread rule left C and D eligible. With all four notes eligible, the relation scorer ranked the correct cue above B by 0.282 in winter and 0.139 in summer on the Yes-minus-No logit scale. The writer could reread all four notes. The four executions cover two inputs that differ by one word. Reliability on new documents, causal reliance on the carried singer, and discovery of the relation sequence remain open.
