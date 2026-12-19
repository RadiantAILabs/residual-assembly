# Structured interpreter handoffs

Use `residual_assembly.runtime.handoffs.handoffs(handler, name="deployment_name")` around the ordinary structured executor. For a generator, enter the scope while consuming it. The handler runs synchronously on the interpreter stack. Returning `None` observes one visit. Returning `Projection(value)` on an edge with `projectable == True` supplies the value to the consumer described below. A rejected projection raises `ValueError` at that operation.

The following deployment uses a record sum as input to a compiled native forward on the same loaded Base. The native argmax supplies the integer for the next `WRITE DECIMAL`. The original record program, the native program and the input text are separate. [Native source](../examples/handoffs/structured-forward.ra) · [Executable tests](../tests/test_structured_handoffs.py)

```python
import os
from pathlib import Path

import torch

from residual_assembly.backends.qwen35.engine import Engine
from residual_assembly.backends.qwen35.record_runtime import RecordMachine
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.handoffs import Projection, handoffs
from residual_assembly.runtime.native_program import execute

engine = Engine(os.environ["QWEN_MODEL"])
records = compile_program(Path("examples/sum-records.ra"))
probe = compile_program(Path("examples/handoffs/structured-forward.ra"))

def at_sum(edge):
    if (edge.frame.target, edge.frame.op, edge.phase) == ("qwen.records", "SUM", "after"):
        def prepare(e):
            ids = engine.encode(f"{e.value}+3=")
            return {"input_ids": torch.tensor([ids])}

        def scalar(raw):
            token = raw.logits[0, -1].argmax().item()
            return int(engine.tok.decode([token]))

        run = execute(probe, edge.frame.artifacts["model"], {}, request=edge,
                      projections={"prepare": prepare, "scalar": scalar})
        return Projection(run.artifacts["value"])

with handoffs(at_sum, name="add_three") as receipts:
    result = RecordMachine(engine).run(records, "one 2 two 3")
assert result["text"] == "8\n"
assert receipts[0]["owner"] == "host"
```

## Fields and ownership

| Spelling | Contract |
|---|---|
| `edge.frame.target`, `op`, `pc`, `instruction` | Targets and case-sensitive operation names appear below. A source PC is zero-based. Input and scan setup use −1. Repeated visits receive fresh IDs. Synthetic output and clock operations have the indices specified below. |
| `edge.frame.id`, `parent` | The common runtime identifies a dynamic visit and its enclosing operation. Nested structured calls made by the handler inherit the calling frame. |
| `edge.frame.request` | The original text for records, grid text and arcade replay. Direct `scan` receives the original grid tensor. Direct `ArcadeGame.turn` receives `{"board": opening_text, "key": key}`. Direct `run_tick` receives its initial register mapping. Memory `live` receives the parsed input packet, and lower-level `execute` receives `{"keys": keys, "bank": initial_bank}`. Counter `execute` receives `{"counters": [original_a, original_b], "cap": cap}`. Direct counter `tick` receives its input words and pointer under `counters` and `state`. |
| `edge.frame.artifacts` | State at instruction entry. Lists, mappings, tensor views and memory entries are snapshots. Storage for an accepted projection is copied on adoption. Editing a retained observation or a previously returned tensor cannot edit the interpreter's registers. The before and after events for one operation share their frame. |
| `edge.frame.artifacts["model"]`, `["engine"]` | These are borrowed resources **by identity**. Records and grid text provide the loaded engine and its model. Counter cells and arcade logic provide their model, when present. Arcade `Logic` owns the compact compiled Qwen, and `FrozenLogic` owns the supplied full checkpoint. Intercepted memory `live` provides the full engine and model. A router borrowed via `LatentMemory.from_engine` provides the full model. Other executors use `None` for unavailable resources. Direct host grid scans, reference cells and a previously truncated standalone memory router can use a deployment-owned model captured by the handler. |
| `edge.phase`, `value`, `details` | `before` carries actual operands, `after` the actual result and `error` the unwinding exception. Most computed results include effective inputs at `details["operands"]`. The tables describe specialized details. |
| `receipts` | Every accepted projection records `id`, `parent`, `target`, `pc`, `op`, `phase`, `owner="host"` and the registered `handler` name. The nested compose result identifies its own model forwards and host projections. |

The deployment owns its code and model selection. Give `native_program.execute` the edge as `request=` to make the original request, control location, state and operands available to its declared projections. Native calls have the inputs and cache supplied by the deployment. The structured writer keeps its own cache across its token decisions. The ordinary arithmetic, route, gate and model forward execute once at each reached operation. Operation scopes close before generator yields.

## Records and the shared writer

| Operation | Physical transition and projection |
|---|---|
| `INPUT ASCII_RECORDS` | Tokenize the original text, expand the BPE spellings, classify the byte row. After accepts `(words, integers)`. Details carry `input_ids` and `chars`. Words are a list of nonempty lowercase ASCII byte rows. Integers are a list of `(negative: bool, digits)` with nonempty ASCII digit rows. Byte rows use one-dimensional CPU int64 tensors. |
| `WORDS`, `INTEGERS` | Select the corresponding list from the classified pair. |
| `REVERSE`, `LAST`, `FIRST CHARACTER`, `JOIN SPACE` | Reverse a word list, take its last word, slice the first character, or join a word list with spaces. The operands and result accept their respective types. Character streams permit letters and spaces. A first-character result has one lowercase letter. An empty list at `LAST` raises an error at that visit. |
| `SUM` | Fold signed ASCII digit rows to a Python integer. An accepted integer becomes the operand of the decimal writer. |
| `WRITE CHARACTERS`, `WRITE DECIMAL` | Encode characters or an integer as a proposed write-ID stream. After accepts a nonempty one-dimensional CPU int64 stream of in-vocabulary IDs ending in the LF write ID. |
| `EMIT` | One reached writer decision, with PC equal to its zero-based index. Before accepts a single proposed embedding ID. Qwen runs the body with the writer cache, installs that embedding at the final normalization input, projects to vocabulary and takes argmax. After accepts a single integer token ID. That effective token enters the result, the LF/EOS test and the next cached forward. Artifacts include `input_ids`, the already emitted `tokens` and the write schedule. Details include the applied `write_id`. |
| `RETURN LF` | Decode the effective output. Its PC is the number of reached decisions. The ordinary report retains the planned write IDs, including unvisited positions after an early stop. Reached per-decision write replacements appear at their positions. |

The installed record backend owns the transforms. Qwen owns the vocabulary decision. The classified streams, byte row and request remain available during the transform and output stages. The write loop also serves grid decimal output. A deployment subclass overriding `emit(text, writes)` owns the entire output operation. Its single `writer` frame accepts write IDs before calling the override and observes its actual return. A tokenizer-only replay writer can use an external native model.

## Grid scan

The host computes each opcode over one whole anti-diagonal in increasing row order. For a lane `i`, its destination is `(rows[i], cols[i])`. The scan artifacts include `grid`, padded `memory`, `diagonal`, `rows`, `cols` and the pre-instruction `stack`. A lane projection must retain its CPU int64 dtype and exact vector shape.

| Operation | Physical transition and projection |
|---|---|
| `INPUT SIGNED_GRID` | Parse signed decimal text. The resulting tensor accepts a same-shape replacement within the input magnitude limit of 1000. Direct tensor scans start at setup. |
| `SCAN FROM BOTTOM_RIGHT` | The signed int64 exit value seeds the two neighbors beyond the goal. After accepts the exit integer used for both stores. The padded border elsewhere retains the outside sentinel. |
| `CELL`, `RIGHT`, `DOWN`, `CONST n` | Gather the current input cells, right or lower stored neighbors, or broadcast the literal. Before exposes source coordinates or the immediate. After accepts the lane vector pushed onto the stack. The opcode string includes the literal for a constant. |
| `MIN`, `MAX`, `SUB` | Pop `(left, right)`, apply the compiled tensor operation and push its output. Before accepts a pair of lanes and after accepts one lane. |
| `STORE` | Before accepts the lane popped from the stack. The fixed destination coordinates receive the values. After observes the installed cells. Its PC is the length of the stack program. |
| `READ TOP_LEFT`, `WRITE DECIMAL` | Read installed cell `(0, 0)` and prepare write IDs. The read accepts a scalar CPU int64 tensor after selection. The decimal writer accepts a Python integer before encoding. The two PCs follow `STORE`. The report's `state` is the installed grid. |

Direct `scan(config, grid)` returns at the end of the stores. `GridMachine.run` continues through the top-left read and Qwen writer.

## Arcade tick

| Operation | Physical transition and projection |
|---|---|
| `tick` | Before accepts a one-hot requested direction in U/D/L/R order. Artifacts include the steering key, current food, clock and entry registers. After observes the rendered turn with the completed register file in details. The game adopts heading, head, ages, length, food and closed state together. An error during the turn leaves the previous game state available. |
| `assign` | One compiled assignment at its source PC. Instruction fields are `destination` and `expression`. Before observes the expression. After accepts the typed value installed into that destination. A bare register reference passes its bound value here. |
| `and`, `or`, `xor`, `not`, `choose` | Compute elementwise logic or a multiplexed value. Each reached expression receives its evaluated operand tuple before and its result after. Both are typed projection points. The instruction's `path` is the tuple of zero-based operand indices from the assignment root. |
| `opposite`, `shift`, `spread` | Permute the four direction wires, combine the four padded neighbor shifts under direction gates, or expand the word over the board. |
| `any_bit`, `all_bits`, `bits_set`, `high_bits_set` | Reduce a bit vector/board to a bit, or word planes to bits per cell. |
| `increment_if`, `decrement_if` | Ripple the enable/carry or borrow across eight planes. The expression publishes the resulting word or board word. |
| `spawn_food` | On growth or win, the I/O layer selects from vacant cells. After accepts a vacant cell name, or `"-"` for a full board. The accepted food is saved for the next turn. |

The physical types are Boolean scalar, direction `[4]`, word `[8]`, board `[17,15]` and board word `[8,17,15]`. Operand and result projections retain shape, dtype and device. Direction masks formed by gates can have multiple or zero bits. Heading and requested direction are one-hot. After a projection the committed body must have one head, ordered contiguous ages and matching length. The renderer derives the event and closed flag from the effective registers. The compact engine implements gates with its Qwen MLP. The frozen engine implements gates with NOR derived from attention. Reduction trees, ripple internals and individual transformer modules belong to those implementations. The typed expression boundary carries their completed result.

## External memory

All payload ports use finite, dense CPU float32 vectors of exactly the memory width. Addresses have the configured depth and use the router's register alphabet. `Entry(key, value, present)` preserves address and presence on projection. An absent entry also preserves the exact empty payload. A present entry may contain the same marker vector as an empty slot.

| Operation | Physical transition and projection |
|---|---|
| `put`, `encode` | `live` encodes each initial delivery and performs one write. The encoded vector accepts a replacement. The outer delivery publishes its installed entry and bank. |
| `for`, `iteration` | Visit the caller's keys in order. Each iteration publishes the proposed address and can project the key bound for its body. `LAST(collection)` resolves against the original collection. The loop observes its final bindings and bank. PC is local to each block, with the full index path in the instruction. |
| `read` | Before accepts the resolved address. A routed read produces an entry. After accepts a validated entry for the destination binding. The stored bank retains the routed effect. |
| `write`, `clear` | Before accepts `(address, payload)` or an address, respectively. After observes the post-operation entry and the resulting bank in details. A write sets presence even for a marker. Clear installs the empty row. |
| `route`, `apply` | Stock memory calls its usual Qwen routing once per address digit. The grouped route returns the actual slot bus, opcode bus and margins. The tensor port consumes these buses plus the payload and publishes `(updated_bank, selected_payload, present)`. A write can project the payload in the operand tuple while preserving both buses exactly. The router owns selection and the tensor port owns presence and storage. A custom `advance` implementation runs as supplied under the enclosing read/write/clear or delivery operation. |
| `value`, `bind`, `emit` | Extract a snapshot's payload, bind a payload, or append an entry to the output list. Operands and results have their corresponding entry or payload types. Later clears preserve earlier emitted snapshots. |
| `decode` | After the program, `live` decodes each emitted payload. After accepts the output string. Decoding and its projection leave the entry's key, presence and persisted bank intact. |

Memory frames expose the current bank and, for interpreted instructions, bindings, outputs, keys and the current zero-based loop iteration (or `None` at top level). The live loader retains the full stock model for native calls. The routing model has a separate child-module table with the original shared layers through block 19, so ordinary routing skips the full model's suffix. The standalone loader still releases its suffix when a handoff scope is absent.

## Counter machine

| Operation | Physical transition and projection |
|---|---|
| `observe`, `halt` | Observe the yielded clock row, including both padded decimal words, one-hot state and the derived halt flag. A cap stops the generator after its row. Reaching the halt label yields the terminal row. |
| `inc`, `decjz` | The active compiled instruction is identified by its label PC and static `args`. Before accepts the two padded unsigned words as a list of ASCII decimal strings, most-significant digit first, with current widths. The machine extends each word by one digit. A subtraction sweep produces zero flags, enabled instruction wires feed increments/decrements and destination bits, and sweeps produce the successor. After accepts `([word_a, word_b], pointer_bits)` with the new widths and exactly one `"1"` at a compiled destination of this instruction. That successor controls the next clock and its stop test. |
| `cell` | One actual decimal cell invocation inside a clock, including inactive wires in the compiled circuit. Before accepts `(digit, direction, carry)` with the wired direction fixed. After accepts `(low_digit, outgoing_bit)`. All digits and bits are one-character strings. Instruction fields give the zero-based call `index` and `direction`. Each sweep feeds the actual outgoing bit to the next digit. |

The host supplies wiring and padding. Stock `Cell.step` uses Qwen to emit a two-piece decimal result, then a one-piece carry/borrow result. The interpreter consumes the resulting digit and bit. The readable `take N` lowers to successive `decjz` instructions. Each reached label has its own transition. The full program and current clock words/pointer are available in the artifacts.

[Structured conformance tests](../tests/test_structured_handoffs.py)
