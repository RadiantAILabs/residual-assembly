"""Data machines, including their fixed input/output and control instructions."""
from .flow import TICK
from .schema import Family, StageBinding


grid = Family("grid", "compiler.board_plan.parse/build", "backends.qwen35.board_runtime.scan",
              "TARDIS 0.5 / qwen.grid scan. CPU int64. One result per cell.",
              "Update a temporary stack for the current anti-diagonal.", "Installed tensor operations",
              "Unknown instruction, stack underflow or depth other than one at STORE raises ValueError.",
              "compiled", ("test_operation_contracts.GridAndRecordTests", "test_challenges.ChallengeTests.test_grid_routes"))
g = grid.op
GRID = (
    g("input", "INPUT SIGNED_GRID", "text", "int64[rows,cols]",
      "Rows preserve signed decimal values and order. Ragged rows, dimensions above 200, empty cells or abs(cell)>1000 raise ValueError.",
      dispatch="backends.qwen35.board_runtime.parse_grid", effects="Allocate a CPU grid."),
    g("scan", "SCAN FROM BOTTOM_RIGHT EXIT n … END / scan from bottom_right exit n:", "grid, int exit", "state grid",
      "Both immediate successors of the bottom-right cell start at exit. Other exterior neighbors start at 2^63−1. Visit each cell after its right and down successors.",
      effects="Allocate padded state and visit reverse anti-diagonals."),
    g("cell", "CELL / cell", "input grid, row, col", "int64 lanes", "Push the input values at the current coordinates."),
    g("right", "RIGHT / right", "state grid, row, col", "int64 lanes", "Push state[row,col+1], including the initialized border."),
    g("down", "DOWN / down", "state grid, row, col", "int64 lanes", "Push state[row+1,col], including the initialized border."),
    g("const", "CONST n / integer literal", "int n", "int64 lanes", "Every pushed lane equals n, including a negative constant."),
    g("min", "MIN / min(a,b)", "int64 lanes a, int64 lanes b", "int64 lanes", "Pop b then a and push elementwise min(a,b)."),
    g("max", "MAX / max(a,b)", "int64 lanes a, int64 lanes b", "int64 lanes", "Pop b then a and push elementwise max(a,b)."),
    g("sub", "SUB / a - b", "int64 lanes a, int64 lanes b", "int64 lanes", "Pop b then a and push a−b in int64 arithmetic."),
    g("store", "STORE / store expr", "single stack value", "state grid", "After storing, state[row,col] equals the expression evaluated on its two successor values and input cell.",
      effects="Write only the cells on the current diagonal."),
    g("top_left", "READ TOP_LEFT", "state grid", "int64 scalar", "Decimal encoder receives state[0,0].",
      status="fused", effects="Read state.", dispatch="backends.qwen35.board_runtime.GridMachine.run"),
    g("decimal", "WRITE DECIMAL", "int64 scalar", "token IDs", "Propose one ID per decimal digit, optional leading minus and trailing LF.",
      status="fused", effects="Prepare embedding write sequence.", dispatch="backends.qwen35.board_runtime.GridMachine.decimal_ids"),
    g("return_lf", "RETURN LF", "proposed IDs, checkpoint", "emitted IDs and text",
      "For each proposal replace the last pre-norm row by its embedding, append the full-head argmax. Stop on decoded LF, EOS or exhaustion.",
      status="fused", owner="Tensor writer and frozen Qwen head", effects="Advance cache and append greedy IDs.",
      dispatch="backends.qwen35.board_runtime.GridMachine.emit"),
)

rec = Family("records", "compiler.record_plan.parse/build", "backends.qwen35.record_runtime.RecordMachine.run",
             "TARDIS 0.6 / qwen.records. Statically typed pipeline on one nonempty stream.",
             "Replace the intermediate value.", "Installed tokenizer spelling and host/tensor operations",
             "Invalid transition or malformed ASCII record raises ValueError.", "compiled",
             ("test_operation_contracts.GridAndRecordTests", "test_readable_bindings.ReadableBindingTests"))
r = rec.op
RECORDS = (
    r("input", "INPUT ASCII_RECORDS", "tokenized text", "records", "Split on ASCII space, tab and LF. Each record is [a-z]+ or -?[0-9]+. Whitespace alone fails."),
    r("words", "WORDS / .words", "records", "words", "Filter all words in source order, preserving duplicates."),
    r("integers", "INTEGERS / .integers", "records", "integers", "Filter signed decimal records in source order."),
    r("reverse", "REVERSE / .reverse", "words", "words", "Result[i] equals input[len−1−i]."),
    r("last", "LAST / .last", "nonempty words", "word", "Select the final word. An empty word selection raises ValueError."),
    r("join_space", "JOIN SPACE / .join_space", "words", "ASCII characters", "Insert one space between adjacent words. Empty selection yields zero characters."),
    r("first_character", "FIRST CHARACTER / .first_character", "word", "ASCII character", "Return the first byte of the selected word."),
    r("sum", "SUM / .sum", "integers", "integer", "Add mathematical signed values, including duplicates. The empty sum is 0."),
    r("write_characters", "WRITE CHARACTERS / as characters", "ASCII characters", "write IDs", "Map each character including interior spaces to its singleton ID and append LF."),
    r("write_decimal", "WRITE DECIMAL / as decimal", "integer", "write IDs", "Encode sign and decimal digits followed by LF. Zero proposes exactly digit 0 and LF."),
    r("return_lf", "RETURN LF", "write IDs, checkpoint", "emitted IDs and text", "Each proposal is fed to GridMachine.emit. Its returned write_ids include LF even if greedy decoding stopped earlier.",
      status="fused", dispatch="backends.qwen35.board_runtime.GridMachine.emit", effects="Append winners, feed them back and advance cache.", owner="Qwen decoder"),
)

mem = Family("memory", "compiler.memory_plan.lower/parse", "backends.qwen35.memory_runtime.execute",
             "TARDIS 0.7 / qwen.memory. Exactly one ordered slots or requests list. Depth d>=1, keys in {D,I,J,K,M}^d. CPU finite float32 bank [5^d,width+1].",
             "Use invocation-local bindings.", "Host interpreter",
             "Bad address, scope, destination type or bank shape raises ValueError.", "compiled",
             ("test_operation_contracts.MemoryCounterTests", "test_memory_programs.MemoryProgramTests",
              "test_memory_programs.LiveMemoryPrograms.test_python_and_compiled_challenges"))
m = mem.op
route = "Qwen L19H12 routes opcode and digit address. Tensor port applies transition."
MEMORY = (
    m("input", "INPUT SLOTS | INPUT REQUESTS", "key list, optional put pairs and bank", "initial bank and key list",
      "Apply put pairs in order before executing. A later delivery to the same address overwrites the earlier payload.", dispatch="backends.qwen35.memory_runtime.live"),
    m("for", "FOR k IN SLOTS|REQUESTS … END / for k in …:", "key list, body", "ordered effects",
      "Execute the nonempty body once per list element, including repeats. Empty list executes zero iterations. The key is statically loop-local."),
    m("last", "LAST(SLOTS|REQUESTS) / slots.last or requests.last", "key list", "address",
      "Resolve to the final supplied key at use. Empty list raises ValueError when evaluated."),
    m("read", "READ k INTO e / e = read(k) / port A", "address, bank", "entry(key,payload,present)",
      "Entry holds the post-read payload and presence of k. Other rows and k retain their prior contents, including a present marker.", owner=route, effects="Observe bank, bind a snapshot."),
    m("value", "BIND v FROM e.VALUE / v = e.value", "entry", "payload vector", "Bind the entry's exact vector without decoding or consulting the bank again."),
    m("bind", "BIND v FROM old / v = old", "payload vector", "payload vector", "The assigned binding carries the same payload even if the source name is later rebound."),
    m("write", "WRITE k FROM v / write(k,v) / port B", "address, payload, bank", "updated bank",
      "Selected row equals v with presence one, every other row retains its value. Python advance also returns this row's payload and presence.",
      owner=route, effects="Replace one slot."),
    m("clear", "CLEAR k / clear(k) / port C", "address, bank", "updated bank",
      "Selected row equals the empty row with presence false, all other rows retain their values. A second clear has the same result.", owner=route, effects="Clear one slot."),
    m("emit", "EMIT e / emit e", "entry", "ordered entry stream", "Append the bound snapshot, including its stored presence, even after a subsequent clear.", effects="Append to output."),
    m("read_value", "v = read(k).value", "address, bank", "payload vector", "Lower to READ into a fresh temporary then BIND FROM temp.VALUE.", owner="Compiler", status="macro"),
    m("emit_read", "emit read(k)", "address, bank", "ordered entry stream", "Lower to READ into a fresh temporary followed by EMIT of that very entry.", owner="Compiler", status="macro"),
)

counter = Family("counters", "compiler.counter_source.compile_counter_source/validate_program",
                 "backends.qwen35.counter_machine.execute/tick", "Two distinct unsigned decimal buffers, numbered registers 0 and 1, in-range labels, exactly one halt site.",
                 "Update machine state and one-hot PC.", "Frozen Qwen digit cell, host buffer sweep and wiring",
                 "Invalid instruction, decimal input or negative cap raises ValueError. Reaching the observation cap may leave halted false.",
                 "compiled", ("test_operation_contracts.MemoryCounterTests", "test_challenges.ChallengeTests.test_counter_programs",
                              "test_readable_counters.ReadableCountersTests"))
c = counter.op
COUNTERS = (
    c("inc", "inc r [-> next] / numbered inc", "uint counter r, label", "counter pair and PC", "Increment r by one including decimal carry, preserve the other register, transfer to label."),
    c("decjz", "take r else zero [-> next] / numbered decjz", "uint counter r, zero label, success label", "counter pair and PC",
      "At zero retain both registers and branch to zero label. Otherwise subtract one from r, preserve other register and take success label."),
    c("take_count", "take N from r else zero [-> next]", "positive literal N, register, labels", "N decjz instructions",
      "Emit N consecutive decjz instructions with the same empty branch. A partial take consumes earlier units. Only the final success takes next.", owner="Compiler", effects="Expand before label resolution.", status="macro"),
    c("halt", "halt / numbered halt", "machine state", "terminal trace", "A row whose PC is the halt site has halted true and is the last row."),
)


# These frames take copies of structured data on observation and on adoption.
# A shared VM opcode keeps its ordinary operation ID and its own phase witness.
STRUCT = "test_structured_handoffs.StructuredHandoffs."
LIVE = "test_structured_handoffs.LiveStructuredHandoffs."
REC = STRUCT + "test_record_pipeline_snapshot_ownership_write_feedback_and_stop"
REC_TYPES = STRUCT + "test_records_types_invalid_and_error"
OVERRIDE = STRUCT + "test_deployment_owned_writer_receives_ids_through_original_signature"
SCAN = STRUCT + "test_grid_coordinates_store_to_neighbor_and_host_only_native"
TURN = STRUCT + "test_arcade_projection_commits_once_and_reaches_next_tick"
BANK = STRUCT + "test_memory_exact_snapshots_routes_bindings_and_repeated_clear"
DELIVERY_CODEC = "test_operation_contracts.BoundaryTests.test_delivery_and_decode_use_projected_payload_but_preserve_bank_and_buses"
DELIVERY = LIVE + "test_memory_live_keeps_stock_layers_and_persists_real_bank"
CLOCK = STRUCT + "test_counter_successor_and_cell_carry_reach_next_clock"

records = StageBinding("records", "Original text, with input IDs, expanded bytes and classified rows after parsing.",
                       "Host record interpreter and tensor spelling map",
                       "GridMachine resumes on the copied effective operand. A stock engine lends its full model. "
                       "A tokenizer-only override requires a deployment model for a nested native call.", (REC, REC_TYPES))
grid_scan = StageBinding("grid", "Input text or direct grid tensor. Diagonal frames snapshot the padded memory, "
                         "row/column coordinates and entry stack.", "Host int64 tensor scan",
                         "A direct scan resumes the same diagonal and supplies no model. A handler can call its own "
                         "model. GridMachine.run lends its engine and continues through the output writer.", (SCAN,))
arcade = StageBinding("tick", "Original replay or board/key request, or entry registers for direct run_tick. "
                      "Frames snapshot registers and identify the clock and assignment.",
                      "Installed compact Qwen MLP or frozen NOR logic and host wiring",
                      "Resume the current expression, assignment or turn. The loaded logic supplies its model. "
                      "A deployment can supply a separate full model for compact logic.", (TURN,))
bank = StageBinding("memory", "Original live packet or direct keys and initial bank. Instruction frames snapshot "
                    "the current bank, bindings, outputs, iteration and block path.",
                    "Host memory interpreter, Qwen router and tensor memory port",
                    "Resume the same memory instruction with its bank and snapshots. Scoped live execution lends "
                    "the full model. A prefix-only router needs a deployment model for a stock native call.", (BANK,))
clock = StageBinding("counters", "Initial counters or direct tick operands, current clock, words, pointer and program.",
                     "Host decimal wiring and installed digit cell (Qwen in the stock machine)",
                     "Resume the same wired sweep or clock. The cell lends its model when available. "
                     "The operation closes before yielding and registration is read again on generator resumption.", (CLOCK,))

STRUCTURED_STAGES = (
    records.at("records.input", "INPUT ASCII_RECORDS",
               "Observe the literal text before expansion. After may replace the nonempty classified pair of word "
               "and signed-digit lists. The first transform consumes that pair with original IDs and bytes in details."),
    *(records.at(op.id, op.surface.split(" / ")[0],
                 "Before may replace the input of this opcode's declared type. Apply the opcode once. After may "
                 "replace its typed result for the next opcode. Byte rows are one-dimensional CPU int64. Words and "
                 "digit rows are nonempty, an initial is one lowercase letter, and write IDs must end in LF.")
      for op in RECORDS if op.id not in ("records.input", "records.return_lf")),
    grid_scan.at("grid.input", "INPUT SIGNED_GRID",
                 "Observe input text before parsing. After may replace the CPU int64 grid of identical shape with "
                 "magnitudes at most 1000. The diagonal scan reads the effective grid."),
    grid_scan.at("grid.scan", "SCAN FROM BOTTOM_RIGHT",
                 "Observe the compiled exit value before setup. After may supply a signed int64 integer. "
                 "Both exit neighbors are seeded with that value."),
    *(grid_scan.at("grid." + name, op, "Before observes coordinates or the CONST immediate. After may replace "
                   "the gathered/broadcast int64 lane vector of the same shape that is pushed on this diagonal's stack.")
      for name, op in (("cell", "CELL"), ("right", "RIGHT"), ("down", "DOWN"), ("const", "CONST n"))),
    *(grid_scan.at("grid." + name.lower(), name, "Before may replace the (left, right) tuple of same-shape int64 "
                   "lanes. The opcode consumes them in order. After may replace its result pushed on the stack.")
      for name in ("MIN", "MAX", "SUB")),
    grid_scan.at("grid.store", "STORE", "Before may replace the popped int64 lane at the fixed destination coordinates. "
                 "After observes the installed values. Later neighboring lanes read those stores."),
    grid_scan.at("grid.top_left", "READ TOP_LEFT", "Observe (0, 0) before the read. After may replace its scalar CPU "
                 "int64 result. The writer consumes it and the returned state grid retains the installed cells."),
    grid_scan.at("grid.decimal", "WRITE DECIMAL", "Before may replace the Python integer to encode. After may "
                 "replace the nonempty CPU int64 ID stream, all in vocabulary with the final LF write ID."),
    *(binding.at(binding.binding + ".return_lf", "EMIT",
                 "Before may replace one embedding ID. Qwen writes and scores it once. After may replace the winner "
                 "with an in-vocabulary integer used for stopping, returned tokens and the next cached forward.",
                 owner="Host embedding hook and Qwen body/head", checks=(REC, SCAN))
      for binding in (records, grid_scan)),
    *(binding.at(binding.binding + ".return_lf", "RETURN LF",
                 "Observe effective tokens before decode and the completed text, tokens and write schedule after it. "
                 "Its PC equals the number of decisions actually reached.", owner="Host writer and tokenizer",
                 checks=(REC, SCAN)) for binding in (records, grid_scan)),
    *(binding.at(binding.binding + ".return_lf", "writer",
                 "For an overridden emit(text, writes), before may replace validated write IDs. Invoke the override "
                 "once with original text. After observes its actual return.", owner="Deployment writer", checks=(OVERRIDE,))
      for binding in (records, grid_scan)),
    arcade.at("tick.assign", "tick", "Before may supply the one-hot UDLR requested direction. After observes the "
              "rendered turn and completed registers. The next turn uses the committed head, ages, heading and food.",
              owner="Host game and installed tick program"),
    arcade.at("tick.assign", "assign", "Before observes the compiled expression. After may replace the value installed "
              "at its destination with a type- and shape-compatible register. A subsequent assignment sees that value."),
    *(arcade.at(op.id, op.id.split(".")[1], "At the instruction's operand path, before may replace the evaluated "
                "operand tuple with the same typed shapes and device. After may replace the completed result of "
                "this expression consumed by the parent or assignment.", owner=op.owner)
      for op in TICK if op.id != "tick.assign"),
    arcade.at("tick.assign", "spawn_food", "On growth or win observe the input ages. After may replace the chosen "
              "cell with a vacant cell name ('-' for full board). The next turn uses the accepted food.",
              owner="Host game I/O", checks=(STRUCT + "test_arcade_food_projection_survives_turn",)),
    bank.at("memory.input", "put", "Observe the delivery (key, symbol) before encoding. After observes the installed "
            "entry and post-write bank used by the program.", checks=(DELIVERY_CODEC, DELIVERY)),
    bank.at("python.memory_encode", "encode", "Observe the delivery symbol before encoding. After may replace the finite "
            "dense CPU float32 payload of the bank width. The enclosing put writes that payload.", checks=(DELIVERY_CODEC, DELIVERY)),
    bank.at("memory.for", "for", "Observe original key order before the loop and its final bindings and bank after it."),
    bank.at("memory.for", "iteration", "Observe the original key before the iteration. After may replace it with a valid "
            "address for the loop variable. LAST still resolves against the original collection."),
    bank.at("memory.read", "read", "Before may replace the valid resolved address. After may replace the entry for the "
            "binding, preserving key, presence, payload shape and the exact absent marker. The stored bank is separate."),
    bank.at("memory.write", "write", "Before may replace (address, finite dense CPU float32 payload). After observes "
            "the routed entry and updated bank, including presence for a stored marker."),
    bank.at("memory.clear", "clear", "Before may replace the resolved address. After observes the routed entry and bank. "
            "A successful clear installs the absent marker and preserves earlier snapshots."),
    bank.at("python.memory_routes", "route", "Observe (opcode, key) before stock routing and (slot bus, opcode bus, "
            "margins) after it. Pass these actual buses into apply once.", owner="Qwen address/opcode router"),
    bank.at("python.apply_routed_memory", "apply", "Before observes (slot bus, opcode bus, payload). Only a requested "
            "and routed write admits a replacement tuple preserving both buses exactly. After observes the actual "
            "(bank, payload, present) from the tensor transition.", owner="Tensor memory port", checks=(BANK, DELIVERY_CODEC)),
    bank.at("memory.value", "value", "Before may replace the source entry subject to the read entry invariants. After "
            "may replace its extracted finite payload. Bind the effective vector."),
    bank.at("memory.bind", "bind", "Before and after may replace a compatible finite payload. The destination keeps "
            "the adopted vector when the source binding or the handler's tensor changes."),
    bank.at("memory.emit", "emit", "Before and after may replace the entry subject to the read entry invariants. Append "
            "the effective entry as a snapshot even on a later clear."),
    bank.at("python.memory_decode", "decode", "Observe the emitted payload before decoding. After may replace the string "
            "published for this entry. Key, presence and persisted bank survive decoding.", checks=(DELIVERY_CODEC, DELIVERY)),
    *(clock.at("counters." + op, op, "Before may replace the two unsigned decimal words at their current widths. "
               "After may replace (widened words, pointer bits) with one hot bit at a legal destination for this "
               "instruction. The next clock and halt test consume that successor.") for op in ("inc", "decjz")),
    clock.at("counters.inc", "cell", "On each wired cell call, before may replace (digit, direction, carry) with "
             "the wired direction fixed. After may replace (digit, outgoing bit). The next digit uses that bit.",
             checks=(CLOCK, LIVE + "test_counter_cell_lends_base_before_real_increment")),
    *(clock.at("counters.halt", op, "Observe the same clock row before and after with the two padded words, pointer "
               "and halt flag. Yield it once. At halt or the cap the generator ends.",
               checks=(CLOCK, STRUCT + "test_counter_generator_rechecks_registration_on_resume"))
      for op in ("halt", "observe")),
    clock.at("counters.halt", "halt", "On a direct tick at the halt label, instruction.args is empty. Before may "
             "replace the two same-width words. After may replace the widened words with the pointer still on halt. "
             "The ordinary execute generator instead stops after observing its terminal row.",
             checks=("test_operation_contracts.BoundaryTests.test_direct_halt_tick_and_terminal_observation",)),
)
