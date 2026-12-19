"""Bit-parallel Snake on external board registers, using a compiled Qwen logic unit."""
import itertools
import secrets

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from .board_runtime import _Stages, _like, _observing

WIDTH, HEIGHT = 15, 17
KEYS = "UDLR"
GATES = ("and", "or", "xor", "mux")
BITS = 8  # Cell age and length cover 0..255.


class Logic:
    """The host wires three operand bits. One Qwen MLP computes the requested gate."""

    @torch.no_grad()
    def __init__(self):
        config = Qwen3_5TextConfig(
            hidden_size=32, head_dim=32, num_attention_heads=1, num_key_value_heads=1,
            intermediate_size=32, num_hidden_layers=1, layer_types=["full_attention"],
            vocab_size=2, tie_word_embeddings=False, attn_implementation="eager",
        )
        self.model = Qwen3_5ForCausalLM(config).eval().requires_grad_(False)
        for p in self.model.parameters():
            p.zero_()
        # Input lanes: three signed booleans, four opcode lanes, and a constant.
        # Three matching bits and the active opcode clear the 3.5 threshold.
        mlp = self.model.model.layers[0].mlp
        row = 0
        for op, name in enumerate(GATES):
            for bits in itertools.product((0, 1), repeat=3):
                a, b, c = bits
                result = {"and": a & b, "or": a | b, "xor": a ^ b, "mux": b if a else c}[name]
                mlp.gate_proj.weight[row, :3] = torch.tensor(bits) * 16 - 8
                mlp.gate_proj.weight[row, 3 + op] = 8
                mlp.gate_proj.weight[row, 7] = -28
                mlp.up_proj.weight[row, 7] = 1
                mlp.down_proj.weight[8 + result, row] = 1
                row += 1
        self.model.lm_head.weight[0, 8] = self.model.lm_head.weight[1, 9] = 1

    @torch.inference_mode()
    def gate(self, op, a, b=False, c=False):
        args = torch.broadcast_tensors(*(torch.as_tensor(x, dtype=torch.bool) for x in (a,b,c)))
        shape = args[0].shape
        wires = torch.zeros(args[0].numel(), 1, 32)
        wires[:, 0, :3] = torch.stack(args, dim=-1).reshape(-1, 3).float() * 2 - 1
        wires[:, 0, 3 + GATES.index(op)] = 1
        wires[:, 0, 7] = 1
        return self.model(inputs_embeds=wires, use_cache=False).logits.argmax(-1).bool().reshape(shape)

    def any(self, bits):
        bits = bits.flatten()
        while len(bits) > 1:
            if len(bits) % 2:
                bits = torch.cat((bits, torch.zeros(1, dtype=torch.bool)))
            bits = self.gate("or", bits[::2], bits[1::2])
        return bits[0]


class FrozenLogic:
    """Digitize L19H12 attention on two fixed symbol rails. No cached gate answers."""

    def __init__(self, checkpoint):
        tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.ids = {}
        for s in "DIJKM:01\n":
            ids = tok.encode(s, add_special_tokens=False)
            assert len(ids) == 1
            self.ids[s] = ids[0]
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
        ).eval().requires_grad_(False)
        self.types = self.model.config.get_text_config().layer_types
        self.calls = 0

    @torch.inference_mode()
    def scores(self, pairs, rails="DIJ"):
        rows = []
        for left, right in pairs:
            a, b = rails[int(left)], rails[2 if right else 0]
            rows.append([self.ids[x] for x in (a, ":", "0", "\n", b, ":", "1", "\n", a, ":")])
        result = self.model.model(torch.tensor(rows), use_cache=False, output_attentions=True)
        weights = [w for w in result.attentions if w is not None]
        assert len(weights) == self.types.count("full_attention") and self.types[19] == "full_attention"
        attention = weights[self.types[:19].count("full_attention")]
        self.calls += 1
        return attention[:, 12, 8, [1, 5]].float()

    def nor(self, a, b):
        a, b = torch.broadcast_tensors(torch.as_tensor(a).bool(), torch.as_tensor(b).bool())
        pairs = torch.stack([a.flatten(), b.flatten()], dim=1)
        # Coalesce identical input rows within this call. Each distinct row goes
        # through the frozen model again on every invocation, including feedback.
        unique, inverse = torch.unique(pairs.to(torch.uint8), dim=0, return_inverse=True)
        scores = self.scores(unique.tolist())
        if torch.any(scores[:, 0] == scores[:, 1]):
            raise ValueError("Attention tie in NOR")
        return scores.argmax(1).bool()[inverse].reshape(a.shape)

    def gate(self, op, a, b=False, c=False):
        nor = self.nor
        if op == "and":
            return nor(nor(a, a), nor(b, b))
        if op == "or":
            v = nor(a, b)
            return nor(v, v)
        if op == "xor":
            v = nor(a, b)
            same = nor(nor(a, v), nor(b, v))
            return nor(same, same)
        if op == "mux":
            return self.select(a, b, c)
        raise ValueError(op)

    def select(self, cond, yes, no):
        # (cond OR no) AND ((NOT cond) OR yes)
        return self.nor(self.nor(cond, no), self.nor(self.nor(cond, cond), yes))

    def any(self, bits):
        return self.any_rows(bits.reshape(1, -1))[0]

    def any_rows(self, bits):
        while bits.shape[1] > 1:
            if bits.shape[1] % 2:
                bits = torch.nn.functional.pad(bits, (0, 1))
            bits = self.gate("or", bits[:, ::2], bits[:, 1::2])
        return bits[:, 0]


def load_logic(checkpoint=None):
    """Use the compact gate unit by default or read NOR from a frozen checkpoint."""
    return Logic() if checkpoint is None else FrozenLogic(checkpoint)


def cell_name(index):
    return chr(97 + index % WIDTH) + str(1 + index // WIDTH)


def uniform_food(occupied):
    vacant = [i for i, value in enumerate(occupied.flatten().tolist()) if not value]
    return cell_name(secrets.choice(vacant)) if vacant else "-"


def initial_board(layout):
    layouts = {"full": ["f9","g9","h9"], "pickup": ["f9","g9","h9"],
               "empty": ["f9","g9","h9"], "bend": ["e3","d3","c3","b3","b2","c2"]}
    body = layouts[layout]
    food = {"pickup":"i9", "bend":"d2"}.get(layout)
    if food is None:
        food = uniform_food(torch.tensor([cell_name(i) in body for i in range(WIDTH * HEIGHT)]))
    return f"{WIDTH} {HEIGHT}\n{' '.join(body)}\nR\n{food}\n"


def mask(cell):
    return torch.tensor([cell_name(i) == cell for i in range(WIDTH * HEIGHT)]).reshape(HEIGHT, WIDTH)


def shifts(head):
    # Fixed physical neighbor wires. Padding supplies a blank outside each edge.
    padded = torch.nn.functional.pad(head, (1,1,1,1))
    return (padded[2:,1:-1], padded[:-2,1:-1], padded[1:-1,2:], padded[1:-1,:-2])


def reduce_planes(logic, op, planes):
    result = planes[0]
    for plane in planes[1:]:
        result = logic.gate(op, result, plane)
    return result


def ripple(logic, planes, flag, subtract=False):
    result = []
    for plane in planes:
        result.append(logic.gate("xor", plane, flag))
        propagate = logic.gate("xor", plane, True) if subtract else plane
        flag = logic.gate("and", propagate, flag)
    return torch.stack(result)


def run_tick(logic, instructions, registers, *, _stages=None, _clock=0):
    """Evaluate the plan over bit tensors. Wiring changes layout, gates compute bit values."""
    def shift(head, direction):
        lanes = logic.gate("and", direction[:, None, None], torch.stack(shifts(head)))
        return reduce_planes(logic, "or", lanes)

    operations = {
        "and": lambda a, b: logic.gate("and", a, b),
        "or": lambda a, b: logic.gate("or", a, b),
        "xor": lambda a, b: logic.gate("xor", a, b),
        "not": lambda a: logic.gate("xor", a, True),
        "choose": lambda c, a, b: logic.gate("mux", c, a, b),
        "opposite": lambda d: d[[1, 0, 3, 2]],
        "shift": shift,
        "any_bit": logic.any,
        "all_bits": lambda word: reduce_planes(logic, "and", word),
        "bits_set": lambda planes: reduce_planes(logic, "or", planes),
        "high_bits_set": lambda planes: reduce_planes(logic, "or", planes[1:]),
        "increment_if": lambda word, flag: ripple(logic, word, flag),
        "decrement_if": lambda word, flag: ripple(logic, word, flag, subtract=True),
        "spread": lambda word: word[:, None, None].expand(-1, HEIGHT, WIDTH),
    }

    def evaluate(expr):
        if isinstance(expr, str):
            return registers[expr]
        op, *args = expr
        return operations[op](*(evaluate(arg) for arg in args))

    stages = _stages
    if stages is None and _observing():
        stages = _Stages("qwen.grid", registers, model=getattr(logic, "model", None))
    if stages is None:
        for name, expr in instructions:
            registers[name] = evaluate(expr)
        return registers

    # Publish assignments to a caller-supplied register file together. A
    # rejected expression or late projection leaves the file at tick entry.
    destination = registers
    registers = dict(registers)
    state = dict(registers=registers, clock=_clock)

    def expression(expr, path):
        if isinstance(expr, str):
            return registers[expr]
        op, *args = expr
        values = tuple(expression(arg, (*path, index)) for index, arg in enumerate(args))
        desc = dict(op=op, destination=name, expression=expr, path=path)
        with stages.open(pc, op, state, desc) as port:
            values = stages.send(port, "before", values, lambda v: isinstance(v, tuple) and
                                 len(v) == len(values) and all(_register(arg, x, y)
                                 for arg, x, y in zip(args, v, values)))
            result = operations[op](*values)
            return stages.send(port, "after", result, lambda v: _like(v, result), {"operands": values})

    for pc, (name, expr) in enumerate(instructions):
        with stages.open(pc, "assign", state, dict(op="assign", destination=name, expression=expr)) as port:
            stages.send(port, "before", expr)
            result = expression(expr, ())
            registers[name] = stages.send(port, "after", result, lambda v: _register(name, v, result))
    destination.update(registers)
    return destination


def _register(name, value, original):
    if not _like(value, original):
        return False
    if name in ("heading", "requested", "next_heading", "head", "next_head"):
        return value.count_nonzero().item() == 1
    return True


def _validate_successor(registers, cells, body):
    length = sum(int(bit) << i for i, bit in enumerate(registers["next_length"]))
    ages = sorted(age for age in cells if age)
    heads = registers["next_head"].flatten().nonzero().flatten().tolist()
    if (not body or ages != list(range(1, length + 1)) or len(heads) != 1
            or cells[heads[0]] != length or int(registers["next_heading"].sum()) != 1):
        raise ValueError("Projected arcade registers must describe one headed, ordered body and its length")


class ArcadeGame:

    def __init__(self, logic, board, instructions, *, _request=None):
        self._opening = board
        self._request = _request
        self._clock = 0
        self.instructions = instructions
        self.logic = logic
        size, body, heading, self.food = board.splitlines()
        body = body.split()
        valid_cells = {cell_name(i) for i in range(WIDTH * HEIGHT)}
        if (size != f"{WIDTH} {HEIGHT}" or not body or len(set(body)) != len(body)
                or not set(body) <= valid_cells or heading not in tuple(KEYS)
                or (self.food != "-" and (self.food not in valid_cells or self.food in body))):
            raise ValueError("Expected a 15x17 board with distinct body cells, heading and vacant food cell")
        self.heading = torch.tensor([k == heading for k in KEYS])
        self.head = mask(body[-1])
        ages = torch.zeros(HEIGHT, WIDTH, dtype=torch.int32)
        for age, cell in enumerate(body, 1):
            ages[mask(cell)] = age
        self.age = torch.stack([((ages >> b) & 1).bool() for b in range(BITS)])
        self.length = torch.tensor([bool(len(body) & (1 << b)) for b in range(BITS)])
        self.closed = False

    def turn(self, key):
        if self.closed or key not in tuple(KEYS):
            raise ValueError("Game ended or invalid arrow")
        inputs = {"requested": torch.tensor([k == key for k in KEYS]),
                  "heading": self.heading, "head": self.head, "food": mask(self.food),
                  "length": self.length, "ages": self.age}
        if _observing():
            request = self._request if self._request is not None else dict(board=self._opening, key=key)
            stages = _Stages("qwen.grid", request, model=getattr(self.logic, "model", None))
            state = dict(registers=inputs, clock=self._clock, key=key, food=self.food)
            with stages.open(self._clock, "tick", state) as port:
                inputs["requested"] = stages.send(port, "before", inputs["requested"],
                                                  lambda v: _register("requested", v, inputs["requested"]))
                registers = run_tick(self.logic, self.instructions, inputs, _stages=stages, _clock=self._clock)
                result = self._render(registers, stages)
                stages.send(port, "after", result, details={"registers": registers})
        else:
            registers = run_tick(self.logic, self.instructions, inputs)
            result = self._render(registers, None)
        self.heading, self.head = registers["next_heading"], registers["next_head"]
        self.length, self.age = registers["next_length"], registers["next_ages"]
        self.food, self.closed = result["state"]["food"], result["closed"]
        self._clock += 1
        return result

    def _render(self, registers, stages):
        dead, full, grow = registers["dead"], registers["win"], registers["grow"]
        # The I/O layer decodes model registers and supplies external random food.
        values = sum(plane.int() << i for i, plane in enumerate(registers["next_ages"]))
        cells = values.flatten().tolist()
        body = [cell_name(i) for i in sorted(range(len(cells)), key=cells.__getitem__) if cells[i]]
        if stages and stages.changed:
            _validate_successor(registers, cells, body)
        event = "DEAD" if dead else "WINS" if full else "GROW" if grow else "MOVE"
        food = self.food
        if event in ("GROW", "WINS"):
            if stages:
                vacant = {cell_name(i) for i, age in enumerate(cells) if not age}
                food = stages.call(self._clock, "spawn_food", dict(registers=registers, clock=self._clock),
                                   values, uniform_food,
                                   after=lambda v: isinstance(v, str) and v in (vacant or {"-"}))
            else:
                food = uniform_food(values)
        elif stages and stages.changed and food in body:
            raise ValueError("Projected arcade registers leave food on the body")
        closed = event in ("DEAD", "WINS")
        heading = KEYS[registers["next_heading"].int().argmax().item()]
        state = dict(event=event, heading=heading, body=body, food=food)
        return dict(state=state, closed=closed, text=f"{event} | {heading} | {body[-1]} | {food}")


def replay(instructions, text, checkpoint=None):
    """Read a four-line opening board followed by one steering key per turn."""
    lines = text.splitlines()
    if len(lines) < 5 or any(key not in tuple(KEYS) for key in lines[4:]):
        raise ValueError("Expected four board lines followed by one U/D/L/R key per line")
    game = ArcadeGame(load_logic(checkpoint), "\n".join(lines[:4]), instructions, _request=text)
    for key in lines[4:]:
        yield game.turn(key)
        if game.closed:
            break
