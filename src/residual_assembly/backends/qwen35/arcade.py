"""Bit-parallel Snake on external board registers, using a compiled Qwen logic unit."""
import itertools
import secrets

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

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


def run_tick(logic, instructions, registers):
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

    for name, expr in instructions:
        registers[name] = evaluate(expr)
    return registers


class ArcadeGame:

    def __init__(self, logic, board, instructions):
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
        registers = run_tick(self.logic, self.instructions, {
            "requested": torch.tensor([k == key for k in KEYS]),
            "heading": self.heading, "head": self.head, "food": mask(self.food),
            "length": self.length, "ages": self.age,
        })
        self.heading, self.head = registers["next_heading"], registers["next_head"]
        self.length, self.age = registers["next_length"], registers["next_ages"]
        dead, full, grow = registers["dead"], registers["win"], registers["grow"]
        # The I/O layer decodes model registers and supplies external random food.
        values = sum(plane.int() << i for i, plane in enumerate(self.age))
        cells = values.flatten().tolist()
        body = [cell_name(i) for i in sorted(range(len(cells)), key=cells.__getitem__) if cells[i]]
        event = "DEAD" if dead else "WINS" if full else "GROW" if grow else "MOVE"
        if event in ("GROW","WINS"):
            self.food = uniform_food(values)
        self.closed = event in ("DEAD","WINS")
        heading = KEYS[self.heading.int().argmax().item()]
        state = dict(event=event, heading=heading, body=body, food=self.food)
        return dict(state=state, closed=self.closed, text=f"{event} | {heading} | {body[-1]} | {self.food}")


def replay(instructions, text, checkpoint=None):
    """Read a four-line opening board followed by one steering key per turn."""
    lines = text.splitlines()
    if len(lines) < 5 or any(key not in tuple(KEYS) for key in lines[4:]):
        raise ValueError("Expected four board lines followed by one U/D/L/R key per line")
    game = ArcadeGame(load_logic(checkpoint), "\n".join(lines[:4]), instructions)
    for key in lines[4:]:
        yield game.turn(key)
        if game.closed:
            break
