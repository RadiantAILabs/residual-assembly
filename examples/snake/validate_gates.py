"""Execute the published Snake tick using an unmodified Qwen checkpoint as a NOR."""
import argparse
import itertools
import json
import time
from pathlib import Path

import torch

from residual_assembly.backends.qwen35.arcade import ArcadeGame, FrozenLogic, cell_name
from residual_assembly.compiler import build_plan, compile_program


def record(stage, **values):
    print(json.dumps(dict(stage=stage, **values)), flush=True)


def qualify(logic):
    pairs = list(itertools.product(range(2), repeat=2))
    for rails in ("DIJ", "KMD", "DII"):
        scores = logic.scores(pairs, rails)
        expected = [int(rails[a] == rails[2 if b else 0]) for a, b in pairs]
        record("gate", rails=rails, pairs=pairs, scores=scores.tolist(), expected=expected)
        if rails != "DII":  # The reused-symbol control is diagnostic only.
            assert scores.argmax(1).tolist() == expected and (scores[:, 0] != scores[:, 1]).all()
    left, center, right = torch.tensor(list(itertools.product(range(2), repeat=3))).bool().T
    n = logic.nor
    def rule(l, c, r):
        u, b, v = n(c, r), n(l, l), n(c, c)
        both = n(b, v)
        return n(u, n(n(both, both), n(r, r)))
    out = rule(left, center, right).int().tolist()
    record("rule110", observed=out)
    assert out == [0, 1, 1, 1, 0, 1, 1, 0]
    ring = torch.tensor([0, 0, 1, 1, 0]).bool()
    expected = ring.clone()
    for tick in range(3):
        ring = rule(ring.roll(1), ring, ring.roll(-1))
        l, c, r = expected.roll(1), expected, expected.roll(-1)
        expected = (c | r) & ~(l & c & r)
        record("ring", tick=tick + 1, bits=ring.int().tolist())
        assert torch.equal(ring, expected)
    # Counterfactual intervention on the external readout wire of an AND
    # circuit. Keep its second-stage wiring and right input identical.
    first = n(False, False)
    donor = n(True, True)
    second = n(True, True)
    natural, patched, sham = (n(x, second).item() for x in (first, donor, first))
    record("wire_interchange", natural=natural, patched=patched, sham=sham)
    assert (natural, patched, sham) == (False, True, False)
    for name, expected in (("and", left & center), ("or", left | center),
                           ("xor", left ^ center), ("mux", torch.where(left, center, right))):
        assert torch.equal(logic.gate(name, left, center, right), expected)
    record("derived_gates", passed=32)
    dest = torch.eye(255, dtype=torch.bool)
    for offset in (0, 1):
        grow = logic.any_rows(logic.gate("and", dest, dest.roll(offset, 1)))
        record("pickup", offset=offset, positive=int(grow.sum()), tested=len(grow))
        assert (grow == (offset == 0)).all()


def games(logic, program):
    instructions = build_plan(compile_program(program))["instructions"]
    snake = [cell_name(y*15+x) for y in range(17)
             for x in (range(15) if y % 2 == 0 else reversed(range(15)))]
    # Expected outcomes are consulted only after ArcadeGame returns.
    cases = [
        ("feedback", "f9 g9 h9", "R", "k9", [
            ("L", "MOVE", "g9 h9 i9"), ("U", "MOVE", "h9 i9 i8"),
            ("L", "MOVE", "i9 i8 h8")]),
        ("pickup", "f9 g9 h9", "R", "i9", [("R", "GROW", "f9 g9 h9 i9")]),
        ("wall", "m17 n17 o17", "R", "a1", [("R", "DEAD", "m17 n17 o17")]),
        ("body", "d3 c3 c2 b2 b3", "D", "a1", [("R", "DEAD", "d3 c3 c2 b2 b3")]),
        ("tail", "c2 c3 b3 b2", "U", "a1", [("R", "MOVE", "c3 b3 b2 c2")]),
        ("win", " ".join(snake[:-1]), "R", snake[-1], [("R", "WINS", " ".join(snake))]),
    ]
    for name, body, heading, food, steps in cases:
        game = ArcadeGame(logic, f"15 17\n{body}\n{heading}\n{food}\n", instructions)
        for key, event, expected_body in steps:
            start, calls = time.monotonic(), logic.calls
            observed = game.turn(key)["state"]
            record("tick", case=name, key=key, observed=observed, seconds=time.monotonic()-start,
                   forwards=logic.calls-calls)
            assert observed["event"] == event and observed["body"] == expected_body.split()
            assert observed["heading"] == (heading if {heading, key} in ({"L", "R"}, {"U", "D"}) else key)
            assert game.closed == (event in ("DEAD", "WINS"))
            if event == "GROW":
                assert observed["food"] not in observed["body"] and observed["food"] != "-"
            else:
                assert observed["food"] == ("-" if event == "WINS" else food)
            heading = observed["heading"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("program", type=Path)
    args = parser.parse_args()
    logic = FrozenLogic(args.checkpoint)
    record("setup", torch=torch.__version__, checkpoint=args.checkpoint, layers=len(logic.types),
           threads=torch.get_num_threads(), layer=19, head=12)
    qualify(logic)
    games(logic, args.program)
    record("complete", forwards=logic.calls)


if __name__ == "__main__":
    main()
