"""Checks for compiled logic, edge movement, food placement and the last pickup."""
import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from residual_assembly.compiler.grid_tick_plan import build
from residual_assembly.compiler import compile_program

from residual_assembly.backends.qwen35.arcade import ArcadeGame, GATES, HEIGHT, Logic, WIDTH, cell_name, initial_board

SOURCE = Path(__file__).with_name("snake.ra")


class ArcadeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.logic = Logic()
        cls.instructions = build(compile_program(SOURCE))["instructions"]

    def test_logic(self):
        for a, b, c in itertools.product((False, True), repeat=3):
            expected = (a and b, a or b, a != b, b if a else c)
            for op, result in zip(GATES, expected):
                self.assertEqual(self.logic.gate(op, a, b, c).item(), result)

    def test_spawn_and_pickup(self):
        with patch("residual_assembly.backends.qwen35.arcade.secrets.choice", side_effect=lambda options: options[-1]) as choose:
            _, body, _, food = initial_board("full").splitlines()
            self.assertEqual(food, "o17")
            self.assertEqual(set(choose.call_args.args[0]),
                             {i for i in range(255) if cell_name(i) not in body.split()})
            game = ArcadeGame(self.logic, initial_board("pickup"), self.instructions)
            result = game.turn("L")["state"]  # Reversing into the neck continues right.
            self.assertEqual(result["event"], "GROW")
            self.assertEqual(result["body"], ["f9", "g9", "h9", "i9"])
            self.assertEqual(result["food"], "o17")
            self.assertEqual(len(choose.call_args.args[0]), 251)
            self.assertEqual(game.turn("D")["state"]["food"], "o17")

    def test_source_edit_changes_death_rule(self):
        lines = compile_program(SOURCE)["grid_tick_source"]
        alternate = ["dead = grow" if line.startswith("dead =") else line for line in lines]
        instructions = build({"grid_tick_source": alternate})["instructions"]
        game = ArcadeGame(self.logic, "15 17\nf9 g9 h9\nR\ni9\n", instructions)
        result = game.turn("R")
        self.assertEqual(result["state"]["event"], "DEAD")
        self.assertEqual(result["state"]["body"], ["f9", "g9", "h9"])

    def test_wall_tail_and_body(self):
        cases = (
            ("m17 n17 o17", "R", "R", "DEAD", "o17"),
            ("c2 c3 b3 b2", "U", "R", "MOVE", "c2"),
            ("d3 c3 c2 b2 b3", "D", "R", "DEAD", "b3"),
        )
        for body, heading, key, event, head in cases:
            game = ArcadeGame(self.logic, f"15 17\n{body}\n{heading}\na1\n", self.instructions)
            state = game.turn(key)["state"]
            self.assertEqual((state["event"], state["body"][-1]), (event, head))

    def test_full_board(self):
        path = [cell_name(y*WIDTH+x) for y in range(HEIGHT)
                for x in (range(WIDTH) if y % 2 == 0 else reversed(range(WIDTH)))]
        game = ArcadeGame(self.logic, f"15 17\n{' '.join(path[:-1])}\nR\n{path[-1]}\n", self.instructions)
        state = game.turn("R")["state"]
        self.assertTrue(game.closed)
        self.assertEqual((state["event"],state["food"],state["body"]), ("WINS","-",path))


if __name__ == "__main__":
    unittest.main()
