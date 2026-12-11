"""Dataflow, plan integrity and backwards compatibility through the public compiler."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from residual_assembly.compiler import build_plan, load_plan
from residual_assembly.compiler.composition_plan import parse


PROGRAM = """\
target qwen.compose
generate first from input.tokens for 1:
    capture attention block[3].head[2] at decision 0 as focus
    capture final_norm at decision 0 as donor
    emit tokens as a
generate second from prompt_argmax(focus) + a + a for 2:
    replace final_norm at decision 1 from donor
    emit tokens as b
generate third from input.tokens for 1:
    emit tokens as c
generate sibling from prompt_argmax(focus) + a + a for 1:
    emit tokens as d
generate other from a + a + prompt_argmax(focus) for 1:
    emit tokens as e
generate join from c + b + d + e for 1:
    emit tokens as f
"""


class ScheduleTests(unittest.TestCase):
    def test_exact_reads_forks_and_lifetimes(self):
        schedule = build_plan(parse(PROGRAM))["schedule"]
        self.assertEqual(schedule["waves"], [[0, 2], [1, 3, 4], [5]])
        self.assertEqual(schedule["dispatch_groups"], [[0], [1, 2, 3, 4], [5]])
        self.assertEqual([f["calls"] for f in schedule["same_prompt_forks"]], [[1, 3]])
        self.assertEqual(schedule["nodes"][1]["reads"], [
            dict(artifact="focus", op="prompt_argmax", prompt_term=0),
            dict(artifact="a", op="tokens", prompt_term=1),
            dict(artifact="a", op="tokens", prompt_term=2),
            dict(artifact="donor", op="replace", decision=1, site="final_norm"),
        ])
        self.assertEqual(schedule["artifacts"]["focus"], dict(
            kind="attention", producer=0, block=3, head=2, decision=0, consumers=[1, 3, 4],
            last_use_wave=1, last_use_group=1))
        self.assertEqual(schedule["artifacts"]["c"]["last_use_wave"], 2)
        self.assertEqual(schedule["nodes"][5]["requires"], [1, 2, 3, 4])

    def test_old_plan_and_stale_new_plans(self):
        config = parse(PROGRAM)
        old = dict(format="ra.composition/1", target="Qwen3.5-4B-Base/generation-composition-v1",
                   operands=config, emit="full-vocabulary greedy until EOS or the call budget",
                   final_norm="BF16[2560] after 32 blocks and final RMSNorm, before vocabulary projection")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "program.tqc"
            path.write_text(json.dumps(old))
            self.assertEqual(load_plan(path), config)
            new = build_plan(config)
            for key, value in (("waves", [[0, 1, 2, 3, 4, 5]]), ("same_prompt_forks", []),
                               ("waves", [[False, 2], [1, 3, 4], [5]])):
                stale = copy.deepcopy(new)
                stale["schedule"][key] = value
                path.write_text(json.dumps(stale))
                with self.assertRaisesRegex(ValueError, "compiled generation composition"):
                    load_plan(path)
            # A valid change in the program must invalidate derived metadata.
            new["operands"]["generations"][3]["prompt"].reverse()
            path.write_text(json.dumps(new))
            with self.assertRaisesRegex(ValueError, "compiled generation composition"):
                load_plan(path)
