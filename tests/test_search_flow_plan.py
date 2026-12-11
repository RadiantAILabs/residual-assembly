"""Model-free source, control-flow and serialized-plan checks for qwen.search."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan, search_plan


PROGRAM = r'''target qwen.search
ground subject = "Which subject?"
read cue = "Which note?" using subject by "cue for {subject}"
check v = "{subject} uses \"café #3\"." against cue  # check the selected note
retry cue if v is insufficient up to 2
if cue is invalid goto failed
if cue is empty goto failed
if v is contradicted goto verdict
read other = "What else supports this?" using subject, cue from unread
collect refs = cue.span, other, cue, cue.span
check joint = "{subject} uses {cue}." against refs
if joint is insufficient goto evidence
write answer = "Quote the {selected} café cue." from refs
return answer
evidence: # this edge carries refs
return refs
verdict:
return v
failed:
return subject
'''
STEPS = [
    dict(op="ground", name="subject", question="Which subject?"),
    dict(op="read", name="cue", question="Which note?", using=["subject"], mode="relation",
         key="cue for {subject}"),
    dict(op="check", name="v", claim='{subject} uses "café #3".', source="cue"),
    dict(op="retry", read="cue", check="v", state="insufficient", limit=2),
    dict(op="if", ref="cue", state="invalid", label="failed"),
    dict(op="if", ref="cue", state="empty", label="failed"),
    dict(op="if", ref="v", state="contradicted", label="verdict"),
    dict(op="read", name="other", question="What else supports this?", using=["subject", "cue"], mode="unread"),
    dict(op="collect", name="refs", sources=["cue.span", "other", "cue", "cue.span"]),
    dict(op="check", name="joint", claim="{subject} uses {cue}.", source="refs"),
    dict(op="if", ref="joint", state="insufficient", label="evidence"),
    dict(op="write", name="answer", instruction="Quote the {selected} café cue.", source="refs"),
    dict(op="return", name="answer"),
    dict(op="label", label="evidence"),
    dict(op="return", name="refs"),
    dict(op="label", label="verdict"),
    dict(op="return", name="v"),
    dict(op="label", label="failed"),
    dict(op="return", name="subject"),
]
PAIR = 'read r = "Evidence?"\ncheck v = "Claim." against r\n'


def parse(body):
    return search_plan.parse("target qwen.search\n" + body)


class SearchFlowPlanTests(unittest.TestCase):
    def test_exact_steps_and_portable_plan_roundtrip(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "flow.ra"
            source.write_text(PROGRAM, encoding="utf-8")
            config = compile_program(source)
            self.assertEqual(config, {"search_steps": STEPS})
            plan = build_plan(config)
            self.assertEqual(plan, {"format": "ra.search/1", "target": "qwen.search", "operands": config})
            compiled = source.with_suffix(".tqc")
            compiled.write_text(json.dumps(plan), encoding="utf-8")
            self.assertEqual(load_plan(compiled), config)

    def test_verdict_and_read_state_domains(self):
        for ref, states in (("r", ("empty", "invalid", "ok")), ("v", ("supported", "contradicted", "insufficient"))):
            for state in states:
                with self.subTest(ref=ref, state=state):
                    parse(PAIR + f"if {ref} is {state} goto done\nreturn r\ndone:\nreturn v")
        for ref, state in (("r", "supported"), ("v", "ok"), ("r", "missing"), ("v", "unknown")):
            with self.subTest(ref=ref, state=state), self.assertRaises(ValueError):
                parse(PAIR + f"if {ref} is {state} goto done\nreturn r\ndone:\nreturn v")

    def test_joins_require_every_predecessor(self):
        prefix = PAIR + 'if r is empty goto join\nread part = "Which part?"\n'
        for edges in ("", "if v is supported goto join\nreturn r\n"):
            for consumer in (
                "return part", 'read more = "Which?" using part\nreturn more',
                'check other = "{part}" against r\nreturn other',
                'check other = "Claim" against part\nreturn other',
                "collect refs = part.span\nreturn refs",
                "if part is ok goto end\nreturn r\nend:\nreturn v",
            ):
                with self.subTest(edges=edges, consumer=consumer), self.assertRaisesRegex(ValueError, "every path"):
                    parse(prefix + edges + "join:\n" + consumer)
        with self.assertRaisesRegex(ValueError, "every path"):
            parse(PAIR + 'if v is supported goto join\ncollect refs = r\njoin:\n'
                         'write a = "Quote" from refs\nreturn a')

    def test_conditional_definitions_and_early_returns(self):
        # The part is bound on both paths that reach 'used'. The empty arm returns separately.
        config = parse(PAIR + '''if r is empty goto empty
read part = "Which part?"
if v is supported goto used
ground unused = "What was requested?"
used:
collect refs = part.span
return refs
empty:
return v''')
        self.assertEqual(config["search_steps"][-4], dict(op="collect", name="refs", sources=["part.span"]))
        # A conditional definition may be unused after the join.
        parse(PAIR + 'if v is supported goto end\ncollect optional = r\nend:\nreturn v')

    def test_forward_control_and_termination(self):
        for tail in (
            "again:\nif r is ok goto again\nreturn r",
            "old:\nif r is ok goto new\nreturn v\nnew:\nif v is supported goto old\nreturn v",
            "goto done\ndone:\nreturn v", "if r is ok goto missing\nreturn v",
            "if r is ok goto done\nreturn v\ndone:", "if r is ok goto done\ndone:\ndone:\nreturn v",
            "return v\nunused:\nreturn r", 'return v\nground extra = "After return"\nreturn extra',
        ):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                parse(PAIR + tail)

    def test_references_are_typed_even_when_the_result_is_unused(self):
        prefix = 'ground subject = "Who?"\n' + PAIR + 'collect refs = r\nwrite a = "Summarize" from refs\n'
        for line in (
            'check x = "Claim" against subject', 'check x = "Claim" against v',
            'check x = "Claim" against a', 'check x = "{refs}" against r',
            'check x = "{x}" against r', 'check x = "{later}" against r',
            'collect x = a', 'collect x = subject.span', 'collect x = refs', 'collect x = later',
            'collect x = v.span', 'write x = "Quote" from r', 'write x = "Quote" from later',
            'read x = "Detail?" using refs', 'read x = "Detail?" using r by "{subject}"',
            'if a is ok goto end', 'if refs is supported goto end', 'if subject is invalid goto end',
            'if later is ok goto end', 'ground r = "Duplicate"', 'collect r = r',
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse(prefix + line + '\nread later = "Next?"\nend:\nreturn subject')
        # Returning on one arm does not make an artifact name available to redefine.
        with self.assertRaisesRegex(ValueError, "Duplicate search artifact"):
            parse(PAIR + 'if r is ok goto choose\ncollect x = r\nreturn x\nchoose:\nread x = "Other?"\nreturn x')

    def test_claim_and_relation_template_scopes(self):
        parse(PAIR + '''collect refs = r, r, r.span
write summary = "Summarize" from refs
check joint = "{r} {v} {summary} {r}" against refs
read other = "Where?" using joint, summary by "{summary} {joint}"
return joint''')
        for ref in ("{r.span}", "{r[0]}", "{r!r}", "{r:>2}", "{{r}}", "{r", "r}", "{}", "{0}", "{r()}"):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                parse(PAIR + f'check joint = "{ref}" against r\nreturn v')

    def test_positive_bounded_retry_requires_its_immediate_read_and_check(self):
        for limit in (1, 2, 100):
            for state in ("insufficient", "contradicted", "supported"):
                with self.subTest(limit=limit, state=state):
                    config = parse(PAIR + f"retry r if v is {state} up to {limit}\nreturn v")
                    self.assertEqual(config["search_steps"][2]["limit"], limit)
        retry = "retry r if v is insufficient up to 2\n"
        for prefix, suffix in (
            ("", retry), ('read r = "First?"\n', retry), (PAIR, retry + retry),
            (PAIR + 'ground x = "Which?"\n', retry), (PAIR + "label:\n", retry),
            (PAIR, "retry other if v is insufficient up to 2\n"),
            (PAIR, "retry r if other is insufficient up to 2\n"),
            ('read r = "Earlier?"\nread s = "Next?"\ncheck v = "Claim" against r\n', retry),
            ('read r = "Earlier?"\nread s = "Next?"\ncheck v = "Claim" against s\n', retry),
            ('read s = "First?"\ncollect refs = s\nread r = "Next?"\ncheck v = "Claim" against refs\n', retry),
        ):
            with self.subTest(prefix=prefix, suffix=suffix), self.assertRaisesRegex(ValueError, "immediately follow"):
                parse(prefix + suffix + "return v")
        with self.assertRaisesRegex(ValueError, "retry state"):
            parse(PAIR + "retry r if v is empty up to 2\nreturn v")

    def test_malformed_source(self):
        for line in (
            "collect x = ", "collect x = r,", "collect x = r.other", "collect x = r.span.span",
            "collect x = r[0]", 'check x = "claim" against r.span', 'check x = "" against r',
            'check x = "claim" against r using r', "if v supported goto end", "done: extra",
            'write x = " " from refs', 'write x = "use" from refs, r',
            *(f"retry r if v is insufficient up to {n}" for n in ("0", "-1", "true", "1.5", "two")),
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse('read base = "First?"\ncollect refs = base\n' + PAIR + line + "\nend:\nreturn v")

    def test_loader_rejects_malformed_operands_for_each_new_op(self):
        bad_fields = [
            (2, "source", [None, [], "cue.span", "subject", "future"]),
            (2, "name", [False, "cue", "1v"]), (2, "claim", [[], True, " ", "{cue.span}", "{future}"]),
            (3, "limit", [True, False, 0, -1, 1.0, 2.5, "2", [], None]),
            (3, "read", [True, [], "other"]), (3, "check", [False, [], "cue"]),
            (3, "state", [[], "empty", False]), (4, "state", [{}, True, "insufficient"]),
            (4, "label", [None, [], "missing"]), (4, "ref", [0, "subject", "refs"]),
            (8, "sources", [None, "cue", [], [False], [[]], ["cue.value"], ["v"], ["absent.span"]]),
            (11, "source", [[], "cue", "refs.span"]), (11, "instruction", [" ", {}, True]),
            (13, "label", [False, [], "evidence.extra"]),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.tqc"

            def reject(index, replacement):
                steps = STEPS.copy()
                steps[index] = replacement
                path.write_text(json.dumps(dict(format="ra.search/1", target="qwen.search",
                                                operands={"search_steps": steps})))
                with self.assertRaises(ValueError):
                    load_plan(path)

            for index, key, values in bad_fields:
                for value in values:
                    with self.subTest(index=index, key=key, value=value):
                        reject(index, {**STEPS[index], key: value})
            for index in (2, 3, 4, 8, 11, 13):
                step = STEPS[index]
                for key in step:
                    with self.subTest(op=step["op"], missing=key):
                        reject(index, {k: v for k, v in step.items() if k != key})
                with self.subTest(op=step["op"], extra=True):
                    reject(index, dict(step, extra=1))
