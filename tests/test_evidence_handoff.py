"""Original document coordinates and the standard evidence compiler/runtime boundary."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.language.operators import EVIDENCE_OPERATORS
from residual_assembly.operators.evidence_handoff import selected_sentence_handoff
from residual_assembly.runtime.evidence import execute

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "evidence"


def packet():
    return json.loads((EXAMPLES / "selected-sentences.json").read_text(encoding="utf-8"))


class HandoffTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("QWEN_MODEL"), "set QWEN_MODEL for the native tokenizer fixture")
    def test_no_special_tokens_original_document_encoding(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ["QWEN_MODEL"], local_files_only=True, use_fast=True)
        p = packet()
        enc = tok(p["request"]["document"], add_special_tokens=False, return_offsets_mapping=True)
        self.assertEqual(enc.input_ids, p["encoding"]["input_ids"])
        self.assertEqual(list(map(list, enc.offset_mapping)), p["encoding"]["offset_mapping"])
        self.assertEqual(selected_sentence_handoff(**dict(p, encoding=enc)), selected_sentence_handoff(**p))
        for doc in ("e\u0315\u0300\r\n", "한🚲."):
            with self.subTest(doc=doc):
                enc = tok(doc, add_special_tokens=False, return_offsets_mapping=True)
                bounds = [0, len(doc)]
                req = dict(doc_id="normalized", document=doc, candidates=[bounds])
                site = dict(role="x", candidate=0, chars=bounds)
                witness, = selected_sentence_handoff(req, ["x"], [site], enc)["witnesses"]
                self.assertEqual((witness["text"], witness["token_ids"]), (doc, enc.input_ids))

    def test_role_order_unicode_overlap_and_provenance(self):
        p = packet()
        original = copy.deepcopy(p)
        out = selected_sentence_handoff(**p)
        self.assertEqual(p, original)
        self.assertEqual(out["doc_id"], p["request"]["doc_id"])
        status, day = out["witnesses"]
        self.assertEqual((status["chars"], status["utf8_bytes"]), ([54, 75], [59, 84]))
        self.assertEqual((day["text"], day["chars"], day["utf8_bytes"]), ("Éloïse meets Friday 🚲.", [0, 22], [0, 27]))
        self.assertEqual(day["token_offsets"][6:9], [[19, 21], [20, 21], [20, 21]])
        self.assertEqual(day["token_ids"][6:9], [10838, 248, 110])
        self.assertEqual(out["ordered_spans"][1], {"role": "weekday", "ranges": [
            {"start": 0, "end": 22, "token_indices": list(range(10))}
        ]})
        self.assertEqual(out["whole_note_spans"][1]["ranges"][0]["end"], 52)
        self.assertEqual([w["role"] for w in out["witnesses"]], p["ordered_roles"])

    def test_replayed_witness_must_match_each_supplied_citation(self):
        p = packet()
        hand = selected_sentence_handoff(**p)
        self.assertEqual(selected_sentence_handoff(**dict(p, selections=hand["witnesses"])), hand)
        with self.assertRaisesRegex(ValueError, "packet"):
            execute(compile_program(EXAMPLES / "selected-sentences.ra"), hand)
        offsets = hand["witnesses"][1]["token_offsets"]
        for field, value in (("text_sha256", "0" * 64), ("utf8_bytes", [False, 27]),
                             ("token_ids", [999]), ("token_offsets", [[0, 1.0], *offsets[1:]])):
            with self.subTest(field=field):
                sites = copy.deepcopy(hand["witnesses"])
                sites[1][field] = value
                with self.assertRaisesRegex(ValueError, field):
                    selected_sentence_handoff(**dict(p, selections=sites))

    def test_disjoint_out_of_order_and_repeated_selections(self):
        doc = 'e\u0301. "a". 🚲. "a".'
        req = dict(doc_id="parts", document=doc, candidates=[{"start": 0, "end": len(doc)}])
        # Two occurrences have the same spelling. The first accepted one is later.
        ranges = [[12, 16], [0, 3], [4, 8], [4, 8]]
        selected = [dict(role="x", candidate=0, chars=pair) for pair in ranges]
        enc = dict(input_ids=list(range(len(doc))), offset_mapping=[[i, i+1] for i in range(len(doc))])
        out = selected_sentence_handoff(req, ["y", "x"], selected, enc)
        self.assertEqual([s["chars"] for s in out["witnesses"]], ranges)
        self.assertEqual([s["text"] for s in out["witnesses"]], ['"a".', "e\u0301.", '"a".', '"a".'])
        self.assertEqual(out["ordered_spans"][0], {"role": "y", "ranges": []})
        self.assertEqual(len(out["whole_note_spans"][1]["ranges"]), 1)

    def test_empty_document_and_empty_selections(self):
        out = selected_sentence_handoff(dict(doc_id="empty", document="", candidates=[]),
                                        ["one", "two"], [], dict(input_ids=[], offset_mapping=[]))
        expected = [dict(role=r, ranges=[]) for r in ["one", "two"]]
        self.assertEqual((out["witnesses"], out["ordered_spans"], out["whole_note_spans"]),
                         ([], expected, expected))

    def test_native_nfc_offset_gaps_and_clipped_encoding(self):
        # No-special-token Qwen offsets for e + acute, Hangul LVT and LF.
        doc = "e\u0301.각\n"
        req = dict(doc_id="nfc", document=doc, candidates=[[0, 7]])
        sites = [dict(role="x", candidate=0, chars=[0, 7])]
        enc = dict(input_ids=[933, 13, 149252, 198], offset_mapping=[[0,1], [2,3], [3,4], [6,7]])
        out = selected_sentence_handoff(req, ["x"], sites, enc)
        self.assertEqual(out["witnesses"][0]["text"], doc)
        with self.assertRaisesRegex(ValueError, "cover"):
            selected_sentence_handoff(req, ["x"], sites, dict(input_ids=[8,11], offset_mapping=[[0,1],[6,7]]))
        p = packet()
        p["encoding"] = {k: [v[0], v[-1]] for k, v in p["encoding"].items()}
        with self.assertRaisesRegex(ValueError, "cover"):
            selected_sentence_handoff(**p)

    def test_reject_bad_locations_including_stale_native_witnesses(self):
        for patch in [dict(chars=[-1, 4]), dict(chars=[4, 4]), dict(chars=[5, 4]),
                      dict(chars=[4, 80]), dict(chars=[51, 55]), dict(chars=[False, 2]),
                      dict(chars=[0, 2.5]), dict(candidate=True), dict(candidate=-1),
                      dict(candidate=2), dict(doc_id="stale"), dict(document_sha256="stale"), dict(role="absent"),
                      dict(selected=False), dict(text="Éloïse"), dict(token_indices=[0]),
                      dict(token_indices=[False, *range(1, 10)])]:
            with self.subTest(patch=patch):
                p = packet()
                p["selections"][0].update(patch)
                with self.assertRaises(ValueError):
                    selected_sentence_handoff(**p)
        p = packet()
        for key, value in [
            ("ordered_roles", ["weekday", "weekday"]),
            ("selections", {}),
            ("encoding", dict(input_ids=[], offset_mapping=[[0,1]])),
            ("encoding", dict(input_ids=[0], offset_mapping=[[0,80]])),
            ("encoding", dict(input_ids=[0], offset_mapping=[[74,75]])),
            ("encoding", dict(p["encoding"], offset_mapping=p["encoding"]["offset_mapping"][::-1])),
            ("encoding", dict(input_ids=[8,9], offset_mapping=[[0,6],[0,5]])),
            ("request", dict(p["request"], candidates=[[0,0]])),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                selected_sentence_handoff(**{**p, key: value})


def cli(module, *args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), env.get("PYTHONPATH", "")))
    return subprocess.run([sys.executable, "-m", "residual_assembly." + module, *map(str, args)],
                          capture_output=True, text=True, env=env)


class EvidenceProgramTests(unittest.TestCase):
    def test_compile_inspect_load_and_run(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "handoff.tqc"
            source = EXAMPLES / "selected-sentences.ra"
            inspected = cli("compiler", source, "--inspect")
            self.assertEqual(inspected.returncode, 0, inspected.stderr)
            spec = json.loads(inspected.stdout)["instructions"][0]
            self.assertEqual((spec["op"], spec["executor"]), ("evidence.handoff", "host"))
            self.assertEqual(spec["inputs"], list(EVIDENCE_OPERATORS[spec["op"]].inputs))
            compiled = cli("compiler", source, "-o", path)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            run = cli("runtime.qexec", path, "--prompt-file", EXAMPLES / "selected-sentences.json")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout), selected_sentence_handoff(**packet()))
            modified = build_plan(load_plan(path))
            modified["instructions"][0]["inputs"].remove("selections")
            path.write_text(json.dumps(modified))
            with self.assertRaises(ValueError):
                load_plan(path)

    def test_reject_incomplete_or_reordered_writer(self):
        source = (EXAMPLES / "semantic-writer.ra").read_text()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "program.ra"
            for broken in [source.replace("select status evidence\n", ""),
                           source.replace("reconcile fields", "bind subject"),
                           source.replace("handoff selected sentences", "handoff enclosing notes")]:
                path.write_text(broken)
                with self.assertRaises(ValueError):
                    compile_program(path)

    def test_host_operations_use_specialist_signatures(self):
        for statement, data, expected in [
            ("bind subject", dict(question="Ask Blue Oak", document="Blue Oak.", question_spans=[[4,8],[9,12]],
                                  document_span=[0,8]), "Blue Oak"),
            ("reconcile fields", dict(role="weekday", quotes=[], field=None), "abstain"),
        ]:
            with self.subTest(statement=statement), TemporaryDirectory() as tmp:
                path = Path(tmp) / "op.ra"
                path.write_text(f"target qwen.evidence\n{statement}\n")
                value = execute(compile_program(path), data)
                self.assertEqual(value["state"] if isinstance(value, dict) else value, expected)

    def test_semantic_writer_consumes_the_selected_address(self):
        request = dict(doc_id="a", question="What is the status for Aster?", document="Aster filed. Older draft.",
                       candidates=[[0,25]])

        class Port:
            def bind(self, req, resolve):
                name = resolve(req["question"], req["document"], [[23,28]], [0,5])
                return dict(public=req, downstream=dict(subject=name, ordered_roles=["weekday", "status"]))

            def select(self, req, operand, project):
                def reads(score):
                    return {"raw": [{"logits": {"A": score, "B": 0}}, {"logits": {"A": 0, "B": score}}]}

                # Synthetic counterbalanced reads at the status cutoff.
                sentence = dict(text="Aster filed.", chars=[0,12], token_indices=[0,1],
                                native=dict(status=reads(-1.8125), weekday=reads(-3)))
                note = dict(chars=[0,25], text=req["document"], token_indices=[0,1,2])
                site = dict(candidate=0, original=note, sentences=[sentence],
                            values={"status": {"best_present_code": "pending", "best_code": "pending"}})
                obs = dict(public=req, subject="Aster", method="fixture", sites=[site])
                binding = project(req, operand, obs, "calibrated", {"weekday": 0, "status": -1.8125})
                return dict(public=req, entity=binding["entity"], doc_id=binding["doc_id"],
                            document_sha256=binding["document_sha256"],
                            ordered_roles=binding["ordered_roles"],
                            selections=[s for s in binding["decisions"] if s["selected"]],
                            encoding=dict(input_ids=[41,42,43], offset_mapping=[[0,5],[5,12],[12,25]]))

            def write(self, req, spans, reconcile):
                self.writer_input = req, spans
                # A failed native reduction has no donor to transfer.
                decision = reconcile(spans[0]["role"], [], None)
                return dict(status="abstained", result=None, reason=decision["reason"])

        program = compile_program(EXAMPLES / "semantic-writer.ra")
        port = Port()
        writer = execute(program, request, deployment=port)
        hand = writer["input"]
        self.assertEqual((writer["status"], writer["result"], hand["subject"]), ("abstained", None, "Aster"))
        self.assertEqual(hand["witnesses"][0]["reason"], "status_cutoff_tie")
        self.assertEqual(port.writer_input, (request, [
            dict(role="weekday", ranges=[]), dict(role="status", ranges=[dict(start=0,end=12,token_indices=[0,1])]),
        ]))
        self.assertEqual(hand["whole_note_spans"][1]["ranges"][0]["end"], 25)

        class Detached(Port):
            def select(self, req, operand, project):
                source = super().select(req, operand, project)
                source["selections"][0]["doc_id"] = "other"
                return source

        class EmptyFromOtherFile(Port):
            def select(self, req, operand, project):
                source = super().select(req, operand, project)
                return dict(source, selections=[], doc_id="other")

        class DifferentParent(Port):
            def select(self, req, operand, project):
                source = super().select(req, operand, project)
                source["selections"][0]["candidate_chars"] = [0, 12]
                return source

        class EmptyFromOtherSubject(Port):
            def select(self, req, operand, project):
                return dict(super().select(req, operand, project), selections=[], entity="other")

        class MissingPublic(Port):
            def select(self, req, operand, project):
                source = super().select(req, operand, project)
                del source["public"]
                return source

        class UnsupportedRoles(Port):
            def select(self, req, operand, project):
                source = super().select(req, operand, project)
                operand["downstream"]["ordered_roles"] = ["status", "other"]
                return dict(source, ordered_roles=["status", "other"], selections=[])

        for deployment, error in [(Detached(), "document"), (EmptyFromOtherFile(), "document"),
                                  (DifferentParent(), "candidate"), (EmptyFromOtherSubject(), "subject"),
                                  (UnsupportedRoles(), "roles"), (MissingPublic(), "packet")]:
            with self.assertRaisesRegex(ValueError, error):
                execute(program, request, deployment=deployment)
            self.assertFalse(hasattr(deployment, "writer_input"))

        class MissingCitation(Port):
            def __init__(self, key):
                self.key = key

            def select(self, req, operand, project):
                source = super().select(req, operand, project)
                del source["selections"][0][self.key]
                return source

        for key in ("text", "selected", "token_indices"):
            deployment = MissingCitation(key)
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, "accepted decision"):
                execute(program, request, deployment=deployment)
            self.assertFalse(hasattr(deployment, "writer_input"))

        class Unresolved(Port):
            def select(self, req, operand, project):
                return {"reason": "unresolved operand"}

            def write(self, *args):
                raise AssertionError("writer received an unresolved request")

        self.assertEqual(execute(program, request, deployment=Unresolved()),
                         dict(status="abstained", reason="unresolved operand", input=None, result=None))
