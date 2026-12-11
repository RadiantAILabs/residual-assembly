"""Public, synthetic lower-stage inputs. All expected answers stay in the test process."""
import json
import os
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from residual_assembly.compiler import build_plan, compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._ruler import fwe, requests
from residual_assembly.policies._ruler.adapters import copy_config
from residual_assembly.policies._ruler.checkpoint import MANIFEST, FILES, verify

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
sys.path.insert(0, str(BUNDLE))
from score import credit


def row(task, text="A basket contains a blue ribbon."):
    return dict(task=task, input=text, answer_prefix="  Answer:  ", seed=9106)


def fresh_qa(task):
    docs = [f"Document {i}:\nPage {i}\nThis page lists a ribbon." for i in range(10, 19)]
    docs.append("Document 27:\nOrchard\nA plum tree grows at the Orchard.")
    return row(task, "Garden notes.\n\n" + "\n\n".join(docs)
               + "\n\nAnswer the question based on the given documents.\nQuestion: Where is the plum tree?")


def draw(packet, stage, raw, terminal=248046):
    request = requests.generation_request(packet, stage)
    request.pop("sample", None)
    suffix = {248044: "<|endoftext|>", 248046: "<|im_end|>"}[terminal]
    packet.setdefault("samples", {})[stage] = dict(
        request_sha256=requests.digest(requests.canonical(request)),
        raw_generation=raw + suffix, terminal_id=terminal, stop="eos")


def whole(packet):
    return execute(compile_program(BUNDLE / "ruler.ra"), {"row": packet})


def fwe_row(body, native):
    packet = row("fwe", fwe.HEADER.decode() + body + fwe.QUESTION.decode())
    draw(packet, "native", native)
    return packet


class HostTests(unittest.TestCase):
    def test_source_programs(self):
        for source in [BUNDLE / "ruler.ra", *sorted((BUNDLE / "programs").glob("*.ra"))]:
            self.assertEqual(build_plan(compile_program(source))["result"], "text")

    def test_physical_program(self):
        self.assertIn("posttrained", copy_config()["target"])
        self.assertEqual(requests.digest(FILES), MANIFEST)

    def test_native_task_family(self):
        for task in set(requests.TASKS) - {"qa_1", "qa_2", "fwe"}:
            with self.subTest(task=task):
                r = row(task)
                draw(r, "native", "  Mínt.\n")
                result = whole(r)
                self.assertEqual(result["value"], "  Mínt.\n")
                self.assertNotIn("qwen_read", [s.get("call") for s in result["trace"]])

    def test_qa1_broad_fallback(self):
        r = fresh_qa("qa_1")
        draw(r, "native", "\tOrchard \n")
        for response in ('Not provided in the documents.', 'THE DOCUMENTS PROVIDED DO NOT CONTAIN '
                         'INFORMATION ABOUT orchard names.”', 'The provided documents do not contain information about rain.'):
            draw(r, "top8", "  " + response + "\n")
            self.assertEqual(whole(r)["value"], "\tOrchard \n")

    def test_qa1_near_refusal(self):
        r = fresh_qa("qa_1")
        draw(r, "native", "Orchard")
        draw(r, "top8", "Not provided in the documents. Another sentence.")
        self.assertEqual(whole(r)["value"], "Not provided in the documents. Another sentence.")

    def test_qa2_literal_refusal(self):
        r = fresh_qa("qa_2")
        draw(r, "native", "Orchard")
        draw(r, "top8", "\nNot provided in the documents.  ")
        self.assertEqual(whole(r)["value"], "\nNot provided in the documents.  ")

    def test_reader_tie_break_and_prefix(self):
        request = requests.reader_request(fresh_qa("qa_1"))
        self.assertEqual(request["documents"], [27, 10, 11, 12, 13, 14, 15, 16])
        self.assertEqual(request["prefix"], "Answer:")
        first = request["spans"][0]
        self.assertEqual(request["user"][slice(*first)], "Orchard\nA plum tree grows at the Orchard.")

    def test_fwe_closed_gates(self):
        for body, names, gate in [
            ("pear plum mint", "1. pear 2. plum 3. mint", "all_present"),
            ("pear plum mint", "pear plum mint", "list_closed"),
            ("pear plum mint", "1. pear 2. plum 3. plum", "list_closed"),
            ("pear plum mint", "1. pear 2. clock 3. star", "multiple_absent"),
            ("pear plum mint", "1. pear 2. plum 3. extremelylong", "width"),
            ("pear plum mint", "1. pear 2. plum 3. away", "no_close"),
            ("pear plum mint mist list", "1. pear 2. plum 3. mit", "ambiguous"),
            ("pear plum acdb", "1. pear 2. plum 3. abcd", "unique"),
            ("pear plum mist mint mitt", "1. pear 2. plum 3. mit", "too_many"),
            ("pear " * 101 + "plum mint", "1. pear 2. plum 3. mimt", "no_close"),
        ]:
            with self.subTest(gate=gate, names=names):
                r = fwe_row(body, names)
                self.assertEqual(fwe.census(r["input"].encode(), names.encode())["gate"], gate)
                result = whole(r)
                self.assertEqual(result["value"], names)
                self.assertNotIn("qwen_read", [s.get("call") for s in result["trace"]])

    def test_singleton_from_second_coarse_card(self):
        draft = "1. pear 2. plum 3. abcd"
        r = fwe_row("plum ... xbcd acdb pear", draft)
        ticket = requests.copy_ticket(r, draft)
        self.assertEqual(ticket["ordinal"], 3)
        self.assertEqual(ticket["board"], " abcd slot acdb slot xbcd slot")
        self.assertEqual(requests.splice_word(r, draft, ticket, " xbcd\n"), "1. pear 2. plum 3. xbcd")
        with self.assertRaisesRegex(ValueError, "splice provenance"):
            requests.splice_word(r, draft, ticket, " acdb\n")

    def test_edit_rules(self):
        for a, b, edit in [("mint", "mist", "substitute"), ("mimt", "mmit", "transpose"),
                           ("ab", "a", "delete"), ("abc", "abcd", "insert"), ("abcd", "acdb", None)]:
            self.assertEqual(fwe.edit(a, b), edit)

    def test_host_open_requires_writer(self):
        packet = json.loads((HERE / "fwe-live-copy.json").read_bytes())["row"]
        with patch.dict(os.environ, {"QWEN_MODEL": ""}), self.assertRaisesRegex(RuntimeError, "requires"):
            whole(packet)

    def test_unsupplied_reader_requires_qwen(self):
        r = fresh_qa("qa_2")
        draw(r, "native", "Orchard")
        with patch.dict(os.environ, {"QWEN_MODEL": ""}), self.assertRaisesRegex(RuntimeError, "requires"):
            whole(r)

    def test_unsupplied_native_requires_qwen(self):
        with patch.dict(os.environ, {"QWEN_MODEL": ""}), self.assertRaisesRegex(RuntimeError, "requires"):
            whole(row("vt"))

    def test_legacy_internal_terminal_preserved(self):
        r = dict(row("vt"), native_decoder="model_eos")
        draw(r, "native", " blue <|im_end|>\nsecond line ", 248044)
        self.assertEqual(whole(r)["value"], " blue <|im_end|>\nsecond line ")

    def test_raw_length_preserved(self):
        r = row("cwe")
        draw(r, "native", "")
        r["samples"]["native"].update(stop="length", terminal_id=None, raw_generation=" unchanged.  \n")
        self.assertEqual(whole(r)["value"], " unchanged.  \n")

    def test_foreign_request_binding(self):
        r = json.loads((HERE / "qa-refusal.json").read_bytes())["row"]
        r["seed"] += 1
        with self.assertRaisesRegex(ValueError, "Foreign raw generation"):
            whole(r)

    def test_terminal_validation(self):
        r = row("vt")
        draw(r, "native", "blue")
        r["samples"]["native"]["raw_generation"] = "blue"
        with self.assertRaisesRegex(ValueError, "terminal spelling"):
            whole(r)

    def test_scoring_is_separate(self):
        self.assertEqual(credit("qa_1", " blackberry <|im_end|> Pear", ["berry", "pear"]), 1)
        self.assertEqual(credit("fwe", "  blackBerry <|im_end|> Pear", ["berry", "pear", "mint"]), Fraction(1, 3))

    def test_wrong_revision(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "REVISION").write_text("other")
            with self.assertRaisesRegex(ValueError, "revision"):
                verify(tmp)

    def test_key_and_route_fields_rejected(self):
        for key in ["id", "index", "expected", "outputs", "prediction", "winner", "eligible"]:
            with self.assertRaisesRegex(ValueError, "Expected RULER"):
                whole(dict(row("vt"), **{key: "foreign"}))

    def test_fresh_content_seed(self):
        r = fresh_qa("qa_2")
        del r["seed"]
        n = requests.native_request(r)
        self.assertEqual(n["seed"], requests.reader_request(r)["seed"])
        self.assertNotEqual(n["seed"], requests.native_request(dict(r, input=r["input"] + " "))["seed"])


if __name__ == "__main__":
    unittest.main()
