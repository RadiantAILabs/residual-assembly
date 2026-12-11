"""Subject linkage and optional replay through the adapted combined-operands CLI."""

import json
import os
import subprocess
import sys
import unittest

from residual_assembly.operators.evidence_subject import resolve_subject


def links(text, words):
    start = 0
    result = []
    for word in words:
        a = text.index(word, start)
        start = a + len(word)
        result.append((a, start))
    return result


def compound_examples():
    question = "For the silver edition of Blue Oak, give both fields."
    words = ["silver", "Blue", "Oak"]
    yield question, words, "Blue Oak silver", True
    yield question, words, "Oak Blue silver", False

    question = "For the frosted silver copy of the Blue Oak, give its status and next review weekday."
    words = ["frosted", "silver", "Blue", "Oak"]
    for name in ("Blue Oak frosted silver", "Oak Blue frosted silver",
                 "Blue Oak silver frosted", "Oak Blue silver frosted"):
        yield question, words, name, name == "Blue Oak frosted silver"

    yield ("For the silver copy of amber copy of Finch, give both fields.",
           ["silver", "amber", "Finch"], "Finch amber silver", True)
    yield ("For the Blue Oak entry marked frosted silver, give both fields.",
           ["Blue", "Oak", "frosted", "silver"], "Blue Oak frosted silver", True)


class SubjectWitnesses(unittest.TestCase):
    def test_template_orders_constituents_and_preserves_each_spelling(self):
        for question, words, name, matches in compound_examples():
            with self.subTest(question=question, name=name):
                self.assertEqual(resolve_subject(question, name, links(question, words), (0, len(name))),
                                 name if matches else None)

    def test_same_document_separate_and_literal_references(self):
        document = "🗂 Vireo Review is closed. Vireo is open."
        long_name, short_name = links(document, ["Vireo Review", "Vireo"])
        for question in ("Give the review weekday for Vireo.", "For Vireo, give its review weekday."):
            with self.subTest(question=question):
                words = sorted(links(question, ["review"]) + links(question, ["Vireo"]))
                self.assertIsNone(resolve_subject(question, document, words, long_name))
                self.assertEqual(resolve_subject(question, document, links(question, ["Vireo"]), short_name), "Vireo")
        q = "For the Vireo Review, give its review weekday."
        self.assertEqual(resolve_subject(q, document, links(q, ["Vireo", "Review"]), long_name), "Vireo Review")

    def test_names_including_syntax_punctuation_unicode_and_width(self):
        for name, spelling in (("When", "WHEN"), ("Report on Bluffs", "Report on Bluffs"),
                               ("Lumen-Delta", "lumen-delta"), ("Yu’s 河岸", "YU’S 河岸"),
                               ("Straße des Cafe\u0301s Bleus", "STRASSE DES CAFÉS BLEUS"),
                               ("鳥 の 森", "鳥 の 森"), (" ".join(["Nacre"] * 127 + ["Court"]), None)):
            spelling = spelling or name
            question = f"What is “{spelling}”’s next review weekday?"
            document = f"📖 «{name}» opens."
            with self.subTest(name=name):
                self.assertEqual(resolve_subject(question, document, links(question, spelling.split()),
                                                 links(document, [name])[0]), name)

    def test_explicit_descriptions_link_the_correct_words(self):
        name = "Lapwing-Ést mist"
        noun = "Lapwing-Ést"
        accepted = (
            (f"{noun} variant designated as mist", [noun, "mist"]),
            (f"mist edition of the {noun}", ["mist", noun]),
            (f"{noun} whose label is mist", [noun, "mist"]),
        )
        for phrase, words in accepted:
            question = f"Concerning the {phrase}, what is its status?"
            with self.subTest(question=question):
                self.assertEqual(resolve_subject(question, name, links(question, words), (0, len(name))), name)
        for phrase, words in ((f"mist of {noun}", ["mist", noun]), (f"{noun}, marked mist", [noun, "mist"]),
                              (f"mist from a chart for {noun}", ["mist", noun]),
                              (f"mist is the {noun}", ["mist", noun]),
                              (f"{noun} edition of mist", [noun, "mist"]),
                              (f"mist entry marked {noun}", ["mist", noun])):
            with self.subTest(phrase=phrase):
                self.assertIsNone(resolve_subject(phrase, name, links(phrase, words), (0, len(name))))

    def test_partial_word_identifier_and_invalid_addresses(self):
        for text, fragment in (("Mesa-Delta", "Mesa"), ("Riverbend", "River"), ("L’e\u0301lan", "lan"),
                               ("e\u0301lan", "e"), (".River", "River"), ("A/B", "B"), ("C++", "C")):
            span = links(text, [fragment])[0]
            with self.subTest(text=text):
                self.assertIsNone(resolve_subject(text, fragment, [span], (0, len(fragment))))
                self.assertIsNone(resolve_subject(fragment, text, [(0, len(fragment))], span))
        self.assertEqual(resolve_subject("🔎 Mesa’s permit", "Mesa", [(2, 6)], (0, 4)), "Mesa")
        self.assertIsNone(resolve_subject("", "Mesa", [], (0, 4)))
        self.assertIsNone(resolve_subject("MESA", "Mesa", [(0, 2), (2, 4)], (0, 4)))
        for qsites, dsite in (([(2, 1)], (0, 1)), ([(1, 2), (0, 1)], (0, 1)), ([(0, 2), (1, 3)], (0, 3)),
                              ([(0, 3)], (0, 4)), ([(False, 3)], (0, 3)), (None, (0, 3))):
            with self.subTest(qsites=qsites, dsite=dsite), self.assertRaises(ValueError):
                resolve_subject("sea", "Sea", qsites, dsite)


def binding_examples():
    short = "Vireo"
    long_name = "Vireo Review"
    separate = [f"{long_name} is closed.", f"{short} is open."]
    cases = [
        ("shared source words", "For Vireo, give the review weekday and authorization status.", separate, short),
        ("reverse order", "Give the review weekday for Vireo and its authorization status.", separate, short),
        ("only nested head", "For Vireo, give the review weekday and authorization status.", separate[:1], None),
        ("actual long name", "For Vireo Review, give the review weekday and authorization status.", separate, long_name),
        ("different field", "For Lark, give its clearance before its next weekday.",
         ["A Lark clearance is on file.", "Lark is registered."], "Lark"),
        ("weak link", "For the Finch is amber, give the authorization status and next review weekday.",
         ['“Finch amber” is on file.'], None),
        ("licensed link", "For the Finch entry marked amber, give the authorization status and next review weekday.",
         ['“Finch amber” is on file.'], "Finch amber"),
        ("exact prefixes", "For Port Ash, give the authorization status and next review weekday.",
         ["Port Ash Court is closed.", "Port Ash is open."], "Port Ash"),
        ("prefix only", "For Port Ash, give the authorization status and next review weekday.",
         ["Port Ash Court is closed."], None),
        ("tie", "For Vireo or Wren, give the authorization status and next review weekday.",
         ["Vireo is open.", "Wren is open."], None),
    ]
    for name in ("If and When", "Onyx", "Rue-du-Lac", "Harbor View", "Willow Light Court",
                 "Vera’s Café del Monte", " ".join(["Silver"] * 127 + ["Grove"])):
        cases.append(("literal", f'For “{name}”, give its authorization status and next review weekday.',
                      [f'“{name}” is open.'], name))
    return cases


def original(question, notes):
    document = "索引 📁\n" + "\n".join(notes)
    return dict(doc_id="fixture", question=question, document=document, candidates=links(document, notes))


@unittest.skipUnless(os.environ.get("RA_SUBJECT_RUNTIME"), "set RA_SUBJECT_RUNTIME to an adapted operand package root")
class OperandRuntime(unittest.TestCase):
    def test_actual_combined_resolver_and_compact_handoff(self):
        cases = binding_examples()
        question_words = {}
        for question, words, name, matches in compound_examples():
            cases.append(("compound", question, [f"“{name}” is open."], name if matches else None))
            cases.append(("bare compound", question, [name], name if matches else None))
            question_words[question] = words
        rows = [original(q, notes) for _, q, notes, _ in cases]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([env["RA_SUBJECT_RUNTIME"], env.get("PYTHONPATH", "")])
        run = subprocess.run([sys.executable, "-B", "-m", "question_operands"], env=env, check=True,
                             input="".join(json.dumps(r) + "\n" for r in rows), text=True, stdout=subprocess.PIPE)
        for row, (label, q, notes, expected), result in zip(rows, cases, map(json.loads, run.stdout.splitlines()), strict=True):
            with self.subTest(label=label, question=q):
                self.assertEqual(result["public"], json.loads(json.dumps(row)))
                op, down = result["operands"], result["downstream"]
                self.assertEqual(down["subject"], expected)
                self.assertEqual(op["subject"], expected)
                self.assertEqual(bool(op["subject_problem"]), expected is None)
                self.assertEqual(down["source_question"] is None, expected is None or len(down["ordered_roles"]) != 2)
                witnesses = result["provenance"]["subject_document"]
                self.assertEqual({w["text"] for w in witnesses}, {expected} if expected else set())
                if label in {"compound", "bare compound"}:
                    self.assertEqual([w["chars"] for w in result["provenance"]["subject_question"]],
                                     [list(pair) for pair in links(q, question_words[q])] if expected else [])
                for w in witnesses:
                    self.assertEqual(row["document"][slice(*w["chars"])], expected)
                if label in {"shared source words", "reverse order", "only nested head", "weak link"}:
                    rejected = [r["subject"] for c in op["grounding"]["calls"] for r in c["rejected"]]
                    self.assertIn("Finch amber" if label == "weak link" else "Vireo Review", rejected)
