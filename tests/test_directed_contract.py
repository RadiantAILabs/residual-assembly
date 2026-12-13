import copy
import unittest

from residual_assembly.contracts.search_trace import assess


class DirectedContractTests(unittest.TestCase):
    def setUp(self):
        notes = {"A": "The seal is green.", "B": "The green seal opens the door."}
        first = dict(op="read", name="seal", address="A", selected_address="A", source_text=notes["A"],
                     value="green", using=[], mode="direct", prompt="Request\n\nNotes:\nA. The seal is green.")
        fact="seal: green\nSource text: The seal is green."
        score = dict(address="B", prefix="Request\n\nEvidence already in hand:\n- " + fact
                     + "\n\nRetrieval target: use of green seal\n\n",
                     suffixes=["Candidate: " + t + "\nDoes this candidate supply the requested relation?" for t in notes.values()],
                     candidates=[dict(label="A",yes=1.,no=2.,margin=-1.),dict(label="B",yes=2.,no=1.,margin=1.)])
        final = dict(op="read", name="action", mode="relation", using=["seal"], eligible=list(notes),
                     selection=score, relation_key="use of green seal", selected_address="B",address="B",
                     source_text=notes["B"], value="opens the door",prompt="Request\n\nFacts in hand:\n"+fact+"\n\nNotes:\n...")
        score["token"] = 25
        final["generations"] = [dict(steps=[dict(input_ids=[8, 25])], prompt_sources=[
            dict(artifact="input.tokens", producer=None, prompt_range=[0, 1]),
            dict(artifact="address", producer="relation_scorer", prompt_range=[1, 2]),
        ])]
        self.runlog=dict(trace=[first,final,dict(op="return",name="action",value=final["value"])],
                         value=final["value"],status="returned")
        self.ref=dict(notes=notes,reads=[dict(name="seal",using=[],address="A"),
                      dict(name="action",address="B",using=["seal"],relation="use of {seal} seal")],
                      answers=[final["value"]])

    def test_native_scorer_is_reached_with_the_rendered_operand_and_passage_order(self):
        self.assertEqual(assess(self.ref,self.runlog)["status"],"satisfied")
        wrong=copy.deepcopy(self.runlog)
        wrong["trace"][1]["selection"]["suffixes"].reverse()
        result=assess(self.ref,wrong)
        self.assertTrue(result["exact_answer"])
        self.assertEqual(result["first_divergence"]["boundary"],"read.scorer_passages")

    def test_wrong_reference_and_changed_winner_are_detected(self):
        for field,new,expected in (("prefix","generic","read.scorer_input"),("address","A","read.scorer_winner")):
            run=copy.deepcopy(self.runlog)
            run["trace"][1]["selection"][field]=new
            self.assertEqual(assess(self.ref,run)["first_divergence"]["boundary"],expected)

    def test_answer_alone_cannot_hide_a_bypassed_relation_scorer(self):
        run = copy.deepcopy(self.runlog)
        run["trace"][1]["mode"] = "direct"
        report = assess(self.ref, run)
        self.assertTrue(report["exact_answer"])
        self.assertEqual(report["first_divergence"]["boundary"], "read.mode")

    def test_invalid_native_scores_do_not_certify_the_winner(self):
        self.runlog["trace"][1]["selection"]["candidates"][0]["yes"] = 10**400
        report = assess(self.ref, self.runlog)
        self.assertEqual(report["first_divergence"]["boundary"], "read.scorer_margins")

    def test_correct_reported_address_and_text_can_hide_a_wrong_writer_input(self):
        writer = self.runlog["trace"][1]["generations"][0]
        writer["steps"][0]["input_ids"][-1] = 9
        result = assess(self.ref, self.runlog)
        self.assertTrue(result["exact_answer"])
        self.assertEqual(result["first_divergence"]["boundary"], "read.writer_address_token")
        del writer["steps"]
        self.assertEqual(assess(self.ref, self.runlog)["status"], "incomplete")

    def test_scoped_trace_rejects_a_reference_without_a_relation(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from residual_assembly.contracts.trace_cli import check_trace

        with TemporaryDirectory() as directory:
            run, ref = (Path(directory)/name for name in ("run.json", "reference.json"))
            run.write_text(json.dumps(self.runlog))
            ref.write_text(json.dumps(self.ref))
            self.assertEqual(check_trace("search.read.relation", run, ref, None)["status"], "satisfied")
            del self.ref["reads"][-1]["relation"]
            ref.write_text(json.dumps(self.ref))
            with self.assertRaisesRegex(ValueError, "relation template"):
                check_trace("search.read.relation", run, ref, None)
