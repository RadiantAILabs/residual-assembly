"""Optional integration with the released question-preserving Qwen writer."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.evidence import execute


class FrozenWriterReplay(unittest.TestCase):
    @unittest.skipUnless(os.getenv("RA_SENTENCE_HANDOFF_STUDY"), "set RA_SENTENCE_HANDOFF_STUDY for writer replay")
    def test_original_writer_jobs(self):
        # The release imports historical modules by top-level names. Isolate those
        # imports from the rest of the suite, just as the deployment does.
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], check=True)

    @unittest.skipUnless(os.getenv("RA_EVIDENCE_DEPLOYMENT_TEST"), "requires the installed frozen writer and tokenizer")
    def test_quote_recapture_must_match_the_native_job(self):
        from types import SimpleNamespace
        from residual_assembly.backends.qwen35.evidence_deployment import writer
        from residual_assembly.operators.evidence_field import reconcile_field

        tok = writer.w.tokenizer(writer.MODEL)
        doc = "Alder meets Monday."
        request = dict(doc_id="fixture", document=doc, question="Give the review weekday and status for Alder.")
        doc_ids = tok.encode(doc, add_special_tokens=False)
        span = dict(start=0, end=len(doc), token_indices=list(range(len(doc_ids))))
        refs = [dict(role="weekday", ranges=[span]), dict(role="status", ranges=[])]
        payload = bytes(5120)
        digest = hashlib.sha256(payload).hexdigest()

        class NativeReceipts:
            entries = SimpleNamespace(add=lambda *functions: None)

            def __init__(self, missing=False):
                self.missing = missing

            def run(self, kind, job, generate, counter):
                if kind == "joint":
                    raise AssertionError("receiver ran with an unauthenticated donor")
                if kind == "quote_capture" and self.missing:
                    raise OSError("native store unavailable")
                prompt, coords, role = job
                line = " Monday\n"
                if kind == "field":
                    line = " pending\n" if role == "weekday" else " unknown\n"
                ids = tok.encode(line, add_special_tokens=False)
                offsets = tok(prompt, return_offsets_mapping=True, add_special_tokens=False).offset_mapping
                addressed = [i for i, (a, b) in enumerate(offsets)
                             if any(a < end and start < b for start, end in coords)]
                stream = dict(role=role, prompt=prompt, prompt_tokens=len(offsets), text=line, stop="newline",
                              addressed_prompt_chars=coords, addressed_prompt_token_indices=addressed,
                              first_decision=dict(winner=tok.decode(ids[:1]), winner_id=ids[0]), token_ids=ids,
                              greedy_trace=[dict(winner=i) for i in ids], state_sha256=digest)
                if kind == "quote_capture":
                    start, end = coords[0]
                    stream["addressed_prompt_chars"] = [[start + 1, end]]
                value = stream if kind == "quote" else [stream, payload.hex()]
                return value, dict(identity=kind, sha256=digest)

        data = dict(request=request, refs=refs)
        result, _ = writer.run(data, reconcile_field, NativeReceipts())
        self.assertEqual((result["status"], result["result"]), ("abstained", None))
        self.assertIn("writer job including target", result["reason"])
        self.assertEqual(result["failed_capture"]["role"], "weekday")
        with self.assertRaisesRegex(OSError, "native store unavailable"):
            writer.run(data, reconcile_field, NativeReceipts(missing=True))


def replay(root):
    sys.path.insert(0, str(root / "study"))
    from base import BASE, MODEL
    from sentence_port import c, handoff, job_record, map_sources, w

    tokenizer = w.tokenizer(MODEL)
    example = Path(__file__).resolve().parents[1] / "examples/evidence/selected-sentences.ra"
    config = compile_program(example)
    seal = json.loads((root / "output/sealed.json").read_bytes())
    raw = (root / "output" / seal["canonical_raw_records"]).read_bytes()
    check = unittest.TestCase()
    check.assertEqual(hashlib.sha256(raw).hexdigest(), seal["sha256"])
    rows = [json.loads(line) for line in raw.splitlines()]
    check.assertEqual(len(rows), seal["rows"])

    for row in rows:
        q, old = row["public"], row["writer"]
        prefix = BASE / "prefix" / f'{row["row"]:02}'
        src = json.loads((prefix / "source.json").read_bytes())["value"]
        operand = json.loads((prefix / "operand.json").read_bytes())["value"]
        expected = handoff(tokenizer, q, src, operand)
        check.assertEqual(expected, old["input"])
        result = execute(config, dict(request=q, ordered_roles=operand["downstream"]["ordered_roles"],
                                      selections=[s for s in src["sentences"] if s["selected"]],
                                      encoding=tokenizer(q["document"], add_special_tokens=False,
                                                         return_offsets_mapping=True)))
        for key in ("ordered_spans", "whole_note_spans", "ordered_roles"):
            check.assertEqual(result[key], expected[key])
        for saved, witness in zip(expected["witnesses"], result["witnesses"], strict=True):
            check.assertEqual(witness, dict(saved, doc_id=q["doc_id"], document_sha256=result["document_sha256"],
                                            candidate_chars=q["candidates"][saved["candidate"]]))
        if old["status"] == "abstained":
            continue
        refs = result["ordered_spans"]
        roles = result["ordered_roles"]
        counts = dict.fromkeys(roles, 0)

        class RecordedReads:
            def quote(self, model, tok, job):
                role = job[2]
                i, k = roles.index(role), counts[role]
                context = list(refs)
                context[i] = dict(role=role, ranges=[refs[i]["ranges"][k]])
                actual = dict(**job_record(tok, job), sources=map_sources(tok, q, context, job, role))
                check.assertEqual(actual, old["jobs"]["quotes"][role][k])
                counts[role] += 1
                claim = old["result"]["quotes"][role][k]
                return claim["stream"], claim["origin"]

            def field(self, model, tok, job):
                role = job[2]
                check.assertEqual(job_record(tok, job), old["jobs"]["fields"][role])
                return old["result"]["fields"][role], None

        built, _, joint = c.run(None, tokenizer, q, refs, RecordedReads())
        check.assertEqual(built, {k: old["result"][k] for k in ("roles", "quotes", "fields")})
        actual = dict(**job_record(tokenizer, joint), sources=map_sources(tokenizer, q, refs, joint), batch_size=5)
        check.assertEqual(actual, old["jobs"]["joint"])

    # Exercise disjoint and repeated slices in a single note. The archived
    # panel has at most one selected sentence per role.
    from fixtures import capture
    first, omitted, last = 'A "Friday" 🚲.', " Older draft.", "e\u0301 on Tuesday."
    doc = first + omitted + "\r\n" + last
    q = dict(doc_id="fixture", question="Give weekday then status.", document=doc, candidates=[[0, len(doc)]])
    addresses = [[len(doc) - len(last), len(doc)], [0, len(first)], [0, len(first)]]
    multiple = execute(config, dict(request=q, ordered_roles=["weekday", "status"],
                       selections=[dict(candidate=0, role="weekday", chars=pair) for pair in addresses],
                       encoding=tokenizer(doc, add_special_tokens=False, return_offsets_mapping=True)))
    refs = multiple["ordered_spans"]
    built, _, jobs, joint = capture(tokenizer, q, refs)
    check.assertEqual([c["original"] for c in built["quotes"]["weekday"]], [last, first, first])
    check.assertEqual(built["quotes"]["status"], [])
    check.assertEqual([kind for kind, _ in jobs], ["quote", "quote", "quote", "field", "field"])
    check.assertEqual([s["document_chars"] for s in map_sources(tokenizer, q, refs, joint)], addresses)


if __name__ == "__main__":
    replay(Path(os.environ["RA_SENTENCE_HANDOFF_STUDY"]))
