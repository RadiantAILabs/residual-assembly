"""Regression tests on bounded synthetic code and opaque archival evidence."""
import copy
import json
import os
import unittest
from unittest.mock import patch

from replay import HERE, evaluate, read_json
from prepare import prepare, signed_body
from residual_assembly.policies import livecode_middle as m, livecode_public as p
from residual_assembly.policies.livecode_edits import options
from residual_assembly.policies.livecode_inverse import propose
from residual_assembly.policies.livecode_trust import canonical, sha_text

def fixture(name):
    return read_json((HERE/"fixtures"/name).read_bytes())

def archives():
    return [read_json(x) for x in (HERE/"fixtures/archive.jsonl").read_bytes().splitlines()]

class ReplayTests(unittest.TestCase):
    def test_empty_output(self):
        self.assertEqual(evaluate(fixture("synthetic-empty.json"))[0], "")

    def test_literal_enumeration_and_public_gate(self):
        literal, t = evaluate(fixture("cli-example.json"))
        self.assertEqual(t["admitted"],[1])
        self.assertEqual(t["order"][0],2)
        self.assertIn("if values[i - 1] > 0:",literal)
        self.assertEqual(sha_text(literal),t["edits"][1]["sha"])

    def test_authentication_and_strict_envelope(self):
        x=fixture("cli-example.json")
        with self.assertRaises(ValueError):
            evaluate(dict(x,case_id="forbidden"))
        for key in ("winner","selected","eligible","gold","case_id"):
            bad=copy.deepcopy(x)
            bad["row"]["evidence"][key]=True
            with self.assertRaises(ValueError):
                evaluate(bad)
        x["row"]["proof"][0][1]="0"*64
        with self.assertRaises(ValueError):
            evaluate(x)
        with self.assertRaises(ValueError):
            read_json('{"row":{},"row":{}}')

    def test_provenance_and_literal_integrity(self):
        x=fixture("cli-example.json")
        y=copy.deepcopy(x)
        y["row"]["blobs"][next(iter(y["row"]["blobs"]))]+=" "
        with self.assertRaises(ValueError):
            evaluate(y)
        y=copy.deepcopy(x)
        y["row"]["blobs"][sha_text("foreign")]="foreign"
        with self.assertRaises(ValueError):
            evaluate(y)
        x["row"]["blobs"].clear()
        with self.assertRaises(ValueError):
            evaluate(x)

    def test_actual_menu_and_preserved_real_failure(self):
        stages=[evaluate(x)[1] for x in archives()]
        winning,=[t for t in stages if t["edits"]]
        self.assertEqual(winning["admitted"],[4])
        self.assertEqual(winning["order"][0],3)
        self.assertEqual(winning["union"],winning["edits"][4])
        self.assertEqual(winning["admitted"][0],min(winning["admitted"]))
        original,=[t for t in stages if t["inversion"] is not None]
        self.assertFalse(original["direction"])
        self.assertNotEqual(original["checked"],original["middle"])
        self.assertEqual(original["union"],original["middle"])
        failed,=[t for t in stages if t["evidence"]["data"]["protocol"]=="enrolled"
                 and t["source"]["source"]["run"] and t["source"]["source"]["run"]["status"]=="mismatch"]
        self.assertEqual(failed["union"],failed["middle"])
        self.assertFalse(failed["edits"])

    def test_format_closed_historical_writer(self):
        stages=[evaluate(x)[1] for x in archives()]
        carried=[t for t in stages if t["stalled"] and not t["permitted"]]
        self.assertEqual(len(carried),4)
        self.assertTrue(all(t["middle"]==t["handoff"] for t in carried))

    def test_missing_rank_and_wrong_input(self):
        t=next(evaluate(x)[1] for x in archives() if x["row"]["evidence"]["window"])
        e=copy.deepcopy(t["evidence"])
        e["data"]["window"]["writers"][1]["input"]="1"*64
        with self.assertRaises(ValueError):
            m.matched_writer(e,True,t["window"],t["handoff"])
        e["data"]["window"]=None
        with self.assertRaises(ValueError):
            m.highest_mass(e,True)

    def test_mass_tie_empty_windows_and_budget(self):
        t=next(evaluate(x)[1] for x in archives() if x["row"]["evidence"]["window"])
        e=copy.deepcopy(t["evidence"])
        w=e["data"]["window"]
        w["masses"]=[0.0]*len(w["starts"])
        self.assertEqual(m.highest_mass(e,True),w["starts"][0])
        w["masses"]=[float("nan")]*len(w["starts"])
        with self.assertRaises(ValueError):
            m.highest_mass(e,True)
        w["starts"],w["inputs"],w["masses"]=[],[],[]
        control,= [r for r in w["writers"] if r["input"]==w["control_input"]]
        w["writers"]=[control]
        self.assertEqual(m.highest_mass(e,True),-1)
        self.assertEqual(m.matched_writer(e,True,-1,t["handoff"])["sha"],control["answer"])
        control["cap"]=2045
        with self.assertRaises(ValueError):
            m.matched_writer(e,True,-1,t["handoff"])

    def test_full_pass_requires_every_example(self):
        pub=fixture("cli-example.json")["row"]["evidence"]["public"]
        src={k:v for k,v in pub["menu"]["candidates"][1].items() if k!="offsets"}
        for changes in ({"passed":True},{"passed":1},{"skipped":1},{"tests":0},
                        {"first":0},{"parser":"SyntaxError"},{"answer":"0"*64},{"suite":"1"*64}):
            bad=copy.deepcopy(src)
            bad["run"].update(changes)
            with self.assertRaises(ValueError):
                p.public_result(pub,bad)

    def test_ties_label_zero_and_empty_survivor(self):
        _,t=evaluate(fixture("cli-example.json"))
        reads=t["evidence"]["data"]["public"]["menu"]["reads"]
        reads["targeted"]["logits"]=[0,0,0]
        order=p.menu_read(t["evidence"],t["edits"])
        self.assertEqual(order,[0,1,2])
        fallback={"sha":"separate incumbent","raw":None}
        for survivors in ([],[0],[0,2]):
            self.assertIs(p.first_passing_edit(t["edits"],survivors,order,fallback),fallback)

    def test_conflict_safe_union(self):
        a,b,c=({"sha":x,"raw":None} for x in "abc")
        for left,right,want in [(a,a,a),(a,b,b),(b,a,b),(b,b,b),(b,c,a)]:
            self.assertEqual(p.conflict_safe_union(a,left,right),want)

    def test_static_transforms(self):
        code=("def rank(values):\n    order = sorted(range(len(values)), key=values.__getitem__)\n"
              "    out = [0] * len(values)\n    for i in range(len(values)):\n"
              "        pos = order[i]\n        out[i] = pos\n    return out\n")
        self.assertIn("_inverse_rank[i]",propose(code)["code"])
        self.assertIsNone(propose(code.replace("out[i] = pos","out[i] = order[i]")))
        statement="if ά[κ] < β[κ]:"
        pair="for κ in range(2):\n    "+statement+"\n        pass\n"
        self.assertEqual(options(pair,2,statement)[4]["statement"],"if ά[κ - 1] < β[κ - 1]:")
        self.assertEqual(options(pair,1,statement),[])

    def test_public_only_import(self):
        body=read_json((HERE/"verification/synthetic-owner-input.json").read_bytes())
        allow={r["evidence"]["prompt"] for r in body["records"]}
        _,rows=prepare(body,allow)
        self.assertEqual(len(rows),2)
        # A new authenticated batch root, with all optional stages absent.
        single=copy.deepcopy(body)
        single["records"]=single["records"][1:]
        root,calls=prepare(single,allow)
        with patch.dict(os.environ,{"RA_LIVECODE_PUBLISHER_ROOT":root}):
            self.assertEqual(evaluate(calls[0])[0],"")
        with self.assertRaises(ValueError):
            prepare(body,set())
        for which in ["returns","examples","location"]:
            bad=copy.deepcopy(body)
            pub=bad["records"][0]["publisher"]
            if which=="returns":
                pub["returns"][next(iter(pub["returns"]))]+=" "
            elif which=="location":
                pub["location"]+=" "
            else:
                pub["examples"][0]["input"]="unreviewed"
            with self.assertRaises(ValueError):
                prepare(bad,allow)

    def test_owner_signature(self):
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
            from cryptography.exceptions import InvalidSignature
        except ImportError:
            self.skipTest("optional owner preparation dependency")
        body=read_json((HERE/"verification/synthetic-owner-input.json").read_bytes())
        k=Ed25519PrivateKey.generate()
        public=k.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex()
        packet=dict(body=body,signature=k.sign(canonical(body)).hex())
        self.assertEqual(signed_body(packet,public),body)
        packet["body"]["scope"]="changed"
        with self.assertRaises(InvalidSignature):
            signed_body(packet,public)

if __name__=="__main__":
    unittest.main()
