"""Dependency-injected transport test. No weights or model calls. Run as a separate script."""
from pathlib import Path
import hashlib
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import live
from prepare import canonical_sha, d, load_json
from residual_assembly.backends.qwen35.search import _execute
from residual_assembly.compiler import build_plan, compile_program


class FixtureNative:
    """Fixed field emissions for the compiled search interpreter's fixture interface."""

    def ground(self, prompt):
        return dict(raw_text="pendulum\n", first_raw="pendulum")

    def read(self, prompt, notes, mode, eligible, scorer, **kwargs):
        address = eligible[0]
        selection = dict(address=address)
        if scorer:
            selection.update(prefix=scorer[0], suffixes=scorer[1],
                             candidates=[dict(label=k, index=i, yes=1.0-i, no=0.0)
                                         for i, k in enumerate(eligible)])
        else:
            selection["candidates"] = [dict(label=k, logit=float(i)) for i, k in enumerate(notes)]
        return dict(first_raw=address, raw_text=address + ": " + notes[address] + "\n", selection=selection)


class FixtureEvidence:
    @staticmethod
    def collect_evidence(native, packet, parts):
        return dict(kind="evidence_set", sources=[
            dict(name=a["name"], address=a["address"], text=a["source_text"], note_chars=[0, len(a["source_text"])])
            for a, span in parts], handoff={})

    @staticmethod
    def write_evidence(native, question, instruction, evidence):
        answer = "B" if len(evidence["sources"]) == 2 else "longer period"
        return dict(value=answer, sources=evidence["sources"], answer_token_ids=[33] if answer == "B" else [])


class FixtureBackend:
    def __init__(self):
        self.calls = []

    def native(self, case):
        seed = int.from_bytes(hashlib.sha256(case["id"].encode()).digest()[:4], "big")
        return dict(id=case["id"], arm="ordinary", hook=None, benchmark=case["benchmark"],
                    model_manifest=d.MODEL, case_sha256=canonical_sha(case), reasoning_enabled=True,
                    prediction="Answer: C", raw_generation="The answer is B.</think>Answer: C<|endoftext|>",
                    token_ids=[248044], stop="eos", settings=dict(seed=seed, temperature=1.0,
                    top_p=0.95, top_k=20, presence_penalty=1.5, max_new_tokens=32768))

    def call(self, program, packet):
        self.calls.append((program, packet))
        path = PACKAGE / "upstream/programs" / (program + ".ra")
        steps = build_plan(compile_program(path))["operands"]["search_steps"]
        return _execute(steps, packet, FixtureNative(), evidence_ops=FixtureEvidence)

    def rotations(self, case):
        # Fixture scores encode one original ranking across all three display orders.
        scores = [2., 4., 1., 3.]
        views = [dict(order=order, logits=[scores[i] for i in order], prompt_sha256=canonical_sha(order),
                      input_tokens=11, ranges=[[1, 3], [5, 10]]) for order in d.ORDERS]
        return dict(id=case["id"], source_sha256=d.text_sha(case["prompt"]), model_manifest=d.MODEL, views=views)


def main():
    from live_support.native import native_stop_ids
    assert native_stop_ids(SimpleNamespace(eos_token_id=248044)) == {248044}
    assert 248046 not in native_stop_ids(SimpleNamespace(eos_token_id=[248044]))
    backend = FixtureBackend()
    item = load_json(PACKAGE / "live_support/physics-example.json")
    bundle, rotation_sha = live.collect(live.raw_case(item), backend)
    assert [c[0] for c in backend.calls] == ["gpqa-comparison", "gpqa-reversed", "gpqa-prediction-long", "gpqa-match"]
    assert list(backend.calls[0][1]["notes"].values()) == [
        "Proposed option B. " + item["choices"][1], "Proposed option C. " + item["choices"][2]]
    assert backend.calls[2][1]["notes"] == {"A": item["question"]}
    assert backend.calls[3][1]["question"].endswith("longer period")
    altered = dict(bundle, rotations=dict(bundle["rotations"], views=[]))
    try:
        live.project_live(altered, rotation_sha)
    except ValueError as error:
        assert "Detached rotation receipt" in str(error)
    else:
        raise AssertionError("Modified rotations passed the producer's detached seal")
    with TemporaryDirectory() as temp:
        target = Path(temp)
        response = live.finish(bundle, rotation_sha, target, target, PACKAGE / "policy.tqc", shutil.which("ra-run"))
        assert (response["native"], response["ra"]) == ("Answer: C", "Answer: D")
        row = load_json(target / "row.json")["row"]
        # A last-token chat terminator is ordinary output at the frozen GPQA length limit.
        edge = dict(bundle["native"], stop="length", token_ids=[1] * 32767 + [248046],
                    raw_generation="The answer is B.</think>Answer: C<|im_end|>",
                    prediction="Answer: C<|im_end|>")
        limit_row = live.project_live(dict(bundle, native=edge), rotation_sha)["row"]
        assert limit_row["native"]["text"].endswith("<|im_end|>")
        assert d.forward_vote(row, ["B", "C"]) == d.reverse_vote(row, ["B", "C"]) == "B"
        assert "torch" not in sys.modules and "transformers" not in sys.modules
    print("Fixture passed: four compiled search programs, two source-bound votes, three rotations, installed ra-run; zero model calls.")


if __name__ == "__main__":
    main()
