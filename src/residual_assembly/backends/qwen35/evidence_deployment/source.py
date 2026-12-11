"""Owner-bound frozen document observation and the installed source reader tail."""
import sys
from .environment import BOUND, MEMBER, MODEL, ZERO_COST, key, same

def run(data, project, calls):
    sys.path.insert(0, str(BOUND))
    import membership as port
    from transformers import AutoTokenizer
    calls.entries.add(port.read_bound, port.released.observe, port.released.observer.evaluate,
                      port.released.values.judgments, port.legacy.replay_observe, port.legacy.check_record)
    q, operand = data["request"], data["operand"]
    owner = operand["downstream"]["subject"]
    # The historical numerical observer accepts endpoint pairs. Preserve the
    # caller's public representation on the operative packet and projector.
    from residual_assembly.operators.evidence_handoff import document_candidates
    bounds=[list(pair) for pair in document_candidates(q)]
    native_request=dict(q,candidates=bounds)
    port.check_tail()
    placeholder = port.placeholder()
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, use_fast=True)
    enc = tok(q["document"], add_special_tokens=False, return_offsets_mapping=True)
    methods = ["membership.read_bound"]
    meter = ZERO_COST.copy()

    def observe(_, actual, subject, pilot, prior):
        same([actual, subject, pilot, prior], [q, owner, {}, {}], "native observation entry")
        def generate():
            model, tokenizer = calls.body
            reader = port.released.SourceReader(model, tokenizer)
            before = reader.reader.cost.copy()
            obs = port.released.observe(reader.reader, native_request, owner, {}, {})
            for dest, source in (("body_forwards", "forwards"), ("processed_token_positions", "padded_tokens")):
                meter[dest] = reader.reader.cost[source] - before[source]
            return obs["sites"]
        desc = [q["document"], bounds, owner]
        sites, origin = calls.run("document", desc, generate, meter.copy)
        rec = dict(public=native_request, subject=owner, sites=sites, method=MEMBER)
        port.legacy.check_record(native_request, owner, rec)
        # Execute the frozen eligibility and both ordered native input builders
        # again, consuming only the authenticated per-document numerical values.
        result = port.legacy.replay_observe(placeholder.reader, native_request, owner, rec)
        result["public"] = q
        methods.extend(["claim-transfer.run.observe", "source.check_record", "source.replay_observe"])
        if origin["origin"] == "live":
            methods.extend(["claim-transfer.SourceReader", "claim-reading.evaluate", "local_values.judgments"])
        return result

    binding = port.read_bound(placeholder, q, operand, observe, project)
    same(binding["entity"], owner, "operative owner at projection")
    same(binding["ordered_roles"], operand["downstream"]["ordered_roles"], "source role order")
    if "sites" in binding["diagnostics"]:
        same(binding["diagnostics"]["operative"], operand, "operative packet")
    eligibility = []
    if owner and "sites" in binding["diagnostics"]:
        for index, (a,b) in enumerate(bounds):
            note = q["document"][a:b]
            for x,y in port.legacy.slices(note):
                text = note[x:y]
                eligibility.append(dict(candidate=index, chars=[a+x,a+y], text=text,
                                        owner=owner, eligible=bool(port.legacy.named(text,owner))))
    return dict(binding=binding, encoding=dict(enc), operand_sha256=key(operand), eligibility=eligibility), methods
