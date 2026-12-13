"""Released question-preserving scalar and joint jobs with typed donor routing."""
import json
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

from ....runtime.handoffs import operation
from . import intercepted
from .environment import BOUND, LANES, MODEL, QUOTE, ZERO_COST, key, read, same, sha
from .joint import DonorOrigin, FieldDonor, valid_donors

sys.path.insert(0, str(BOUND))
import receiver
from delivery import meter
same(Path(receiver.__file__).resolve(), BOUND / "receiver.py", "joint receiver release")
w = receiver.writer
c = w.candidate
same(Path(c.__file__).resolve(), QUOTE / "candidate.py", "writer release")

# These two prompt-mapping routines come from the frozen sentence handoff.
def job_record(tok, job):
    prompt, coords, role = job
    ids = tok.encode(prompt, add_special_tokens=False)
    return dict(prompt=prompt, prompt_ids=ids, addressed_prompt_chars=[list(s) for s in coords],
                role=role, job_sha256=key(job))


def map_sources(tok, q, refs, job, focal=None):
    """Match the entire variable prefix and each quote at its actual character position."""
    prompt = job[0]
    joint = focal is None
    part = "Current record\n" + ("File question: "+q["question"]+"\n" if joint else "")
    fixed, mark, tail = prompt.partition("Current record\n")
    if not mark:
        raise ValueError("missing current record")
    start = len(fixed)
    records = []
    offsets = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    for ref in refs:
        r = ref["role"]
        if joint:
            part += c.parent.compatibility_writer.arrays.ROLES[r].capitalize() + " quotations = ["
        else:
            part += r.capitalize() + " evidence:\n"
        for i, span in enumerate(ref["ranges"]):
            original = q["document"][span["start"]:span["end"]]
            text = json.dumps(original, ensure_ascii=False)[1:-1] if joint else original
            if joint:
                part += (", " if i else "") + '"'
            a = start + len(part)
            part += text
            z = start + len(part)
            same(prompt[a:z], text, "actual writer quotation")
            if joint:
                same(json.loads('"'+prompt[a:z]+'"'), original, "JSON quotation round trip")
            pos = [j for j,(u,v) in enumerate(offsets.offset_mapping) if u<z and a<v]
            records.append(dict(role=r, document_chars=[span["start"],span["end"]], original=original,
                                encoded=text, prompt_chars=[a,z], prompt_token_indices=pos,
                                prompt_token_ids=[offsets.input_ids[j] for j in pos]))
            part += '"' if joint else "\n"
        if joint:
            part += "]\n"
    if joint:
        unused = {r["role"]:dict(present=None,comparison=None) for r in refs}
        part, _ = c.parent.compatibility_writer.audit_lines(part, list(unused), unused, "masked")
        part += "Codes (" + " then ".join(c.parent.compatibility_writer.arrays.ROLES[r] for r in unused) + "):"
    else:
        part += "Question: "+q["question"]+"\n"+c.parent.audit_jobs.__globals__["CUE"][focal]
        same([v["prompt_chars"] for v in records if v["role"]==focal], [list(x) for x in job[1]],
             "target scalar addresses")
    same(prompt[start:], part, "entire current record and cue")
    return records



def run(data, reconcile, calls):
    from residual_assembly.operators.evidence_field import verify_field_donor
    calls.entries.add(c.run,c.parent.reconciliation,c.quote_job,c.parent.decode,c.receive,verify_field_donor,
                      c.parent.receipt_receiver.receive,w.job_check)
    q, refs = data["request"], data["refs"]
    tok = w.tokenizer(MODEL)
    same(json.loads(json.dumps(c.inspect())), read(QUOTE / "plan.json"), "numerical writer plan")
    roles = [row["role"] for row in refs]
    audit = dict(quotes={role: [] for role in roles}, fields={})
    raw_bytes = {}
    origins = {}
    methods = ["candidate.run", "candidate.quote_job", "writer.reconciliation", "residual_assembly.operators.evidence_field.verify_field_donor"]

    def counter():
        return meter(calls.body[0]) if "body" in calls.__dict__ else ZERO_COST.copy()

    def scalar(kind, job, capture):
        def generate():
            model = calls.body[0]
            meter(model)
            if capture:
                stream, vector = c.parent.decode(model, tok, job, True)
                same([vector.dtype,tuple(vector.shape)],[torch.bfloat16,(2560,)],"first final normalized residual")
                return [stream, vector.contiguous().view(torch.uint8).numpy().tobytes().hex()]
            return c.parent.decode(model, tok, job, False)
        value, origin = calls.run(kind, job, generate, counter)
        if kind != "quote_capture":
            w.job_check(tok, value[0] if capture else value, job)
        return value, origin

    class ReadPort:
        def quote(self, model, tokenizer, job):
            role = job[2]
            index = roles.index(role)
            k = len(audit["quotes"][role])
            context = list(refs)
            context[index] = dict(role=role, ranges=[refs[index]["ranges"][k]])
            audit["quotes"][role].append(dict(**job_record(tok, job), sources=map_sources(tok,q,context,job,role)))
            value, origin = scalar("quote", job, False)
            # Keep the numerical result independent of cache latency and origin.
            return value, dict(native_job=origin["identity"], sha256=origin["sha256"])

        def field(self, model, tokenizer, job):
            role = job[2]
            audit["fields"][role] = job_record(tok, job)
            (stream, payload), origins[role] = scalar("field", job, True)
            raw_bytes[role] = payload
            # c.run only stages vectors. Authenticate bytes and materialize the
            # selected producer after the field decision, before the receiver.
            return stream, None

    result, vectors, joint = c.run(None, tok, q, refs, ReadPort())
    same(result["roles"], roles, "ordered scalar roles")
    raw_fields = result["fields"].copy()
    decisions = {}
    chosen_bytes = {}
    audit["joint"] = dict(**job_record(tok,joint), sources=map_sources(tok,q,refs,joint), batch_size=len(LANES))
    writer = dict(status="abstained", result=None, jobs=audit, raw_fields=raw_fields,
                  raw_field_bytes=raw_bytes, decisions=decisions, quotes=result["quotes"], field_bytes=chosen_bytes)
    for role in roles:
        try:
            raw=bytes.fromhex(raw_bytes[role])
            if len(raw)!=2560*2 or sha(raw)!=raw_fields[role]["state_sha256"]:
                raise ValueError("producer bytes disagree with the raw field state")
        except (TypeError, ValueError) as exc:
            writer["reason"]="field payload verification failed: " + str(exc)
            return writer, methods
    for index, role in enumerate(roles):
        quotes = [claim["stream"] for claim in result["quotes"][role]]
        decision = decisions[role] = reconcile(role, quotes, raw_fields[role])
        if decision["state"] == "abstain":
            continue
        donor = decision["donor"]
        if donor["kind"] == "field":
            stream, payload = raw_fields[role], raw_bytes[role]
        elif donor["kind"] == "quote":
            k = donor["index"]
            job = c.quote_job(q["question"], q["document"], refs, index, refs[index]["ranges"][k])
            # Scalar quote archives contain the first-state hash but not its
            # bytes. Only the original full quote job can materialize that state.
            capture, origins[role] = scalar("quote_capture", job, True)
            stream = None
            try:
                stream, payload = capture
                w.job_check(tok, stream, job)
                for name in ("prompt", "role", "text", "token_ids", "stop", "state_sha256", "greedy_trace", "first_decision"):
                    same(stream[name], quotes[k][name], name)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                writer["reason"] = "quote donor could not be authenticated: " + str(exc)
                writer["failed_capture"] = dict(role=role, index=k, stream=stream)
                return writer, methods
        else:
            raise ValueError("unknown native producer")
        first_id = stream["token_ids"][0]
        first_piece = tok.decode([first_id], skip_special_tokens=False)
        if first_piece != stream["first_decision"]["winner"] or first_piece.lstrip(" ").casefold() != decision["value"].casefold():
            writer["reason"] = "donor first token does not encode the complete typed value"
            writer["failed_donor"] = dict(role=role, token_id=first_id, decoded=first_piece, decision=decision)
            return writer, methods
        try:
            data_bytes=bytes.fromhex(payload)
            if len(data_bytes) != 2560*2:
                raise ValueError("invalid BF16 donor byte width")
            verify_field_donor(decision, stream, data_bytes)
        except (TypeError, ValueError) as exc:
            writer["reason"] = "donor verification failed: " + str(exc)
            return writer, methods
        result["fields"][role] = stream
        chosen_bytes[role] = payload
        vectors["reconciled", role] = torch.frombuffer(bytearray.fromhex(payload), dtype=torch.bfloat16)
    rejected = [r for r in roles if decisions[r]["state"] == "abstain"]
    if rejected:
        writer["reason"] = ", ".join(r + ": " + decisions[r]["reason"] for r in rejected)
        return writer, methods

    description = [joint, q["doc_id"], roles, LANES, [result["fields"][r]["state_sha256"] for r in roles]]
    def receive():
        model = calls.body[0]
        meter(model)
        pick = c.parent.pick
        def release_pick(arm, *args):
            return pick("primary" if arm == "primary" else "zero", *args)
        with patch.object(c.parent, "ARMS", LANES), patch.object(c.parent, "pick", release_pick):
            streams = c.receive(model, tok, joint, result, vectors, q["doc_id"])
        return dict(streams={lane: streams[lane] for lane in LANES[:2]},
                    filler_token_ids=[streams[lane]["token_ids"] for lane in LANES[2:]])
    if not intercepted():
        value, origin = calls.run("joint", description, receive, counter)
    else:
        scope = key([q, refs])
        request_digest = key(q)
        issued = []
        for role in roles:
            decision = decisions[role]
            donor = decision["donor"]
            origin = DonorOrigin(role, decision["value"], donor["kind"], donor["index"], request_digest,
                                 origins[role]["identity"], origins[role]["sha256"],
                                 donor["state_sha256"], donor["first_token_id"])
            issued.append(FieldDonor(origin, vectors["reconciled", role]))
        issued = tuple(issued)
        artifacts = dict(roles=tuple(roles), joint=deepcopy(joint), ordered_spans=deepcopy(refs),
                         decisions=deepcopy(decisions), jobs=deepcopy(audit))
        if calls.replay:
            # A cached joint records a completed call. There is no receiver model here.
            with operation("qwen.evidence", 4, "joint_replay", {"op": "evidence.receive"}, q, artifacts) as port:
                port.send("before", issued, details=dict(cache="immutable", engine=None))
                same(key([q, refs]), scope, "original joint request and ordered spans")
                value, origin = calls.run("joint", description, receive, counter)
                port.send("after", deepcopy(value), details=deepcopy(origin))
        else:
            model = calls.body[0]
            engine = SimpleNamespace(model=model, body=model.model, tok=tok, head=model.get_output_embeddings())
            artifacts.update(engine=engine, cache="bypassed")
            with operation("qwen.evidence", 4, "joint_receiver", {"op": "evidence.receive"}, q, artifacts) as port:
                def route():
                    rows = port.send("before", issued, details=artifacts, accepts=lambda rows: valid_donors(rows, issued))
                    same(key([q, refs]), scope, "original joint request and ordered spans")
                    # Even a pure observer has borrowed mutable tensor storage.
                    if not valid_donors(rows, issued):
                        raise ValueError("receiver donor differs from the authenticated native state")
                    for row in rows:
                        vectors["reconciled", row.origin.role] = row.state

                _, before = calls.run_live("joint_handoff", description, model, route)
                value, origin = calls.run_live("joint", description, model, receive)
                _, after = calls.run_live("joint_observation", description, model,
                                          lambda: port.send("after", value, details=origin))
            writer["joint_execution"] = dict(cache="bypassed", donors=[asdict(row.origin) for row in issued],
                                             calls=[before, origin, after])
    methods.extend(["writer.receipt_receiver.receive" if origin["origin"]=="live" else "authenticated joint cache",
                    "writer.job_check", "cursor.second_slot"])
    same(value["filler_token_ids"], [value["streams"]["zero"]["token_ids"]]*3, "numerical filler lanes")
    for lane, stream in value["streams"].items():
        w.job_check(tok, stream, joint)
        cursor = []
        used = set()
        for step in range(len(stream["token_ids"])):
            slot = receiver.second_slot(tok, stream["token_ids"][:step], used)
            if slot is not None:
                cursor.append((step, slot))
                used.add(slot)
        same([(e["step"],e["slot"]) for e in stream["transfers"]], cursor, "actual cursor sites")
        for e in stream["transfers"]:
            role = roles[e["slot"]]
            same([e["requested_role"],e["prefix_ids"],e["winner"]],
                 [role,stream["token_ids"][:e["step"]],stream["token_ids"][e["step"]]], "receiver placement")
            if lane == "primary":
                state = result["fields"][role]
                same([e["gain"],e["donor"]["role"],e["donor"]["request"],e["donor"]["state_sha256"],
                      e["applied_sha256"],e["winner"]],
                     [1,role,q["doc_id"],state["state_sha256"],sha(bytes.fromhex(chosen_bytes[role])),
                      state["token_ids"][0]], "applied role-aligned native donor")
            else:
                same([e["gain"],e["donor"],e["applied_sha256"],e["winner"]],
                     [0,None,e["native_sha256"],e["native_winner"]], "numerical zero lane")
    result["joint"] = value["streams"]
    writer.pop("quotes")
    writer.update(status="complete", result=result, lanes=LANES, filler_token_ids=value["filler_token_ids"], budget=12)
    return writer, methods
