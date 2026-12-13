"""Run a compiled qwen.search program with request-local artifacts and handoffs."""

import re

from ...runtime.handoffs import operation
from .search_fields import _value_span, ground_field, read_field, render


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _bool(value):
    return type(value) is bool


def _verdict(value):
    return isinstance(value, str) and value in ("supported", "contradicted", "insufficient")


def validate_packet(packet):
    if not isinstance(packet, dict) or set(packet) not in (
        {"question", "notes"}, {"id", "question", "notes"}
    ):
        raise ValueError("Expected a search packet with question, notes and optional id")
    if "id" in packet and not isinstance(packet["id"], str):
        raise ValueError("Expected a string search packet id")
    if not isinstance(packet["question"], str) or not packet["question"].strip():
        raise ValueError("Expected a nonempty search question")
    if not isinstance(packet["notes"], dict):
        raise ValueError("Expected a JSON object of labeled notes")
    for label, text in packet["notes"].items():
        if not isinstance(label, str) or not re.fullmatch("[A-Z]", label):
            raise ValueError("Expected a single uppercase ASCII note label")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Expected nonempty note text for {label}")


class _Unavailable(Exception):
    """Stop execution with the originating field's public empty/invalid result."""

    def __init__(self, event):
        super().__init__(event["reason"])
        self.event = event


class _FieldReader:
    """The two actual backend calls made by search_fields, inside its parser boundary."""

    def __init__(self, execution, pc, event):
        self.execution = execution
        self.pc = pc
        self.event = event

    def emission(self, port, raw):
        port.send("after", raw, details=self.event)
        # Readers may attach diagnostics. The compiler and interpreter own the
        # instruction, eligible pool, attempt and yet-to-be-parsed address.
        if isinstance(raw, dict) and raw.keys() & self.event.keys():
            return {**raw, **self.event}
        return raw

    def ground(self, prompt):
        with self.execution.boundary(self.pc, "ground_field") as port:
            prompt = port.send("before", prompt, accepts=_text)
            self.event["prompt"] = prompt
            return self.emission(port, self.execution.native.ground(prompt))

    def read(self, prompt, notes, mode, eligible, scorer, **options):
        with self.execution.boundary(self.pc, "read_field") as port:
            prompt = port.send("before", prompt, accepts=_text,
                               details=dict(mode=mode, eligible=tuple(eligible), scorer=scorer, **options))
            self.event["prompt"] = prompt
            emission = self.execution.native.read(prompt, notes, mode, eligible, scorer, **options)
            return self.emission(port, emission)


class _Execution:
    def __init__(self, steps, packet, native, evidence_ops):
        self.steps = steps
        self.packet = packet
        self.native = native
        self.evidence_ops = evidence_ops
        self.labels = {step["label"]: pc for pc, step in enumerate(steps) if step["op"] == "label"}
        self.artifacts = {}
        self.trace = []
        self.history = []
        self.last_reads = {}
        self.pending = {}
        self.memory = None

    @property
    def evidence(self):
        if self.evidence_ops is None:
            from . import search_evidence

            self.evidence_ops = search_evidence
        return self.evidence_ops

    def record(self, step, **details):
        event = dict(step, **details)
        self.trace.append(event)
        return event

    def memory_step(self, step):
        from .search_evidence_memory import EvidenceMemory

        if self.memory is None:
            self.memory = EvidenceMemory(self.native, self.packet)
        event = self.record(step)
        if step["op"] == "store":
            self.memory.store(self.require(step["source"]), step["slot"])
            event["present"] = True
            return
        evidence = self.memory.recall(step["slot"])
        event["present"] = evidence is not None
        if evidence is None:
            event.update(status="empty", reason="empty_memory_slot")
            raise _Unavailable(event)
        self.artifacts[step["name"]] = evidence

    def require(self, name):
        if name in self.artifacts:
            return self.artifacts[name]
        if name in self.last_reads:
            raise _Unavailable(self.last_reads[name])
        raise ValueError(f"Search artifact {name!r} is unbound on this path")

    def eligible(self, step, attempted):
        excluded = set(attempted)
        if step["mode"] == "unread":
            excluded.update(self.history)
        return [label for label in self.packet["notes"] if label not in excluded]

    def handling_paths(self, name):
        """Find instructions from which a failed read can still reach an explicit observer."""
        reachable = set()
        for pc in reversed(range(len(self.steps))):
            step = self.steps[pc]
            op = step["op"]
            if op == "return":
                continue
            handles = op == "check" and step["source"] == name
            if op == "if":
                handles = step["ref"] == name or self.labels[step["label"]] in reachable
            if handles or pc + 1 in reachable:
                reachable.add(pc)
        return reachable

    def read(self, pc, step, attempted):
        name = step["name"]
        event = self.record(step, attempt=1 + len(attempted), prior_read_addresses=list(self.history))
        facts = [self.require(ref) for ref in step["using"]]
        artifact = read_field(_FieldReader(self, pc, event), self.packet, event, facts, self.eligible(step, attempted))
        if event["selected_address"] is not None:
            self.history.append(event["selected_address"])
        self.last_reads[name] = event
        if artifact is None:
            self.artifacts.pop(name, None)
            self.pending[name] = self.handling_paths(name)
        else:
            self.pending.pop(name, None)
            self.artifacts[name] = artifact

    def collect_parts(self, parts):
        evidence = self.evidence.collect_evidence(self.native, self.packet, parts)
        if (not isinstance(evidence, dict) or evidence.get("kind") != "evidence_set"
                or not isinstance(evidence.get("sources"), list) or not isinstance(evidence.get("handoff"), dict)):
            raise ValueError("Expected a typed search evidence set with sources and a handoff")
        return evidence

    def collect(self, step):
        event = self.record(step)
        parts = []
        for ref in step["sources"]:
            name, _, selector = ref.partition(".")
            parts.append((self.require(name), selector == "span"))
        evidence = self.collect_parts(parts)
        self.artifacts[step["name"]] = evidence
        event["evidence"] = evidence

    def bind_scalar(self, event, outcome, kind):
        if not isinstance(outcome, dict) or not isinstance(outcome.get("value"), str):
            raise ValueError(f"Expected a string value from search {event['op']}")
        if kind == "verdict" and not _verdict(outcome["value"]):
            raise ValueError(f"Unknown search verdict: {outcome['value']!r}")
        name = event["name"]
        self.artifacts[name] = dict(name=name, kind=kind, value=outcome["value"], address=None)
        event.update(outcome, address=None)

    def check(self, pc, step):
        name = step["source"]
        event = self.record(step)
        if name in self.last_reads:
            read = self.last_reads[name]
            event.update(attempt=read["attempt"], read_status=read["status"],
                         selected_address=read["selected_address"])
            if read["status"] != "ok":
                self.pending.pop(name, None)
                event.update(evidence=None, rendered_claim=None, reason=read["reason"])
                self.bind_scalar(event, dict(value="insufficient", sources=[]), "verdict")
                return
            parts = [(self.require(name), False)]
            with self.boundary(pc, "collect_evidence") as port:
                port.send("before", parts)
                evidence = port.send("after", self.collect_parts(parts))
        else:
            evidence = self.require(name)
        claim = self.packet["question"] if "claim_from" in step else render(step["claim"], self.require)
        with self.boundary(pc, "check_claim") as port:
            claim = port.send("before", claim, accepts=_text, details=evidence)
            event.update(evidence=evidence, rendered_claim=claim)
            outcome = self.evidence.check_claim(self.native, claim, evidence)
            port.send("after", outcome, details=event)
        self.bind_scalar(event, outcome, "verdict")

    def retry(self, pc, step, attempted, port):
        read = self.steps[pc - 2]
        last = self.last_reads[step["read"]]
        selected = last["selected_address"]
        if selected is not None:
            attempted.append(selected)
        verdict = self.require(step["check"])["value"]
        condition = port.send("before", verdict == step["state"], accepts=_bool,
                              details=dict(observed=verdict, attempted_addresses=list(attempted)))
        event = self.record(step, attempt=last["attempt"], observed=verdict,
                            attempted_addresses=list(attempted), retried=False)
        if not condition:
            event["reason"] = "condition_false"
        elif selected is None:
            event["reason"] = last.get("reason", "no_progress")
        elif len(attempted) > step["limit"]:
            event["reason"] = "limit_reached"
        elif not self.eligible(read, attempted):
            event["reason"] = "empty_candidate_pool"
        else:
            event["retried"] = True
        port.send("after", event["retried"], details=event)
        return pc - 2 if event["retried"] else pc + 1

    def branch(self, step, pc, port):
        ref = step["ref"]
        if ref in self.last_reads:
            observed = self.last_reads[ref]["status"]
            self.pending.pop(ref, None)
        else:
            observed = self.require(ref)["value"]
        taken = port.send("before", observed == step["state"], accepts=_bool, details=dict(observed=observed))
        event = self.record(step, observed=observed, taken=taken)
        port.send("after", taken, details=event)
        if taken:
            target = self.labels.get(step["label"])
            if target is None or target <= pc:
                raise ValueError("Search branch must target a later label")
            return target
        return pc + 1

    def boundary(self, pc, op):
        return operation("qwen.search", pc, op, self.steps[pc], self.packet, self.artifacts,
                         engine=getattr(self.native, "engine", None))

    def evaluate(self, pc, step, attempted, port):
        op = step["op"]
        literal = {"ground": "question", "read": "question", "write": "instruction"}.get(op)
        if literal:
            value = port.send("before", step[literal], accepts=_text,
                              details=dict(prior_read_addresses=tuple(self.history), attempted=tuple(attempted)))
            if value != step[literal]:
                step = dict(step, **{literal: value})
        else:
            port.send("before")
        if op == "return":
            artifact = self.require(step["name"])
            if artifact.get("kind") == "evidence_set":
                value, address = artifact, None
            else:
                value, address = artifact["value"], artifact["address"]
            event = self.record(step, value=value, address=address)
            return port.send("after", dict(status="returned", value=value, address=address), details=event)
        if op == "label":
            self.record(step)
        elif op == "read":
            self.read(pc, step, attempted)
        elif op == "ground":
            event = self.record(step)
            artifact = ground_field(_FieldReader(self, pc, event), self.packet, event)
            if artifact is not None:
                self.artifacts[step["name"]] = artifact
        elif op == "check":
            self.check(pc, step)
        elif op == "collect":
            self.collect(step)
        elif op in ("store", "recall"):
            self.memory_step(step)
        elif op == "write":
            event = self.record(step)
            evidence = self.require(step["source"])
            outcome = self.evidence.write_evidence(self.native, self.packet["question"],
                                                   step["instruction"], evidence)
            self.bind_scalar(event, outcome, "text")
        else:
            raise ValueError(f"Unknown search instruction: {op!r}")

        event = self.trace[-1]
        artifact = self.artifacts.get(step.get("name"))
        if op in ("ground", "read"):
            return self.finish_field(port, event, artifact)
        if op in ("check", "write"):
            accepts = _verdict if op == "check" else lambda v: isinstance(v, str)
            value = port.send("after", artifact["value"], accepts=accepts, details=event)
            if value != artifact["value"]:
                self.artifacts[step["name"]] = dict(artifact, value=value)
                event["effective"] = dict(value=value, owner="host")
        else:
            port.send("after", artifact, details=event)

    def finish_field(self, port, event, artifact):
        """Only an actual source can carry a projected field into later operations."""
        ground = event["op"] == "ground"
        address = None if ground else event["selected_address"]
        has_source = ground or address is not None
        produced = artifact["value"] if artifact is not None else None
        value = port.send("after", produced, details=event, accepts=_text if has_source else None)
        if value is None:
            return _failed(event) if ground else None
        if value != produced:
            name = event["name"]
            source = self.packet["question"] if ground else self.packet["notes"][address]
            self.artifacts[name] = dict(name=name, value=value, address=address, source_text=source,
                                        value_span=_value_span(source, value))
            event["effective"] = dict(value=value, status="ok", owner="host")
            if not ground and artifact is None:
                # Keep the original invalid emission in the trace. Future guards
                # observe the projected field at the already selected address.
                self.last_reads[name] = dict(event, status="ok")
                self.pending.pop(name)

    def run(self):
        pc = 0
        attempted = []
        while pc < len(self.steps):
            for name, paths in self.pending.items():
                if pc not in paths:
                    raise _Unavailable(self.last_reads[name])
            step = self.steps[pc]
            op = step["op"]
            with self.boundary(pc, op) as port:
                if op == "if":
                    pc = self.branch(step, pc, port)
                    continue
                if op == "retry":
                    following = self.retry(pc, step, attempted, port)
                    if following > pc:
                        attempted.clear()
                    pc = following
                    continue
                try:
                    result = self.evaluate(pc, step, attempted, port)
                except _Unavailable as error:
                    port.send("after", None, details=error.event)
                    return _failed(error.event)
                if result is not None:
                    return result
            pc += 1
        raise ValueError("Search reached the end without returning")


def _failed(event):
    return dict(status=event["status"], failed_stage=event["name"], reason=event["reason"],
                value=None, address=None)


def _execute(steps, packet, native, *, evidence_ops=None):
    execution = _Execution(steps, packet, native, evidence_ops)
    try:
        result = execution.run()
    except _Unavailable as error:
        result = _failed(error.event)
    if "id" in packet:
        result["id"] = packet["id"]
    return dict(result, artifacts=execution.artifacts, trace=execution.trace)


def execute(config, packet, native, *, evidence_ops=None):
    """Execute validated search on a supplied reader (NativeSearch for a loaded Qwen engine)."""
    from ...compiler.search_plan import build

    build(config)
    validate_packet(packet)
    return _execute(config["search_steps"], packet, native, evidence_ops=evidence_ops)


def live_search(config, checkpoint, packet):
    """Validate the call, load one frozen engine and return a JSON-serializable execution trace."""
    from ...compiler.search_plan import build

    build(config)
    validate_packet(packet)
    from .engine import Engine
    from .search_native import NativeSearch

    return _execute(config["search_steps"], packet, NativeSearch(Engine(checkpoint)))
