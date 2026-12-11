"""Run a compiled qwen.search program with private, per-request artifacts."""

import re

from .search_fields import _value_span, ground_field, read_field, render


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

    def read(self, step, attempted=()):
        name = step["name"]
        event = self.record(step, attempt=1 + len(attempted), prior_read_addresses=list(self.history))
        facts = [self.require(ref) for ref in step["using"]]
        artifact = read_field(self.native, self.packet, event, facts, self.eligible(step, attempted))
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
        if kind == "verdict" and outcome["value"] not in ("supported", "contradicted", "insufficient"):
            raise ValueError(f"Unknown search verdict: {outcome['value']!r}")
        name = event["name"]
        self.artifacts[name] = dict(name=name, kind=kind, value=outcome["value"], address=None)
        event.update(outcome, address=None)

    def check(self, step):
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
            evidence = self.collect_parts([(self.require(name), False)])
        else:
            evidence = self.require(name)
        claim = self.packet["question"] if "claim_from" in step else render(step["claim"], self.require)
        event.update(evidence=evidence, rendered_claim=claim)
        outcome = self.evidence.check_claim(self.native, claim, evidence)
        self.bind_scalar(event, outcome, "verdict")

    def retry(self, pc, step):
        read, check = self.steps[pc - 2:pc]
        attempted = []
        for retries_done in range(step["limit"] + 1):
            last = self.last_reads[step["read"]]
            selected = last["selected_address"]
            if selected is not None:
                attempted.append(selected)
            verdict = self.require(step["check"])["value"]
            event = self.record(step, attempt=last["attempt"], observed=verdict,
                                attempted_addresses=list(attempted), retried=False)
            if verdict != step["state"]:
                event["reason"] = "condition_false"
            elif selected is None:
                event["reason"] = last.get("reason", "no_progress")
            elif retries_done == step["limit"]:
                event["reason"] = "limit_reached"
            elif not self.eligible(read, attempted):
                event["reason"] = "empty_candidate_pool"
            else:
                event["retried"] = True
                self.read(read, attempted)
                self.check(check)
                continue
            return

    def branch(self, step, pc):
        ref = step["ref"]
        if ref in self.last_reads:
            observed = self.last_reads[ref]["status"]
            self.pending.pop(ref, None)
        else:
            observed = self.require(ref)["value"]
        taken = observed == step["state"]
        self.record(step, observed=observed, taken=taken)
        if taken:
            target = self.labels.get(step["label"])
            if target is None or target <= pc:
                raise ValueError("Search branch must target a later label")
            return target
        return pc + 1

    def run(self):
        pc = 0
        while pc < len(self.steps):
            for name, paths in self.pending.items():
                if pc not in paths:
                    raise _Unavailable(self.last_reads[name])
            step = self.steps[pc]
            op = step["op"]
            if op == "return":
                artifact = self.require(step["name"])
                if artifact.get("kind") == "evidence_set":
                    value, address = artifact, None
                else:
                    value, address = artifact["value"], artifact["address"]
                self.record(step, value=value, address=address)
                return dict(status="returned", value=value, address=address)
            if op == "if":
                pc = self.branch(step, pc)
                continue
            if op == "label":
                self.record(step)
            elif op == "read":
                self.read(step)
            elif op == "ground":
                event = self.record(step)
                artifact = ground_field(self.native, self.packet, event)
                if artifact is None:
                    raise _Unavailable(event)
                self.artifacts[step["name"]] = artifact
            elif op == "check":
                self.check(step)
            elif op == "retry":
                self.retry(pc, step)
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
            pc += 1
        raise ValueError("Search reached the end without returning")


def _execute(steps, packet, native, *, evidence_ops=None):
    execution = _Execution(steps, packet, native, evidence_ops)
    try:
        result = execution.run()
    except _Unavailable as error:
        event = error.event
        result = dict(status=event["status"], failed_stage=event["name"], reason=event["reason"],
                      value=None, address=None)
    if "id" in packet:
        result["id"] = packet["id"]
    return dict(result, artifacts=execution.artifacts, trace=execution.trace)


def live_search(config, checkpoint, packet):
    """Validate the call, load one frozen engine and return a JSON-serializable execution trace."""
    from ...compiler.search_plan import build

    build(config)
    validate_packet(packet)
    from .engine import Engine
    from .search_native import NativeSearch

    return _execute(config["search_steps"], packet, NativeSearch(Engine(checkpoint)))
