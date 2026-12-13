"""Offline contract for ordered direct/unread search and return programs."""
from .trajectory import MISSING, Trajectory


def _facts(prompt):
    """Read only the facts block. The same phrase in a candidate passage is irrelevant."""
    if not isinstance(prompt, str) or prompt.count("\n\nNotes:\n") != 1:
        return MISSING
    before_notes = prompt.split("\n\nNotes:\n", 1)[0]
    blocks = before_notes.split("\n\nFacts in hand:\n")
    if len(blocks) > 2:
        return MISSING
    return blocks[1] if len(blocks) == 2 else ""


def _choices(values):
    if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values):
        raise ValueError("Supply a nonempty list of independently accepted string values")
    return values


def assess(reference, run):
    """Each reference read specifies its name, address and ordered input bindings."""
    expected = reference["reads"]
    answers = _choices(reference["answers"])
    notes = reference["notes"]
    if not isinstance(expected, list) or not expected or not isinstance(notes, dict):
        raise ValueError("Expected an ordered nonempty read sequence and its original notes")
    for stage in expected:
        if (not isinstance(stage.get("name"), str) or stage.get("address") not in notes
                or not isinstance(stage.get("using"), list)
                or not all(isinstance(name, str) for name in stage["using"])):
            raise ValueError("Each reference read requires a name, an original address and ordered input names")
        if "values" in stage:
            _choices(stage["values"])
    audit = Trajectory()
    producers = {}
    count = 0
    for event in run["trace"]:
        if event["op"] == "read":
            count += 1
            if count > len(expected):
                audit.check("read.name", count, None, event.get("name", MISSING))
                continue
            stage = expected[count - 1]
            audit.check("read.name", count, stage["name"], event.get("name", MISSING))
            audit.check("read.using", count, stage["using"], event.get("using", MISSING))
            fields = []
            for name in stage["using"]:
                producer = producers.get(name)
                if not producer or not isinstance(producer.get("value"), str) or "address" not in producer:
                    break
                field = name + ": " + producer["value"]
                if producer["address"] is not None:
                    if not isinstance(producer.get("source_text"), str):
                        break
                    field += "\nSource text: " + producer["source_text"]
                fields.append(field)
            if len(fields) == len(stage["using"]):
                audit.check("read.received_facts", count, "\n".join(fields), _facts(event.get("prompt")))
            else:
                audit.check("read.received_facts", count, "all named producer values and citations")
            if event.get("mode") not in ("direct", "unread"):
                audit.check("read.scorer_input", count, "independent scorer prompt and evidence")
            audit.check("read.selection", count, stage["address"], event.get("selected_address", MISSING))
            audit.check("read.address", count, stage["address"], event.get("address", MISSING))
            audit.check("read.citation", count, notes[stage["address"]], event.get("source_text", MISSING))
            if "values" in stage:
                audit.check("read.value", count, True, event["value"] in stage["values"] if "value" in event else MISSING)
        if event["op"] in ("ground", "read"):
            producers[event["name"]] = event
    audit.check("program.read_count", None, len(expected), count)
    returns = [event for event in run["trace"] if event["op"] == "return"]
    audit.check("return.count", None, 1, len(returns))
    if returns:
        audit.check("return.producer", None, reference.get("return_from", expected[-1]["name"]),
                    returns[-1].get("name", MISSING))
        if "value" in returns[-1]:
            audit.check("return.delivered", None, returns[-1]["value"], run.get("value", MISSING))
        else:
            audit.check("return.delivered", None, "recorded return value")
    audit.check("program.status", None, "returned", run.get("status", MISSING))
    audit.check("program.answer", None, True, run["value"] in answers if "value" in run else MISSING)
    report = audit.report()
    report["exact_answer"] = run.get("status") == "returned" and run.get("value") in answers
    return report
