"""Offline contract for ordered direct, unread and relation-directed search."""
import sys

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


def _check_value_input(audit, step, event, choice):
    """Verify the selected address reached the value writer's actual first body input."""
    runs = event.get("generations")
    if not isinstance(runs, list) or len(runs) != 1 or not isinstance(runs[0], dict):
        audit.check("read.writer_input", step, "one recorded value generation")
        return
    writer = runs[0]
    steps = writer.get("steps")
    ids = steps[0].get("input_ids") if isinstance(steps, list) and steps and isinstance(steps[0], dict) else None
    if not isinstance(ids, list) or not ids:
        audit.check("read.writer_input", step, "first body input token IDs")
        return
    address_pos = len(ids) - 1
    owner = "read_address" if "original" in choice else "relation_scorer"
    sources = [dict(artifact="input.tokens", producer=None, prompt_range=[0, address_pos]),
               dict(artifact="address", producer=owner, prompt_range=[address_pos, len(ids)])]
    audit.check("read.writer_sources", step, sources, writer.get("prompt_sources", MISSING))
    token = choice.get("token")
    if type(token) is int and token >= 0:
        audit.check("read.writer_address_token", step, token, ids[address_pos])
    else:
        audit.check("read.writer_address_token", step, "recorded selected token ID")


def _check_scorer(audit, step, reference, event, fields, producers, notes):
    # A host address projection may wrap the original model scorer receipt.
    choice = event.get("selection", {})
    score = choice.get("original", choice) if isinstance(choice, dict) else None
    template = reference.get("relation")
    if not template or not isinstance(score, dict) or not isinstance(score.get("prefix"), str):
        audit.check("read.scorer_input", step, "reference relation and native scorer receipt")
        return
    names = reference["using"]
    if len(fields) != len(names):
        audit.check("read.scorer_input", step, "all named scorer operands")
        return
    try:
        target = template.format_map({name: producers[name]["value"] for name in names})
    except KeyError as error:
        raise ValueError(f"Relation template names an undeclared input {error}") from error
    held = "\n".join("- " + field for field in fields) or "(none)"
    tail = "\n\nEvidence already in hand:\n" + held + "\n\nRetrieval target: " + target + "\n\n"
    audit.check("read.scorer_target", step, target, event.get("relation_key", MISSING))
    audit.check("read.scorer_input", step, True, score["prefix"].endswith(tail))
    labels = reference.get("eligible", list(notes))
    audit.check("read.scorer_eligible", step, labels, event.get("eligible", MISSING))
    suffixes = score.get("suffixes")
    if isinstance(suffixes, list) and all(isinstance(s, str) for s in suffixes):
        observed = [s.partition("\nDoes this candidate supply")[0] for s in suffixes]
        audit.check("read.scorer_passages", step, ["Candidate: " + notes[name] for name in labels], observed)
    else:
        audit.check("read.scorer_passages", step, labels)
    candidates = score.get("candidates")
    if not isinstance(candidates, list) or not candidates or any(not isinstance(row, dict) for row in candidates):
        audit.check("read.scorer_rows", step, labels)
        return
    audit.check("read.scorer_rows", step, labels, [row.get("label") for row in candidates])
    def finite(value):
        return type(value) in (float, int) and -sys.float_info.max <= value <= sys.float_info.max

    valid = all(all(finite(row.get(key)) for key in ("yes", "no", "margin"))
                and row["margin"] == row["yes"] - row["no"] for row in candidates)
    audit.check("read.scorer_margins", step, True, valid)
    if valid:
        best = max(candidates, key=lambda row: row["margin"])
        audit.check("read.scorer_winner", step, best.get("label"), score.get("address", MISSING))
        audit.check("read.scorer_delivery", step, choice.get("address", MISSING) if "address" in choice else best.get("label"),
                    event.get("selected_address", MISSING))
    _check_value_input(audit, step, event, choice)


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
            if "relation" in stage:
                audit.check("read.mode", count, "relation", event.get("mode", MISSING))
            if event.get("mode") == "relation":
                _check_scorer(audit, count, stage, event, fields, producers, notes)
            elif event.get("mode") not in ("direct", "unread"):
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
