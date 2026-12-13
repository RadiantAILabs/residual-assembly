"""Offline composition contract for the fitted literal programs. No model inference."""
import re

from .trajectory import MISSING, Trajectory


def _reference(order, data, prompt, tokenizer):
    if not isinstance(data, str) or not re.fullmatch(r"(?:[a-z]+|[0-9]+)(?: (?:[a-z]+|[0-9]+))*", data):
        raise ValueError("Supply the original lowercase ASCII record list with single spaces")
    if order != "mixed_reversal" and any(c.isdigit() for c in data):
        raise ValueError("Only mixed reversal accepts numeric records")
    words = list(re.finditer(r"[a-z]+", data))
    if not words or order == "pair_swap" and len(words) % 2:
        raise ValueError("The request does not satisfy the selected program's word-count constraint")
    if order == "pair_swap":
        ordered = [word for pair in zip(words[::2], words[1::2], strict=True) for word in reversed(pair)]
    elif order == "deinterleave":
        ordered = words[::2] + words[1::2]
    elif order == "mixed_reversal":
        ordered = words[::-1]
    else:
        raise ValueError(f"Unknown literal program {order!r}")

    suffix = "Input: " + data + "\nOutput:"
    if not prompt.endswith(suffix):
        raise ValueError("The recorded prompt does not end in the supplied original data and output cue")
    origin = len(prompt) - len(suffix) + len("Input: ")
    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    positions = []
    for word in ordered:
        selected = [i for i, (a, b) in enumerate(encoding["offset_mapping"])
                    if a < origin + word.end() and b > origin + word.start()]
        if not selected:
            raise ValueError("Tokenizer returned no source position for a reference word")
        positions.extend(selected)
    return encoding["input_ids"], positions, " ".join(word.group() for word in ordered)


def _token(token, width):
    return type(token) is int and 0 <= token < width


def assess(order, data, run, tokenizer, *, eos_ids=None, config=None):
    """Score actual free-running decisions. Supply the data independently of the trace."""
    source, expected_positions, answer = _reference(order, data, run["prompt"], tokenizer)
    tokens, steps = run["tokens"], run["steps"]
    if not isinstance(tokens, list) or not isinstance(steps, list) or len(steps) != len(tokens):
        raise ValueError("Expected one trace row for every emitted token")
    if not all(_token(token, len(tokenizer)) for token in tokens):
        raise ValueError("Invalid emitted token ID")
    eos = {tokenizer.eos_token_id} if eos_ids is None else set(eos_ids)
    audit = Trajectory()
    boundary = run.get("literal_boundary", "release")
    reader = run.get("literal_reader", "fitted")
    if config is not None:
        from ..compiler import literal_plan
        literal_plan.build(config)
        if config["literal_order"] != order:
            raise ValueError("Reference program requests a different literal order")
        audit.check("program.boundary", None, config.get("literal_boundary", "release"), boundary)
        audit.check("program.reader", None, config.get("literal_reader", "fitted"), reader)
        boundary = config.get("literal_boundary", "release")
        reader = config.get("literal_reader", "fitted")
    if boundary not in ("return_lf", "release") or reader not in ("single_head", "retry_fitted", "fitted"):
        raise ValueError("Unknown literal execution policy")
    newline = None
    if boundary == "return_lf":
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        if len(newline_ids) != 1:
            raise ValueError("RETURN LF needs a single LF token")
        newline = newline_ids[0]
    retries = 0
    audit.check("input.tokens", None, source, run.get("input_ids", MISSING))
    schedule = run.get("source_schedule")
    if schedule is not None and (not isinstance(schedule, list) or
                                 any(not _token(position, len(source)) for position in schedule)):
        raise ValueError("Invalid bound schedule")
    prefix = []
    termination = None
    release_started = False
    for step, (token, row) in enumerate(zip(tokens, steps, strict=True), 1):
        if termination:
            raise ValueError("Trace contains decisions after its first terminal token")
        index = step - 1
        active = index < len(expected_positions)
        expected = expected_positions[index] if active else None
        if index:
            audit.check("decoder.feedback", step, [tokens[index - 1]], row.get("input_feedback", MISSING))
        if schedule is not None:
            audit.check("cursor.schedule", step, expected, schedule[index] if index < len(schedule) else None)
        else:
            audit.check("cursor.schedule", step, expected)
        # A schedule entry alone is evidence of intent. Current traces separately
        # record the positions passed to each fitted block's actual value read.
        audit.check("cursor.address", step, expected, row.get("source_token_position", MISSING))
        sites = [[27, expected], [31, expected]] if active else []
        if active and reader == "single_head":
            sites = [[27, expected]]
        if active and reader == "retry_fitted":
            primary = row.get("primary", {})
            audit.check("retry.address", step, expected, primary.get("source_position", MISSING))
            audit.check("retry.primary_sites", step, [[27, expected]], primary.get("read_sites", MISSING))
            if _token(primary.get("winner"), len(tokenizer)):
                retry = primary["winner"] != source[expected]
                audit.check("retry.taken", step, retry, primary.get("retry", MISSING))
                retries += int(retry)
                if not retry:
                    sites = [[27, expected]]
                    audit.check("retry.accept", step, primary["winner"], row.get("model_winner", MISSING))
            else:
                audit.check("retry.winner", step, "valid primary vocabulary winner", primary.get("winner", MISSING))
        audit.check("writer.read_sites", step, sites, row.get("read_sites", MISSING))
        if boundary == "return_lf" and index == len(expected_positions):
            audit.check("return.embedding", step, newline, row.get("return_lf_input", MISSING))
            audit.check("return.model_winner", step, newline, row.get("model_winner", MISSING))
            audit.check("return.emitted", step, newline, token)
        elif "return_lf_input" in row:
            audit.check("return.unexpected_write", step, None, row["return_lf_input"])
        audit.check("trace.emitted", step, token, row.get("emitted", MISSING))
        if active:
            audit.check("source.token", step, source[expected], row.get("source_token", MISSING))
            audit.check("writer.winner", step, source[expected], row.get("model_winner", MISSING))
            audit.check("writer.emit", step, source[expected], token)
        prefix.append(token)
        decoded = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if token in eos:
            termination = "EOS"
            line = tokenizer.decode(prefix[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        else:
            line, separator, _ = decoded.partition("\n")
            if separator:
                termination = "LF"
        if not active:
            # A trailing space before the boundary is permitted by the task's line scorer.
            if not release_started:
                release_base = tokenizer.decode(prefix[:-1], skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
                release_started = True
            suffix = line[len(release_base):] if line.startswith(release_base) else None
            audit.check("release.output", step, True, suffix is not None and not suffix.strip(" \t"))
        if termination and step < len(expected_positions):
            audit.check("content.complete", step, len(expected_positions), step)
    if not tokens:
        line = ""
    if schedule is not None:
        audit.check("cursor.length", None, len(expected_positions), len(schedule))
    if reader == "retry_fitted":
        audit.check("retry.forwards", None, 1 + len(tokens) + retries, run.get("body_forwards", MISSING))
    actual_stop = termination or "cap"
    audit.check("trace.stop", len(tokens), actual_stop, run.get("stop", MISSING))
    audit.check("program.stop", len(tokens), True, termination is not None)
    audit.check("program.answer", len(tokens), answer, line.strip(" \t"))
    audit.check("trace.line", len(tokens), line, run.get("line", MISSING))
    report = audit.report()
    known = [item for item in audit.observations if item.boundary == "writer.emit"]
    first = report["first_divergence"]
    if first and first["step"] and 1 <= first["step"] <= len(tokens):
        i = first["step"] - 1
        pos = expected_positions[i] if i < len(expected_positions) else None
        report["decision"] = dict(
            prefix=tokenizer.decode(tokens[:i], clean_up_tokenization_spaces=False),
            emitted_piece=tokenizer.decode([tokens[i]], clean_up_tokenization_spaces=False),
            expected_position=pos,
            expected_piece=tokenizer.decode([source[pos]], clean_up_tokenization_spaces=False) if pos is not None else None,
            model_winner=steps[i].get("model_winner"), source_rank=steps[i].get("source_rank"),
            source_minus_emitted=steps[i].get("source_minus_winner"),
        )
    report.update(correct_addressed_emissions=sum(item.status == "pass" for item in known),
                  scored_addressed_emissions=len(known), content_steps=len(expected_positions), terminated=bool(termination),
                  exact_answer=bool(termination) and line.strip(" \t") == answer)
    return report
