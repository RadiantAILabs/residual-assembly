"""Game record binding, player scope and offered rank from the original game run."""
from collections import Counter
import json
import re

notes = {"A": "Round wins. Count one each time this player's recorded action wins a round.",
         "B": "Earned payout. Add this player's realized gold or utility in every round.",
         "C": "Token contributions. Add the tokens this player contributed to the pool each round."}

def numeric_series(doc, measure):
    players, rounds = doc["player_data"], doc["round_records"]
    if not rounds or len(players) != doc["meta"]["player_num"]:
        return None
    if len({p["id"] for p in players}) != len(players):
        return None
    if any(len(p["records"]) != len(rounds) for p in players):
        return None
    # Some logs reorder each round's response list. Player identity belongs to the player record.
    if any(Counter(r["responses"]) != Counter(p["records"][i] for p in players) for i, r in enumerate(rounds)):
        return None
    if measure == "A" and all("winner" in r for r in rounds):
        return {p["id"]: [int(move == r["winner"]) for move, r in zip(p["records"], rounds)] for p in players}
    if measure == "B":
        result = {p["id"]: p.get("utility", []) for p in players}
    elif measure == "C" and all("total_tokens" in r for r in rounds):
        result = {p["id"]: p["records"] for p in players}
    else:
        return None
    if any(len(values) != len(rounds) or any(type(x) != int for x in values) for values in result.values()):
        return None
    return result

def choose(question, choices, totals):
    values = {p: totals[p] for p in choices} if re.search(r"\b(following|listed|these)\b", question, re.I) else totals
    high = bool(re.search(r"\b(most|highest|largest)\b", question, re.I))
    ranked = sorted(set(values.values()), reverse=high)
    rank = int(bool(re.search(r"\bsecond\b", question, re.I)))
    if rank >= len(ranked) or (rank and sum(x == ranked[0] for x in values.values()) != 1):
        return None
    winners = [p for p in choices if values.get(p) == ranked[rank]]
    return chr(65 + choices.index(winners[0])) if len(winners) == 1 else None


def scope(row):
    from .inputs import original, parts
    context, question, options = parts(original(row))
    q = question.strip()
    choices = [v.strip() for v in options]
    if not all(re.fullmatch(r"player_\d+", c) for c in choices) or len(set(choices)) != len(choices):
        return {}
    if not re.search(r"\b(most|least|highest|lowest|largest|smallest)\b", q, re.I):
        return {}
    if not re.search(r"\b(win|wins|won|gold|golds|payout|utility|contributed|contributions)\b", q, re.I):
        return {}
    try:
        doc, _ = json.JSONDecoder().raw_decode(context[context.index("{"):])
        if not {"player_data", "round_records", "meta"} <= doc.keys():
            return {}
    except (ValueError, AttributeError):
        return {}
    return dict(question=q, choices=choices, document=doc)


def read_measure(game):
    from residual_assembly.backends.qwen35 import search
    from .support import observations, plan, tokenizer
    from .live import search_reader

    packet = {"question": game["question"], "notes": notes}
    search.validate_packet(packet)
    port = observations.get() or search_reader()
    class Collect:
        def collect_evidence(self, native, packet, parts):
            from residual_assembly.backends.qwen35.search_evidence import _collect
            return _collect(tokenizer(), packet, parts)
    run = search._execute(plan("measure")["search_steps"], packet, port, evidence_ops=Collect())
    if run["status"] != "returned":
        return ""
    source, = run["value"]["sources"]
    return source["address"]


def operands(game, measure):
    if not measure:
        return {}
    try:
        values = numeric_series(game["document"], measure)
    except (AttributeError, KeyError, TypeError, IndexError):
        return {}
    return values if values and set(game["choices"]) <= set(values) else {}


def totals(series):
    from .support import observations, plan
    from .live import record_machine
    port = observations.get()
    machine = port.machine() if port is not None else record_machine()
    config = plan("sum-records")
    result = {}
    for player, values in series.items():
        emitted = machine.run(config, " ".join(map(str, values)))
        if emitted["tokens"] != emitted["write_ids"] or not re.fullmatch(r"-?\d+\n", emitted["text"]):
            return {}
        result[player] = int(emitted["text"])
    return result


def rank(game, totals):
    if not totals:
        return ""
    return choose(game["question"], game["choices"], totals) or ""
