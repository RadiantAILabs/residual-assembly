"""Project a genuine three-view receipt to the released rule's input schema."""
from math import isfinite
from archived_rule import rival_repeat

def require(value, message):
    if not value:
        raise ValueError(message)

def ranks(views):
    require(len(views) in (0, 3), "Incomplete rotations")
    panel = []
    for shift, view in enumerate(views):
        order, logits = view['order'], view['logits']
        require(order == [(j + shift) % 4 for j in range(4)] and len(logits) == 4
                and all(type(x) in (int, float) and isfinite(x) for x in logits), "Invalid rotation")
        choices = sorted(range(len(order)), key=lambda j: -logits[j])
        ranked = [chr(65 + order[j]) for j in choices]
        require(ranked[0] == view['choice'] and view['gap'] == logits[choices[0]] - logits[choices[1]],
                "Archived choice or gap differs")
        panel.append((ranked, view['gap']))
    return panel

def decide(views, incumbent):
    require(incumbent in (None, '', *'ABCD'), "Original incumbent ID required")
    panel = ranks(views)
    votes = [rank[0] for rank, gap in panel]
    consensus = votes[0] if votes and len(set(votes)) == 1 else None
    return rival_repeat(dict(inc=incumbent, views=panel, unanimous=consensus))
