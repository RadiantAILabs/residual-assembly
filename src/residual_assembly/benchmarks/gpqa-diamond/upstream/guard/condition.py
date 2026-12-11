"""Verify which input the compiled choice program used for its governing condition."""


def grounded_condition(receipt, packet):
    step = next((s for s in receipt["trace"] if s.get("name") == "condition"), None)
    field = receipt["artifacts"].get("condition")
    if not step or not field or step.get("status") != "ok":
        return False
    if step["op"] == "read":
        return field["address"] == "A" and field["source_text"] == packet["notes"]["A"]
    if step["op"] != "ground" or field["address"] is not None:
        return False
    source = packet["question"]
    span = field["value_span"]
    return (field["source_text"] == source and span is not None and 0 <= span[0] < span[1] <= len(source)
            and source[span[0]:span[1]].casefold() == field["value"].casefold())
