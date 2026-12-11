def decisions(slot, survivors):
    orders = {a:v["order"] for a,v in slot["scores"].items()}
    orders["host_order"] = list(range(len(slot["candidates"])))
    result = {}
    for arm,order in orders.items():
        label = next((i for i in order if i in survivors), None)
        result[arm] = dict(label=label, rank=(order.index(label)+1 if label is not None else None),
                           survivor_ranks={str(i):order.index(i)+1 for i in survivors})
    return result
