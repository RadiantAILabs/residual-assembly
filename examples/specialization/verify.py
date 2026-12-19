"""Recompute the six panel scores using only the Python standard library."""
import json
from pathlib import Path

PREDICTIONS = Path(__file__).with_name("predictions.jsonl")
# Each entry gives prompt, LoRA and RA hits, then RA repairs and losses vs LoRA.
EXPECTED = {
    ("original", "ledger"): (142, 148, 160, 12, 0),
    ("original", "depots"): (129, 136, 160, 24, 0),
    ("stress", "ledger"): (150, 157, 160, 3, 0),
    ("stress", "depots"): (93, 118, 158, 40, 0),
    ("replication", "ledger"): (154, 157, 160, 3, 0),
    ("replication", "depots"): (100, 114, 160, 46, 0),
}


def verify(path=PREDICTIONS):
    seen = set()
    counts = {key: [0] * 6 for key in EXPECTED}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        task, panel = row["task"], row["panel"]
        a, b, c, d = row["fields"]
        key = (task, a, b, c, d)
        if key in seen or any(type(n) is not int or n not in range(10) for n in row["fields"]):
            raise ValueError(f"Duplicate or invalid input {key}")
        seen.add(key)
        if task == "depots":
            left, right = a - b, c - d
            answer = "A" if left > right else "B"
            if left == right or (panel != "original" and (a-c)*(left-right) > 0):
                raise ValueError(f"Unexpected depot selection {key}")
        else:
            left, right = a + c, b + d
            answer = str(left - right)
            if left < right or (panel != "original" and (left == right or (a >= b and c >= d))):
                raise ValueError(f"Unexpected ledger selection {key}")
        if not (0 <= left <= 9 and 0 <= right <= 9 and row["ra"][:2] == [str(left), str(right)]):
            raise ValueError(f"Unexpected intermediate prediction {key}")
        prompt, lora, ra = row["prompt"] == answer, row["lora"] == answer, row["ra"][2] == answer
        values = (1, prompt, lora, ra, ra and not lora, lora and not ra)
        totals = counts[panel, task]
        for i, value in enumerate(values):
            totals[i] += value
    for key, expected in EXPECTED.items():
        if counts[key] != [160, *expected]:
            raise ValueError(f"Unexpected totals for {key}: {counts[key]}")
    return counts


if __name__ == "__main__":
    print("Panel Task N Prompt LoRA RA Repairs Losses")
    for key, values in verify().items():
        print(*key, *values)
