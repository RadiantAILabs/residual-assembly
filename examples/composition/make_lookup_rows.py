"""Generate literal input files for shared-branch.ra and optional separate scoring labels."""

import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--answers", type=Path, help="Write a separate JSON answer key for scoring")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    rng = random.Random(args.seed)
    names = "Finch Robin Lark Heron Swan Gull Dove Hawk".split()
    colors = "blue green red black white pink brown gold".split()
    questions = ["What color is assigned to {}?", "Which color belongs to {}?", "What is the color of {}?"]
    args.directory.mkdir(parents=True, exist_ok=True)
    answers = {}
    for i in range(args.count):
        table = dict(zip(rng.sample(names, 4), rng.sample(colors, 4)))
        key = rng.choice(list(table))
        question = questions[i % len(questions)].format(key)
        data = "\n".join(f"{name}: {color}" for name, color in table.items())
        filename = f"row-{i:03}.txt"
        prompt = f"{data}\n\nQuestion: {question}\nAnswer:"
        (args.directory / filename).write_bytes(prompt.encode("utf-8"))
        answers[filename] = table[key]
    if args.answers:
        args.answers.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
