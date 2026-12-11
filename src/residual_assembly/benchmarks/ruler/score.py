"""Official RULER grading only. The policy has no dependency on this module."""
from fractions import Fraction


def clean(text):
    return text.split("<|im_end|>", 1)[0].strip().lower()


def credit(task, text, references):
    hits = [key.lower() in clean(text) for key in references]
    return Fraction(any(hits)) if task in ("qa_1", "qa_2") else Fraction(sum(hits), len(hits))


def grade_archive(expected, reference_root):
    import gzip
    import hashlib
    import json
    from pathlib import Path

    def verify(path, sha):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Wrong grading input {path.name}")

    pins = json.loads(Path(__file__).with_name("grading-files.json").read_bytes())
    verify(expected, "9bca438e0e3fb9e427eb80ededc5bb2f47db1d931fe388730a6ee378dc9703cd")
    answers = {}
    with gzip.open(expected, "rb") as stream:
        for line in stream:
            r = json.loads(line)
            if r["id"] in answers:
                raise ValueError("Duplicate historical answer")
            answers[r["id"]] = r["public_sha256"], r["prediction"]
    totals, rows = {}, 0
    for task, sha in pins.items():
        keys = reference_root / task / "test.jsonl"
        verify(keys, sha)
        total, n = Fraction(), 0
        with keys.open("rb") as stream:
            for line in stream:
                r = json.loads(line)
                public = {name: r[name] for name in ("index", "input", "answer_prefix")}
                raw = json.dumps(public, separators=(",", ":"), sort_keys=True).encode()
                source_hash, answer = answers.pop(f"{task}/{r['index']}")
                if hashlib.sha256(raw).hexdigest() != source_hash:
                    raise ValueError("Detached key")
                total += credit(task, answer, r["outputs"])
                n += 1
        if n != 100:
            raise ValueError("Incomplete task")
        totals[task] = total
        rows += n
    if answers or len(totals) != 13:
        raise ValueError("Incomplete grade")
    return dict(rows=rows, task_credit={k: str(v) for k, v in totals.items()},
                total_credit=str(sum(totals.values())), macro_percent=str(sum(totals.values()) / 13))


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--expected", required=True, type=Path)
    args.add_argument("--reference-root", required=True, type=Path)
    options = args.parse_args()
    print(json.dumps(grade_archive(options.expected, options.reference_root), indent=2, sort_keys=True))
