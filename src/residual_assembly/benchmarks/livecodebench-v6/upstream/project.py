"""Public-only owner side projections. Inputs and code are treated as inert UTF-8."""
import hashlib
import json
import re

from residual_assembly.policies.livecode_source import digest, need

IMAGE = "sha256:0e2133d3c24273f0d0de31dc38809feb0d4952e2b75d1530d1ef8a141cde4f1f"
REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_sha(value):
    return sha(value.encode())


def extract(answer):
    lines = answer.strip().split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2] + 1:fences[-1]]) if len(fences) >= 2 else ""


def format_features(prompt, publisher):
    """Sufficient statistics for coding/study/roster.gate, before the gate."""
    prompt = prompt.replace("\r\n", "\n")
    if publisher == "atcoder":
        sample = re.search(r"(?m)^Sample Input 1\n+(.*?)\n+Sample Output 1\n+([^\n]+)", prompt, re.S)
        other = sum(not re.fullmatch(r"-?\d+(?:\.\d+)?", v) for v in sample[1].split()) if sample else 0
    elif publisher == "leetcode":
        sample = re.search(r"(?m)^Example 1:\s*Input: *([^\n]+)\nOutput: *([^\n]+)", prompt)
        operand = re.sub(r"\b[A-Za-z_]\w*\s*(?==)", "", sample[1]) if sample else ""
        other = int(not operand) + len(re.findall(r"[^\d\s,.\[\]=+\-]", operand))
    else:
        raise ValueError("publisher format")
    stem = prompt[:sample.start()].split("\nInput\n")[0] if sample else ""
    mentions = re.findall(r"\b(graph|tree|arrays?|sequence of (?:positive )?integers)\b", stem, re.I)
    return dict(samples=int(sample is not None), nonnumeric=other, structures=len(mentions))


def public_run(raw_answer, code, method, suite, result, receipt_sha, manifest):
    """Check the original blind ID and exact stdin serialization before redaction.

    receipt_sha and manifest must come from the trusted publisher-only owner's
    authenticated manifest. A caller-supplied hash alone has no authority.
    """
    need(extract(raw_answer) == code and bool(suite), "extraction or empty suite")
    need(all(set(x) == {"input","output","testtype"} and x["testtype"] in {"functional","stdin"}
             and all(type(v) is str for v in x.values()) for x in suite), "publisher examples")
    request = dict(code=code, fn_name=method, examples=suite)
    blind = digest(request)
    request["blind_id"] = blind
    wire = text_sha(json.dumps(request))
    need(result["request_sha256"] == blind and result["wire_sha256"] == wire, "sandbox stdin")
    hashes = list(map(digest, suite))
    first = result.get("first_example")
    if first is not None:
        need(type(first) is int and 0 <= first < len(suite) and result["example_sha256"] == hashes[first],
             "first failing public example")
    return dict(image=IMAGE, revision=REVISION, manifest=manifest, receipt=receipt_sha,
                request=blind, wire=wire, suite=digest(suite), abi=digest(method), code=text_sha(code),
                answer=text_sha(raw_answer), parser=result["parser"]["status"],
                status=result["status"], exception=result.get("exception"),
                tests=result["tests"], reached=result["reached"], passed=result["passed"],
                skipped=result["skipped"], first=first, example=result.get("example_sha256"))


def vector(values, tokens, input_ids_sha, input_tokens, request_sha, receipt_sha):
    return dict(logits=values, labels=tokens, input=input_ids_sha, tokens=input_tokens,
                request=request_sha, receipt=receipt_sha)


def unwrap_public(record):
    """Accept the original verified-menu or transfer owner wrapper without reserialization."""
    old = {"manifest","request_sha256","result"}
    transfer = {"public_manifest","image","grader_revision","wire_sha256","request_sha256","result"}
    if set(record) == old:
        return record["manifest"],record["result"]
    need(set(record) == transfer and record["image"] == IMAGE and record["grader_revision"] == REVISION
         and record["wire_sha256"] == record["result"]["wire_sha256"], "publisher owner envelope")
    return record["public_manifest"],record["result"]
