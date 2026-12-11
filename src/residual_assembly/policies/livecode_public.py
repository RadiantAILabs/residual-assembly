"""Host policy over authenticated publisher-only sandbox and Qwen reads."""
import math
from itertools import product

from .livecode_edits import options, splice
from .livecode_inverse import propose
from .livecode_source import need
from .livecode_trust import EMPTY, answer, extract, hex_sha, integer, keys, sha_text

IMAGE = "sha256:0e2133d3c24273f0d0de31dc38809feb0d4952e2b75d1530d1ef8a141cde4f1f"
REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
SYNTAX = ("SyntaxError","IndentationError","TabError")


def public_result(p, src):
    """A completed, sealed publisher request, including ordered early-stop accounting."""
    keys(src, "answer code run")
    hex_sha(src["answer"])
    hex_sha(src["code"])
    v = src["run"]
    if v is None:
        need(src["code"] == EMPTY, "missing isolated execution")
        return
    keys(v, "image revision manifest receipt request wire suite abi code answer parser status exception tests reached passed skipped first example")
    for k in ("manifest","receipt","request","wire"):
        hex_sha(v[k])
    need((v["image"],v["revision"]) == (IMAGE,REVISION), "sandbox owner ABI")
    need((v["answer"],v["code"],v["suite"],v["abi"]) ==
         (src["answer"],src["code"],p["suite"],p["abi"]) and src["code"] != EMPTY, "foreign publisher receipt")
    n = len(p["examples"])
    for k in ("tests","reached","passed","skipped"):
        integer(v[k],0,n)
    need(v["tests"] == n == v["reached"] + v["skipped"] and v["passed"] <= v["reached"], "public counts")
    need(v["parser"] in ("valid", *SYNTAX), "unknown sandbox parse result")
    if v["status"] == "pass":
        need(v["parser"] == "valid" and v["passed"] == v["reached"] == n > 0 and v["skipped"] == 0
             and v["first"] is None and v["example"] is None and v["exception"] is None, "incomplete public pass")
    else:
        need(v["status"] in ("mismatch","program_failure"), "infrastructure or incomplete publisher evidence")
        i = integer(v["first"],0,n-1)
        need(i == v["passed"] and p["examples"][i] == v["example"], "public failure binding")
        need(v["reached"] == (i+1 if v["parser"] == "valid" else 0), "public first failure")
        if v["status"] == "mismatch":
            need(v["exception"] is None and v["parser"] == "valid", "invalid publisher mismatch")
        else:
            need(type(v["exception"]) is str and v["exception"].isascii() and v["exception"].isidentifier()
                 and len(v["exception"]) <= 64, "invalid exception class")


def publisher_source(e, middle):
    p = e["data"]["public"]
    if p is None:
        return None
    keys(p, "suite abi examples middle history alternates inverse menu" + (" diagnostic" if "diagnostic" in p else ""))
    hex_sha(p["suite"])
    hex_sha(p["abi"])
    need(type(p["examples"]) is list and 1 <= len(p["examples"]) <= 128, "publisher example list")
    for ex in p["examples"]:
        hex_sha(ex)
    src = p["middle"]
    public_result(p, src)
    need(src["answer"] == middle["sha"], "publisher source differs from writer")
    if middle["raw"] is not None:
        need(sha_text(extract(middle["raw"])) == src["code"], "middle extraction")
    return dict(source=src, raw=middle["raw"])


def derived(p, src, raw):
    public_result(p, src)
    if raw is not None:
        need(sha_text(raw) == src["answer"] and sha_text(extract(raw)) == src["code"], "candidate byte identity")
    return dict(sha=src["answer"],raw=raw)


def inverse_proposal(e, source):
    if source is None:
        return None
    inv = e["data"]["public"]["inverse"]
    run = source["source"]["run"]
    can_propose = run is not None and run["status"] == "mismatch"
    raw = source["raw"]
    patch = None
    if raw is not None and can_propose:
        patch = propose(extract(raw))
        if patch is not None and "```" in patch["code"]:
            patch = None
        need((patch is not None) == (inv is not None), "inverse nomination differs")
    if inv is None:
        return None
    need(can_propose, "unexpected inverse receipt")
    keys(inv, "base producer consumer candidate reads")
    need(inv["base"] == source["source"]["code"], "inverse source")
    for name in ("producer","consumer"):
        items = inv[name]
        need(type(items) is list and 0 < len(items) <= 4096 and items == sorted(set(items)), "AST witnesses")
        for i in items:
            integer(i,1,100000)
    edited = None
    if patch is not None:
        need(patch["producer_lines"] == inv["producer"] and patch["consumer_lines"] == inv["consumer"], "inverse spans")
        edited = "```python\n" + patch["code"] + "\n```"
    result = derived(e["data"]["public"],inv["candidate"],edited)
    need(result["sha"] != source["source"]["answer"], "identity inverse")
    return result


def scores(v, labels, limit):
    keys(v, "logits labels input tokens request receipt")
    for k in ("input","request","receipt"):
        hex_sha(v[k])
    integer(v["tokens"],1,limit)
    need(v["labels"] == labels and all(type(i) is int for i in v["labels"]), "forced vocabulary")
    logits = v["logits"]
    need(type(logits) is list and len(logits) == len(labels) and all(type(x) in (int,float)
         and math.isfinite(x) for x in logits), "Qwen score vector")
    return logits


def inverse_read(e, inversion):
    if inversion is None:
        return False
    reads = e["data"]["public"]["inverse"]["reads"]
    keys(reads, "addressed generic")
    baseline = scores(reads["generic"],[357,417],1024)
    logits = scores(reads["addressed"],[357,417],1024)
    need(reads["addressed"]["input"] == reads["generic"]["input"] and len(baseline) == 2, "inverse matched input")
    return logits[1] > logits[0]


def inverse_public_pass(e, source, inversion, middle):
    if inversion is not None and source["source"]["run"]["status"] == "mismatch":
        if e["data"]["public"]["inverse"]["candidate"]["run"]["status"] == "pass":
            return inversion
    return middle


def index_error(src):
    v = src["run"]
    return bool(v and v["status"] == "program_failure" and v["exception"] == "IndexError"
                and v["reached"] > 0 and v["parser"] == "valid")


def index_base(e, source, handoff):
    if source is None:
        return None
    p = e["data"]["public"]
    need(type(p["alternates"]) is list and len(p["alternates"]) <= 2, "alternate inventory")
    h = p["history"]
    if h is not None:
        public_result(p,h)
        need(h["answer"] == handoff["sha"], "historical syntax source")
        if handoff["raw"] is not None:
            need(sha_text(extract(handoff["raw"])) == h["code"], "historical extraction")
    diagnostic = p.get("diagnostic")
    if diagnostic is not None:
        keys(diagnostic, "answer code suite abi request receipt exception index example")
        for k in ("code","request","receipt"):
            hex_sha(diagnostic[k])
        need(diagnostic["answer"] == handoff["sha"] and diagnostic["suite"] == p["suite"]
             and diagnostic["abi"] == p["abi"], "historical diagnostic source")
        n = integer(diagnostic["index"],0,len(p["examples"])-1)
        need(diagnostic["example"] == p["examples"][n] and type(diagnostic["exception"]) is str
             and diagnostic["exception"].isidentifier(), "historical diagnostic example")
        if handoff["raw"] is not None:
            need(diagnostic["code"] == sha_text(extract(handoff["raw"])), "historical diagnostic code")
        if h:
            need(h["run"]["request"] == diagnostic["request"] and h["run"]["exception"] == diagnostic["exception"],
                 "historical diagnosis differs from publisher run")
    alts = {}
    for item in p["alternates"]:
        keys(item,"kind request receipt source")
        hex_sha(item["request"])
        hex_sha(item["receipt"])
        k = item["kind"]
        need(k in ("addressed_repair","zero_bias_retry") and k not in alts, "alternate writer provenance")
        s = item["source"]
        public_result(p,s)
        parent = answer(e,s["answer"])
        if parent["raw"] is not None:
            need(sha_text(extract(parent["raw"])) == s["code"], "alternate extraction")
        alts[k] = dict(source=s,raw=parent["raw"])
    if source["source"]["code"] != EMPTY:
        return source
    if h and h["run"] and h["run"]["exception"] in SYNTAX:
        for k in ("addressed_repair","zero_bias_retry"):
            if k in alts and index_error(alts[k]["source"]):
                return alts[k]
    return None


def index_options(e, base):
    p = e["data"]["public"]
    m = p["menu"] if p else None
    if m is None:
        # Supported source location with no enumerable operand is represented
        # by a zero-arity menu, distinct from an uninspected IndexError.
        need(base is None or not index_error(base["source"]), "index failure requires a location receipt")
        return []
    need(base is not None and index_error(base["source"]), "unqualified index base")
    keys(m,"origin base line statement location arity candidates reads")
    need((m["origin"],m["base"]) == (base["source"]["answer"],base["source"]["code"]), "index source")
    line = integer(m["line"],1,100000)
    hex_sha(m["location"])
    hex_sha(m["statement"])
    arity = integer(m["arity"],0,2)
    expected = list(product((0,-1,1),repeat=arity)) if arity else []
    need(type(m["candidates"]) is list and len(m["candidates"]) == len(expected), "incomplete fixed menu")
    raw = base["raw"]
    literal = []
    if raw is not None:
        code = extract(raw)
        lines = code.splitlines()
        need(line <= len(lines) and sha_text(lines[line-1].strip()) == m["statement"], "source location")
        literal = options(code,line,lines[line-1].strip())
        need(len(literal) == len(expected), "AST option count")
    result = []
    for i,(offset,c) in enumerate(zip(expected,m["candidates"])):
        keys(c,"answer code run offsets")
        need(c["offsets"] == list(offset) and all(type(x) is int for x in c["offsets"]), "index offset order")
        src = {k:c[k] for k in ("answer","code","run")}
        edited = None
        if raw is not None:
            need(literal[i]["offsets"] == list(offset), "AST option disagreement")
            edited = splice(raw,code,literal[i]["code"],extract)
        proposal = derived(p,src,edited)
        need(src["run"] is not None, "missing menu sandbox result")
        if i == 0:
            need((c["answer"],c["code"],c["run"]["wire"],c["run"]["request"]) ==
                 (m["origin"],m["base"],base["source"]["run"]["wire"],base["source"]["run"]["request"]),
                 "identity option wire")
        result.append(proposal)
    if not result:
        need(m["reads"] == {}, "unexpected empty-menu scores")
    return result


def public_example_survivors(e, edits):
    if not edits:
        return []
    cs = e["data"]["public"]["menu"]["candidates"]
    return [i for i,c in enumerate(cs) if c["run"]["status"] == "pass"]


def menu_read(e, edits):
    if not edits:
        return []
    reads = e["data"]["public"]["menu"]["reads"]
    keys(reads,"generic targeted")
    labels = list(range(15,15+len(edits)))
    scores(reads["generic"],labels,8191)
    logits = scores(reads["targeted"],labels,8191)
    return sorted(range(len(edits)),key=lambda i:(-logits[i],i))


def first_passing_edit(edits, admitted, order, middle):
    for i in order:
        if i in admitted:
            return edits[i] if i else middle
    return middle


def conflict_safe_union(middle, inverse, menu):
    if inverse["sha"] == middle["sha"]:
        return menu
    if menu["sha"] in (middle["sha"],inverse["sha"]):
        return inverse
    return middle
