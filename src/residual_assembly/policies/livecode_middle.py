"""Native prefix, historical handoff, block-27 source choice and writer custody."""
import math
from .livecode_source import CUT, WIDTH, choose, need
from .livecode_trust import answer, hex_sha, integer, keys

EOS = (248044, 248046)
CUE_IDS = [271,22365,6575,31626,31966,279,14688,5488,310,279,2483,1067,30,76800,279,9716,20908]


def trace(record, cap):
    for field in ("input", "trace", "answer", "receipt"):
        hex_sha(record[field])
    n = integer(record["tokens"], 1, cap)
    last = integer(record["last"], 0, 248319)
    need(n == cap or last in EOS, "incomplete token stream")


def native_answer(e):
    n = e["data"]["native"]
    keys(n, "answer input receipt trace tokens last prefix prefix_tokens markers")
    trace(n, 32768)
    hex_sha(n["prefix"])
    need(integer(n["prefix_tokens"], 1, CUT) == min(CUT, n["tokens"]), "prefix truncation")
    need(type(n["markers"]) is list and len(n["markers"]) == 3, "decoded marker counts")
    for count in n["markers"]:
        integer(count, 0, CUT)
    return answer(e, n["answer"])


def stalled_prefix(e):
    n = e["data"]["native"]
    return n["prefix_tokens"] == CUT and not any(n["markers"])


def writer_trace(r, cap):
    trace(r, cap)
    need(integer(r["block"],27,27) == 27 and integer(r["factor"],4,4) == 4 and
         integer(r["fires"],1,1) == 1 and integer(r["cap"],cap,cap) == cap, "writer settings")


def historical_writer(e, stalled, native):
    h = e["data"]["history"]
    need((h is not None) == stalled, "missing or spurious historical writer")
    if not stalled:
        return native
    keys(h, "answer receipt input trace tokens last cap block factor fires")
    writer_trace(h, 2045)
    return answer(e, h["answer"])


def window_contract(e, stalled):
    f = e["data"]["format"]
    keys(f, "samples nonnumeric structures")
    integer(f["samples"],0,1)
    for k in ("nonnumeric","structures"):
        integer(f[k],0,1000000)
    supported = f["samples"] == 1 and (f["nonnumeric"] == 0 or f["structures"] > 0)
    return stalled and (e["data"]["protocol"] == "enrolled" or supported)


def highest_mass(e, permitted):
    w = e["data"]["window"]
    need((w is not None) == permitted, "required rank and matched writer evidence")
    if not permitted:
        return -1
    keys(w, "prompt prefix control_input slot starts inputs masses rank_request rank_return rank_input native_input prompt_tokens block query_reads cue writers")
    for k in ("control_input","rank_request","rank_return","rank_input","native_input"):
        hex_sha(w[k])
    n = e["data"]["native"]
    need((w["prefix"],w["prompt"],w["native_input"]) == (n["prefix"],e["data"]["prompt"],n["input"]), "rank origin")
    need(w["control_input"] == e["data"]["history"]["input"], "head-tail input identity")
    need(w["cue"] == CUE_IDS and all(type(i) is int for i in w["cue"]) and
         integer(w["block"],27,27) == 27 and integer(w["query_reads"],1,1) == 1, "block-27 cue read")
    integer(w["prompt_tokens"],1,131072)
    starts, masses, inputs = w["starts"], w["masses"], w["inputs"]
    need(all(type(x) is list for x in (starts,masses,inputs)) and
         len(starts) == len(inputs) == len(masses) <= 122, "window vector dimensions")
    need(starts == sorted(set(starts)), "duplicate or unordered raw starts")
    for s,x,m in zip(starts,inputs,masses):
        integer(s,0,CUT-WIDTH)
        hex_sha(x)
        need(x != w["control_input"], "identical replacement slot")
        need(type(m) in (float,int) and math.isfinite(m) and 0 <= m <= 1, "attention mass")
    if w["slot"] is not None:
        integer(w["slot"],0,131072)
    else:
        need(not starts,"missing substitution slot")
    start = choose(starts,masses)
    return -1 if start is None else start


def matched_writer(e, permitted, start, handoff):
    if not permitted:
        return handoff
    w = e["data"]["window"]
    tensor = w["control_input"] if start == -1 else w["inputs"][w["starts"].index(start)]
    writers = w["writers"]
    need(type(writers) is list and 1 <= len(writers) <= 2, "matched streams")
    available = {}
    shape = None
    for r in writers:
        keys(r, "request receipt input answer trace tokens last cap ranges input_tokens standalone block factor fires")
        hex_sha(r["request"])
        writer_trace(r, 2027)
        length = integer(r["input_tokens"],1,131072)
        integer(r["standalone"],1,131072)
        need(type(r["ranges"]) is list and len(r["ranges"]) == 2 and
             all(type(v) is list and len(v) == 2 for v in r["ranges"]), "writer intervals")
        (a,b),(c,d) = r["ranges"]
        for i in (a,b,c,d):
            integer(i,0,length)
        need(a < b <= c < d < length, "writer interval bounds")
        if start != -1:
            need(c <= w["slot"] <= d-WIDTH, "writer substitution bounds")
        signature = (length,r["ranges"],r["standalone"])
        need(shape is None or signature == shape, "unmatched writer layouts")
        shape = signature
        old = available.setdefault(r["input"], r["answer"])
        need(old == r["answer"], "conflicting identical request")
    need(set(available) == {w["control_input"], tensor}, "unavailable or foreign writer input")
    return answer(e, available[tensor])
