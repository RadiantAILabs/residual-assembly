"""Frozen writer grid, lossless excerpt selection and equal-length views."""
from bisect import bisect_left
from math import ceil
import re
from .passage import LETTERS, WORD, content
from .support import sha, need, canonical, tokenizer, steps
from residual_assembly.backends.qwen35.search_prompts import TAIL

ARMS = ("scoped", "unscoped")
WIDTH = 64
STRIDE = 8
CONTEXT_CAP = 1024
OPEN = "<excerpt>\n"
CLOSE = "\n</excerpt>\n"


def encode(s):
    return tokenizer().encode(s, add_special_tokens=False)


def request(question, choices):
    return question + "\nChoices:\n" + "\n".join(f"({l}) {o}" for l,o in zip(LETTERS,choices,strict=True))


def prompt(q, texts, instruction):
    return ("<|im_start|>system\n" + instruction + "<|im_end|>\n<|im_start|>user\n"
            + "".join(OPEN + text + CLOSE for text in texts) + "\n" + q + TAIL)


def grid(doc, choices):
    enc = tokenizer()(doc, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
    ids, offsets = enc.input_ids, enc.offset_mapping
    terms = set(content(w.lower() for o in choices for w in WORD.findall(o)))
    last = len(ids)-WIDTH
    need(last >= 0, "document too short for registered width")
    windows = []
    for i in sorted(set(range(0,last+1,STRIDE)) | {last}):
        a,b = offsets[i][0], offsets[i+WIDTH-1][1]
        words = {w.lower() for w in WORD.findall(doc[a:b])}
        windows.append((len(terms & words),i,a,b))
    windows.sort(key=lambda w:(-w[0],w[1]))
    return ids, windows


def select(doc, ids, ranked):
    """Top window, then best disjoint window, then best distinct overlap, then repeat."""
    picks = []
    overlap = None
    left_ids, right_ids = encode(OPEN), encode(CLOSE)
    for score,i,a,b in ranked:
        if picks and overlap is not None and i < picks[0]["doc_tokens"][1] and i+WIDTH > picks[0]["doc_tokens"][0]:
            continue
        text = doc[a:b]
        window_ids = ids[i:i+WIDTH]
        if (encode(text) != window_ids or encode(OPEN+text+CLOSE) != left_ids+window_ids+right_ids
                or tokenizer().decode(window_ids,clean_up_tokenization_spaces=False) != text):
            continue
        start_byte = len(doc[:a].encode())
        data = text.encode()
        w = dict(doc_tokens=[i,i+WIDTH], chars=[a,b], bytes=[start_byte,start_byte+len(data)],
                 text=text, text_utf8_hex=data.hex(), sha256=sha(data), input_ids=window_ids, overlap_score=score)
        if picks and i < picks[0]["doc_tokens"][1] and i+WIDTH > picks[0]["doc_tokens"][0]:
            overlap = w
            continue
        picks.append(w)
        if len(picks)==2:
            break
    need(picks, "no lossless eligible excerpt")
    if len(picks)==1:
        picks.append(overlap or picks[0])
    return sorted(picks, key=lambda w:w["doc_tokens"][0])


def make_case(p, binding):
    doc = p.document
    doc_hash = sha(doc.encode())
    ids, all_windows = grid(doc, p.choices)
    # The full-document control is a function only of doc and the unordered term union of the options.
    broad = select(doc, ids, all_windows)
    pattern = r"\b" + r"\s+".join(map(re.escape,binding.anchor.split())) + r"\b"
    occurrences = [(m.start(),m.end()) for m in re.finditer(pattern,doc,re.I)]
    addresses = [dict(name_chars=[a,b],wide_chars=[lo,hi],narrow_chars=[x,y])
                 for (a,b),(lo,hi,_),(x,y,_) in zip(occurrences,*binding.windows,strict=True)]
    starts = [a for a,b in occurrences]
    def addressed(w):
        _,i,a,b = w
        for j in range(bisect_left(starts,a),bisect_left(starts,b)):
            lo,hi = binding.windows[0][j][:2]
            if lo<=a and occurrences[j][1]<=b<=hi:
                return True
        return False
    scoped = [w for w in all_windows if addressed(w)]
    local = select(doc, ids, scoped)
    starts_in_order = sorted(w[1] for w in all_windows)
    scoped_starts = {w[1] for w in scoped}
    mask = bytearray(ceil(len(starts_in_order)/8))
    for j,start in enumerate(starts_in_order):
        if start in scoped_starts:
            mask[j//8] |= 1 << (j%8)
    q = request(p.question,p.choices)
    inst = steps()[-2]["instruction"]
    views = {}
    for arm, chosen in zip(ARMS,(local,broad),strict=True):
        sources = [dict(w,source_id=f"{doc_hash}:{w['bytes'][0]}-{w['bytes'][1]}") for w in chosen]
        raw = prompt(q,[w["text"] for w in sources],inst)
        tokens = encode(raw)
        need(len(tokens)<=CONTEXT_CAP and tokenizer().decode(tokens,clean_up_tokenization_spaces=False)==raw,
             "writer exceeds budget or text changed")
        views[arm] = dict(sources=sources,positions=len(tokens),prompt_sha256=sha(raw.encode()),
                          input_ids_sha256=sha(canonical(tokens)))
    need(views["scoped"]["positions"]==views["unscoped"]["positions"],"unequal scored prefix lengths")
    return dict(document_sha256=doc_hash,
                document_tokens=len(ids),document_bytes=len(doc.encode()),question=p.question,options=list(p.choices),
                subject=binding.anchor,occurrences=addresses,total_grid=len(all_windows),
                scoped_grid=len(scoped),source_mask=dict(order="ascending document token start",
                    stride=STRIDE,width=WIDTH,include_tail=True,control="all grid starts",
                    starts_sha256=sha(canonical(starts_in_order)),scoped_lsb_first_hex=mask.hex()),
                views=views)


