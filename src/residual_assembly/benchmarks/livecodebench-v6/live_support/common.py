import hashlib
import itertools
import json

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


MODEL = 'a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd'
REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
CUT, LIMIT = 30720, 32768
EOS = {248044, 248046}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def settings(case_id):
    seed = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], 'big')
    return dict(seed=seed, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0, max_new_tokens=LIMIT)


def replay(token_ids, tok):
    prefix = token_ids[:CUT]
    partial = tok.decode(prefix, skip_special_tokens=False)
    trigger = len(prefix)==CUT and all(mark not in partial for mark in ('</think>', '<|im_end|>', '<|endoftext|>'))
    audit = dict(trigger=trigger, prefix_length=len(prefix),
                 prefix_sha256=hashlib.sha256(json.dumps(prefix).encode()).hexdigest())
    if not trigger:
        return audit, None
    reduced = []
    for token, group in itertools.groupby(prefix):
        reduced.extend([token]*min(8, sum(1 for _ in group)))
    draft = tok.decode(reduced[:384],skip_special_tokens=True)+"\n[...]\n"+tok.decode(reduced[-1408:],skip_special_tokens=True)
    return audit, draft


