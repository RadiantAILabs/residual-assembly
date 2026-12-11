"""Compile the occurrence lookup instruction sequence to its tensor kernel."""
EXPERIMENT = "Qwen3.5-4B-posttrained/experimental-occurrence-copy-bf16-v1"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MANIFEST = "a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd"
BODY=[
    'INPUT WORD_INTEGER_RECORDS',
    'MATCH_WORD ARG_ANCHOR',
    'VCOUNT THROUGH SOURCE',
    'SELECT_OCCURRENCE ARG_ORDINAL',
    'PRECEDING_WORD',
    'READ SOURCE_EMBEDDINGS',
    'WRITE FINAL_RESIDUAL',
    'CHOOSE GREEDY',
]


def parse(ops):
    if len(ops)!=len(BODY)+2 or ops[1:-1]!=BODY or ops[-1] not in ('RETURN LF','RELEASE'):
        raise ValueError('Expected the occurrence lookup sequence ending in RETURN LF or RELEASE')
    return {'occurrence': 'predecessor', 'finish': 'return_lf' if ops[-1]=='RETURN LF' else 'native'}


def build_experiment(config):
    expected = {"occurrence": "predecessor", "finish": "return_lf", "target": EXPERIMENT}
    if config != expected:
        raise ValueError("Unsupported posttrained occurrence program")
    return {"format": "tardis.qwen-plan/1", "target": EXPERIMENT, "kernel": "source_word_lookup",
            "arguments": ["anchor", "ordinal"], "operands": {"occurrence": "predecessor", "finish": "return_lf"},
            "checkpoint": {"repo": "Qwen/Qwen3.5-4B", "revision": REVISION, "manifest_sha256": MANIFEST},
            "execution": {"dtype": "bfloat16", "device": "cpu", "attention": "eager",
                          "source": "SOURCE_EMBEDDINGS", "destination": "FINAL_RESIDUAL",
                          "projection": "unrestricted_tied_lm_head", "lf": 198, "eos": 248046}}
