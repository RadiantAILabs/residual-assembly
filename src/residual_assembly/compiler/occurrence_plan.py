"""Compile the occurrence lookup instruction sequence to its tensor kernel."""
TARGET='Qwen3.5-4B-Base/occurrence-copy-bf16-v1'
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


def build(config):
    if config.keys()!={'occurrence','finish'} or config['occurrence']!='predecessor' or config['finish'] not in ('return_lf','native'):
        raise ValueError('Invalid occurrence kernel operands')
    return {'format':'tardis.qwen-plan/1','target':TARGET,'kernel':'source_word_lookup',
            'arguments':['anchor','ordinal'],'operands':config}
