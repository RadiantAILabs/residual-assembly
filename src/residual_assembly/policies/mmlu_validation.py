"""Bounded JSON interface for decoded native stages and grade-independent projections."""
import math
import re

from . import mmlu_projection as src
from .mmlu_axis import LEXICON
from .mmlu_native import LETTERS
from .mmlu_surface import accounting_source_allowed, validate_case

KINDS = {'mixed measurements','none or complement','qualified complement','conditional or uncertain',
         'component claim','scalar','zero effect','signed amount','symbolic amount','paired directions',
         'time profile','other indicator claim','nonmeasurement claim','unclassified'}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def keys(obj, required):
    need(type(obj) is dict and set(obj)==set(required.split()), 'unexpected JSON fields')


def integer(x, hi):
    return type(x) is int and 0 <= x <= hi


def text(x, maximum):
    return type(x) is str and 0 < len(x) <= maximum


def array(x, maximum):
    return type(x) is list and len(x)<=maximum


def validate_search(s):
    need(type(s) is dict and set(s) in ({'condition'}, {'condition','requested'},
                                        {'condition','requested','conclusion','logits'}), 'invalid bound stages')
    for name in set(s)-{'logits'}:
        f = s[name]
        extra = {'condition':' occurrences source_chars','requested':'','conclusion':' colon'}[name]
        keys(f, 'terminated chars control'+extra)
        need(type(f['terminated']) is bool and integer(f['chars'],4096) and
             integer(f['control'],f['chars']), 'invalid generated field shape')
        if name=='condition':
            hits, size = f['occurrences'], f['source_chars']
            need(integer(size,131072) and array(hits,size) and
                 all(integer(i,size-f['chars']) for i in hits) and hits==sorted(set(hits)), 'invalid quote positions')
        if name=='conclusion':
            need(integer(f['colon'],1), 'invalid continuation delimiter')
    if 'logits' in s:
        pairs = s['logits']
        need(array(pairs,10) and len(pairs)>=2 and all(type(p) is list and len(p)==2 and
             all(type(x) in (float,int) and abs(x)<=1e10 and math.isfinite(x) for x in p) for p in pairs),
             'invalid ordered Yes/No logits')


def validate(row):
    keys(row, 'version width native form search screen axis case ledger')
    w = row['width']
    need(type(row['version']) is int and row['version']==1 and integer(w,10) and w>=2,'invalid policy version or option width')
    n = row['native']
    keys(n, 'payloads declarations last_line channel think_closed mentions')
    need(type(n['think_closed']) is bool and n['channel'] in ('final','reasoning_incomplete')
         and array(n['payloads'],512), 'invalid native payload')
    for payload in n['payloads']:
        if isinstance(payload,str):
            need(text(payload,64) and re.fullmatch(r"[ \t]*[A-J][. '\t]*",payload),'invalid public answer payload')
        else:
            keys(payload,'chars linked_pairs leading last_upper')
            need(integer(payload['chars'],131072) and integer(payload['linked_pairs'],payload['chars'])
                 and all(type(payload[k]) is str and re.fullmatch('[A-Z]?',payload[k])
                         for k in ('leading','last_upper')), 'invalid numeric payload projection')
    for k in ('declarations','mentions'):
        need(array(n[k],32768) and all(type(v) is str and len(v)==1 and v in LETTERS for v in n[k]),'invalid native label evidence')
    need(type(n['last_line']) is str and n['last_line'] in ['',*LETTERS] and
         (not n['last_line'] or n['declarations'] and n['last_line']==n['declarations'][-1]), 'invalid terminal declaration')
    f = row['form']
    need(array(f,2) and len(f)==2 and all(integer(x,w) for x in f), 'invalid option form counts')
    if row['search'] is not None:
        validate_search(row['search'])
    counts = row['screen']
    if counts is not None:
        need(array(counts,2) and len(counts)==2 and integer(counts[0],131072) and integer(counts[1],48),
             'invalid currency or literal count')
    monetary = bool(counts and counts[0] and counts[1]>=2)
    e = row['axis']
    need(monetary == (e is not None),'missing or unexpected measured-axis evidence')
    if monetary:
        keys(e,'mode request alternatives kinds numeric supporting')
        for k,allowed in [('request',LEXICON),('alternatives',LEXICON),('kinds',KINDS)]:
            v=e[k]
            need(array(v,len(allowed)) and all(type(x) is str and x in allowed for x in v) and v==sorted(set(v)), 'invalid axis features')
        need(e['mode'] in ('explicit','implicit') and integer(e['numeric'],w) and integer(e['supporting'],w),'invalid axis counts')
    gdp = src.measured(e)=='GDP'
    case, ledger = row['case'],row['ledger']
    need(gdp==(case is not None) and gdp==(ledger is not None), 'missing or unexpected GDP source')
    if gdp:
        validate_case(case)
        need(len(case['options']) == w and accounting_source_allowed(case), 'invalid GDP source scope')
        need(src.form_counts(case['options'])==f and src.screen_counts(case,True)==counts and
             src.axis_evidence(case)==e,'source projection differs')
        keys(ledger, 'model_manifest case_sha256 call_sha256 output_sha256 output complete')
        need(type(ledger['complete']) is bool and type(ledger['output']) is str and len(ledger['output'])<=4096
             and ledger==src.ledger_evidence(case,ledger), 'GDP call binding differs')
        # Decoded ledger text is terminal data. The frozen binder handles
        # unfamiliar quotations, malformed syntax and unsupported transactions.
    return row
