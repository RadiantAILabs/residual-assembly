"""Grade-independent projections of one public case and its Qwen emissions."""
import hashlib
import json
import re

from . import mmlu_extraction as extract
from .mmlu_axis import structure
from .mmlu_calculation import bindings
from .mmlu_currency import CURRENCY
from .mmlu_native import LETTERS, MENTION

MODEL = 'a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd'
POSITIONAL = re.compile(r'\b(?:all|none|both|either|any) of (?:the )?(?:above|below|these|those)|\b(?:option|choice|answers?)\s+[A-J]\b|\b[A-J]\s+(?:and|or)\s+[A-J]\b', re.I)
TERMINATOR = re.compile(r'<\|im_end\|>|<\|endoftext\|>|[\r\n]')
DEC = re.compile(r'Answer:[ \t]*([A-J])')


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def case_from_prompt(prompt):
    body = prompt.split('\n\n', 1)[1]
    starts = list(re.finditer(r'(?m)^A\) ', body))
    if not starts:
        raise ValueError('missing original alternatives')
    pos = starts[-1].start()
    slots = re.split(r'(?m)^([A-J])\) ', body[pos:])
    if ''.join(slots[1::2]) != LETTERS[:len(slots[1::2])] or not 2 <= len(slots[1::2]) <= 10:
        raise ValueError('unordered or missing alternatives')
    return {'stem': body[:pos].strip(), 'options': [s.strip() for s in slots[2::2]]}


def payload_evidence(raw, labels):
    if re.fullmatch(r"[ \t]*[A-J][. '\t]*", raw):
        return raw
    candidate = extract._normalize_extracted_answer(raw).strip().strip("*_` \t\n\r.,;:")
    matches = [m for m in extract.CHOICE_LETTER_PATTERN.finditer(candidate) if m[1].upper() in labels]
    pairs = sum(a[1].upper()!=b[1].upper() and
                bool(extract.CHOICE_LIST_SEPARATOR_PATTERN.fullmatch(candidate[a.end(1):b.start(1)]))
                for a,b in zip(matches,matches[1:]))
    lead = extract.LEADING_CHOICE_LETTER_PATTERN.match(candidate)
    last = extract.LAST_STANDALONE_CHOICE_LETTER_PATTERN.search(candidate)
    first = lead[1].upper() if lead else ''
    if len(candidate)==1:
        letter = candidate.upper()
        first = letter if len(letter)==1 and 'A'<=letter<='Z' else ''
    return dict(chars=len(candidate), linked_pairs=pairs, leading=first, last_upper=last[0] if last else '')


def native_evidence(prediction, raw_generation, channel, width):
    """Preserve actual short final payloads and all conflict mentions, in order."""
    labels = LETTERS[:width]
    thought, separator, _ = raw_generation.partition('</think>')
    lines = prediction.strip().splitlines()
    declarations = [m[1] for line in lines if (m := DEC.fullmatch(line.strip()))]
    last = DEC.fullmatch(lines[-1].strip()) if lines else None
    return dict(payloads=[payload_evidence(p,labels) for p in extract._answer_payloads(prediction,None)],
                declarations=declarations, last_line=last[1] if last else '',
                channel=channel, think_closed=bool(separator),
                mentions=[m[1] for m in MENTION.finditer(thought) if m[1] in labels])


def native_choice(native, width):
    for payload in reversed(native['payloads']):
        if isinstance(payload,str):
            label = extract._extract_choice_letter(payload, set(LETTERS[:width]))
        else:
            label = payload['leading'] or payload['last_upper']
            if payload['linked_pairs'] or label not in LETTERS[:width]:
                label = ''
        if label:
            return label
    return ''


def form_counts(options):
    return [sum(not s for s in options), sum(bool(POSITIONAL.search(s)) for s in options)]


def conflicts(native, width, form, ordinary):
    if not ordinary or not native['think_closed'] or any(form):
        return []
    mentions = set(native['mentions']) & set(LETTERS[:width])
    return sorted(mentions | {ordinary}) if mentions - {ordinary} else []


def axis_evidence(case):
    """Strip lexical content while retaining the inputs to the registered axis rule."""
    s = structure(case)
    opts = s['options']
    names = sorted({h['axis'] for h in (s['request'] or {}).get('mentions', []) if h['role']=='axis'})
    kinds = sorted({o['kind'] for o in opts})
    supporting = {o['text'].strip().casefold() for o in opts if o['axes'] and
                  o['kind'] in ('zero effect', 'signed amount', 'symbolic amount')}
    return dict(mode=s['mode'], request=names, alternatives=sorted({a for o in opts for a in o['axes']}),
                kinds=kinds, numeric=sum(o['value'] is not None for o in opts), supporting=len(supporting))


def measured(e):
    if e is None:
        return ''
    kinds, names, axes = set(e['kinds']), e['request'], e['alternatives']
    if kinds & {'unclassified', 'mixed measurements', 'paired directions'} or len(names)>1 or len(axes)>1:
        return ''
    if e['mode']=='explicit':
        if len(names)==1 and (not axes or axes==names) and (e['numeric'] or 'time profile' in kinds):
            return names[0]
    elif len(axes)==1 and e['supporting']>=2 and not kinds & {'time profile','scalar'}:
        return axes[0]
    return ''


def screen_counts(case, screened):
    if not screened:
        return None
    return [len(list(CURRENCY.finditer(case['stem']))), len(bindings(case['stem']))]


def field(raw, source=None, continuation=False):
    """Project generic string operations; discard unreleasable generated prose."""
    pieces = TERMINATOR.split(raw, maxsplit=1)
    value = pieces[0].strip()
    colon = 0
    if continuation:
        colon = int(value.startswith(':'))
        value = value.removeprefix(':').strip()
    result = dict(terminated=len(pieces)==2, chars=len(value), control=value.count('<|'))
    if continuation:
        result['colon'] = colon
    if source is not None:
        hits = [m.start() for m in re.finditer('(?='+re.escape(value)+')', source, re.I)] if value else []
        if len(hits)==1 and source[hits[0]:hits[0]+len(value)].casefold()!=value.casefold():
            hits = []
        result['occurrences'] = hits
        result['source_chars'] = len(source)
    return result


def search_evidence(receipt, stem, candidates):
    """Use generations and original-order logits. Ignore evaluator choices and statuses."""
    stages = [r for r in receipt['trace'] if r['op'] in ('ground','read')]
    if [r['name'] for r in stages] != ['condition','requested','conclusion'][:len(stages)] or not 1 <= len(stages) <= 3:
        raise ValueError('unexpected bound reader stages')
    result = {}
    for stage in stages:
        name = stage['name']
        runs = stage['generations']
        raw = ''.join(g['raw_text'] for g in runs)
        if name == 'conclusion':
            pairs = stage['selection']['candidates']
            if [p['index'] for p in pairs] != list(range(len(candidates))) or [p['label'] for p in pairs] != list('BCDEFGHIJK'[:len(candidates)]):
                raise ValueError('logit order differs from prepared packet')
            result['logits'] = [[p['yes'],p['no']] for p in pairs]
            result[name] = field(raw, continuation=True)
        else:
            result[name] = field(raw, stem if name=='condition' else None)
    return result


def ledger_evidence(case, read):
    """Bind decoded generation to its label-free call. External pins establish custody."""
    from .mmlu_ledger import CLASSIFY, fields
    output = read.get('output', '')
    return dict(model_manifest=MODEL, case_sha256=digest(case),
                call_sha256=digest([CLASSIFY, fields(case['stem'], 'GDP'), 96]),
                output_sha256=hashlib.sha256(output.encode()).hexdigest(),
                output=output, complete=read.get('complete', False))


def prepare(case, native, screened, search_receipt=None, ledger_read=None):
    width = len(case['options'])
    if native['model_manifest'] != MODEL:
        raise ValueError('native checkpoint differs')
    n = native_evidence(native['prediction'], native['raw_generation'], native['answer_channel'], width)
    form = form_counts(case['options'])
    candidates = conflicts(n, width, form, native_choice(n,width))
    if bool(candidates) != (search_receipt is not None):
        raise ValueError('conflicting Qwen mentions require their bound search receipt')
    screen = screen_counts(case, screened)
    monetary = bool(screen and screen[0] and screen[1]>=2)
    axis = axis_evidence(case) if monetary else None
    gdp = measured(axis)=='GDP'
    if gdp != (ledger_read is not None):
        raise ValueError('GDP call presence differs from measured axis')
    return dict(version=1, width=width, native=n, form=form,
                search=search_evidence(search_receipt,case['stem'],candidates) if candidates else None,
                screen=screen, axis=axis, case=case if gdp else None,
                ledger=ledger_evidence(case,ledger_read) if gdp else None)
