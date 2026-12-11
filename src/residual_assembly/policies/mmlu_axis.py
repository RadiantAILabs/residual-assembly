"""Finite, conservative option grammar. Every slot is retained, including exclusions."""
import re
from .mmlu_calculation import scalar, DELTA, ZERO
from fractions import Fraction

# Finite vocabulary of economic measures, with source spans for every mention.
LEXICON = {
 'GDP':r'GDP|gross domestic product',
 'GNP':r'GNP|gross national product',
 'GNI':r'GNI|gross national income',
 'CPI':r'CPI|consumer price index',
 'inflation':r'inflation(?: rate)?',
 'unemployment':r'unemployment(?: rate)?',
 'real income':r'real income|real(?= and nominal income)',
 'nominal income':r'nominal income|nominal(?= and real income)',
 'investment':r'investments?',
 'revenue':r'(?:net |total )?revenue',
 'expenditure':r'(?:total )?(?:spending|expenditures?)',
 'profit':r'(?:net |total )?profits?',
 'selling price':r'(?:target )?selling price',
 'manufacturing cost':r'(?:target )?(?:variable )?manufacturing costs?',
}
REQUEST = re.compile(r'\b(?:how\s*(?:many|much|could|will|would|does)|what(?:\s+(?:is|are|was|were|would|happened))?|which|calculate|compute|determine|find|estimate)\b',re.I)
DIRECTION = r'increas(?:e|ed|es)|decreas(?:e|ed|es)|stayed the same|fluctuated'
PROFILE = re.compile(r'(?:cyclic(?:al)?(?: with an? (?:upward|downward) trend)?|declining|fluctuating|incremental|constant|stable|exponential|irregular(?: with sudden (?:drops|peaks))?|rising|falling)',re.I)
UNKNOWN = re.compile(r'\b(?:variable effect|depends?|depending|uncertain|insufficient|undetermined|cannot (?:be )?determine[ d]*|not enough)\b',re.I)
NONE = re.compile(r'(?:none|neither|all|both)(?:\s+(?:of\s+)?(?:the\s+)?(?:above|these|other (?:answers|options)|alternatives))?[.!]?',re.I)

def mentions(text):
    out=[]
    for name,pattern in LEXICON.items():
        for m in re.finditer(r'(?<!\w)(?:'+pattern+r')(?!\w)',text,re.I):
            role='axis'
            if re.match(r'\s+component of\b',text[m.end():],re.I):
                role='component'
            out.append(dict(axis=name,span=list(m.span()),text=m[0],role=role))
    return sorted(out,key=lambda w:w['span'])

def classify(slot, text):
    s=text.strip()
    hits=mentions(text)
    axes={w['axis'] for w in hits if w['role']=='axis'}
    record=dict(slot=slot,text=text,mentions=hits,axes=sorted(axes),value=None,unit=None)
    amount=scalar(s)
    delta,zero=DELTA.fullmatch(s),ZERO.fullmatch(s)
    if len(axes)>1:kind='mixed measurements'
    elif NONE.fullmatch(s):kind='none or complement'
    elif re.search(r'\b(?:except|other than|not (?:a|an|the|included)|neither|either|all but)\b',s,re.I):kind='qualified complement'
    elif UNKNOWN.search(s):kind='conditional or uncertain'
    elif any(w['role']=='component' for w in hits):kind='component claim'
    elif amount is not None:
        kind='scalar'
        record.update(value=str(amount[0]),unit=amount[1])
    elif zero and axes:
        kind='zero effect'
        record.update(value='0',unit='')
    elif delta and axes:
        amount=scalar(delta[3])
        kind='signed amount' if amount else 'symbolic amount'
        if amount:
            sign=1 if delta[1].lower() in ('increase','raise') else -1
            record.update(value=str(sign*amount[0]),unit=amount[1])
    elif len(re.findall(r'\b(?:'+DIRECTION+r')\b',s,re.I))>1:kind='paired directions'
    elif PROFILE.fullmatch(s):kind='time profile'
    elif axes:kind='other indicator claim'
    elif re.search(r'\b(?:government|social|political|legal|ethical|moral|preferable)\b',s,re.I):kind='nonmeasurement claim'
    else:kind='unclassified'
    return dict(**record,kind=kind)

def structure(case):
    stem=case['stem']
    options=[classify(i,s) for i,s in enumerate(case['options'])]
    requests=list(REQUEST.finditer(stem))
    mode='explicit' if requests or '?' in stem else 'implicit'
    request=None
    # For a request followed by factual "if" clauses, only the request head names the target.
    if requests:
        start=requests[-1].start()
        clause=re.split(r'\?|[.!](?:\s|$)|\b(?:if|(?:that|which) maximi[sz]es?|in order to)\b',stem[start:],maxsplit=1,flags=re.I)[0]
        end=start+len(clause)
        request=dict(span=[start,end],text=stem[start:end],mentions=mentions(stem[start:end]))
    question_form=mode
    # A generic instruction selects a statement but leaves its measurement implicit.
    if request and re.fullmatch(r'(?:which (?:of the following )?(?:statements?|options?|answers?) (?:is|are) (?:true|correct)|what (?:happens|is the effect))',request['text'].strip(),re.I):
        mode='implicit'
    stated={h['axis'] for h in (request or {}).get('mentions',[]) if h['role']=='axis'}
    option_axes={a for o in options for a in o['axes']}
    kinds={o['kind'] for o in options}
    target=None
    if 'mixed measurements' in kinds or 'paired directions' in kinds or len(stated)>1:
        reason='mixed or jointly requested measurements'
    elif len(option_axes)>1:
        reason='competing economic indicators'
    elif kinds & {'unclassified'}:
        reason='unclassified alternative'
    elif mode=='explicit':
        if len(stated)!=1:reason='explicit target underspecified or outside vocabulary'
        elif option_axes and option_axes!=stated:reason='question and option axes conflict'
        elif not any(o['value'] is not None or o['kind']=='time profile' for o in options):
            reason='no supported value representation'
        else:
            target=next(iter(stated));reason='explicit request with compatible option schema'
    else:
        supporting={o['text'].strip().casefold() for o in options if o['kind'] in ('zero effect','signed amount','symbolic amount') and o['axes']}
        if len(option_axes)==1 and len(supporting)>=2 and not ('scalar' in kinds or 'time profile' in kinds):
            target=next(iter(option_axes));reason='unique repeated option axis'
        else:reason='implicit target insufficiently supported'
    return dict(mode=mode,question_form=question_form,request=request,options=options,axis=target,reason=reason)

def value_slot(struct, value):
    candidates=[]
    for o in struct['options']:
        if o['value'] is None:continue
        if o['unit'] not in ('','dollar') or (o['axes'] and o['axes']!=[struct['axis']]):
            raise ValueError('incompatible option dimensions')
        if Fraction(o['value'])==value:candidates.append(o['slot'])
    if len(candidates)!=1:raise ValueError('no unique matching amount')
    return candidates[0]
