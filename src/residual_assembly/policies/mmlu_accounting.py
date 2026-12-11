"""Qualified economic event types and a closed GDP accounting map. No item identity or label inputs."""
import re
from fractions import Fraction
from .mmlu_axis import structure
from .mmlu_calculation import bindings, LITERAL, NUMBER
from .mmlu_denomination import resolve, scopes, singular, source_unit
from .mmlu_ground import quote_location

LAW = {
    'domestic_service': ('SERVICE', 'PLUS', 1),
    'reversed_service': ('SERVICE', 'MINUS', -1),
    'new_final_goods': ('PRODUCT', 'PLUS', 1),
    'existing_asset': ('TRANSFER', 'ZERO', 0),
    'principal': ('TRANSFER', 'ZERO', 0),
    'capital_revaluation': ('TRANSFER', 'ZERO', 0),
}
PROVIDER = r'(?:broker|agent|clerk|curator|cleaner|mechanic|consultant|technician|repairer|guide|accountant)'
ROLE = rf'(?:{PROVIDER}|dealer|shop|workshop|factory|firm|bank|buyer|seller|household|customer|investor|borrower|lender|resident|consumer|manufacturer|artisan|gallery|farmer)'
DET = r'(?:a|an|the|your|our)'
PARTY = rf'(?:you|{DET} (?:domestic |local )?{ROLE})'
PERSON = r'(?:you|(?:a|the) (?:customer|client|household|consumer|resident|buyer))'
FIN = r'(?:shares?|stocks?|bonds?|securities)'
ASSET = rf'(?:{FIN}|(?:existing|used|secondhand|old) (?:sculptures?|cars?|houses?|lamps?|bicycles?|bonds?|shares?|paintings?|machines?))'
GOODS = r'(?:lamps?|bicycles?|tables?|chairs?|loaves|baskets?|shoes?|shirts?|cars?|radios?|widgets?|books?)'
WORK = r'(?:(?:new|current|domestic|local) )?(?:work|repairs?|restoration(?: work)?|cleaning|labor|labour|consultation|brokerage|delivery|maintenance|legal services?)'
FEE = r'(?:brokerage fee|service fee|service charge|repair fee|commission|consultation fee|cleaning fee)'
NUM = rf'(?:{NUMBER})'
CASH = rf'(?:\$\s*{NUM}|{NUM} dollars?)'
CASH_GROUP = rf'(?P<cash>{CASH})'
ASSET_VENUE = r'(?: in [A-Z][\w-]*(?: Corporation| Company| Inc))?(?: on the (?:internet|exchange|stock market))?'
# Optional company names are tightly bounded. Venue qualifiers carry no extra cash flow.
TRADE = rf'(?P<verb>buys?|bought|purchases?|purchased|sells?|sold|resells?|resold) (?:(?:{NUM}|a|an|the|some) )?(?P<object>{ASSET}){ASSET_VENUE}(?: for {CASH_GROUP})?'
PRINCIPAL = rf'(?P<verb>repays?|repaid|returns?|returned) (?:{CASH_GROUP} (?:of |in )?(?:loan )?principal|(?:the )?(?:loan )?principal(?: of (?P<face>{CASH}))?)(?: to (?:a|the) (?:bank|lender))?'
GAIN = rf'(?P<verb>records?|recorded|realizes?|realized|reports?|reported) (?:a |an )?(?:{CASH_GROUP} )?(?:capital|unrealized capital) (?:gain|loss)(?: of (?P<face>{CASH}))? on (?:the |its |existing )?(?P<object>{FIN})'
REVALUE = rf'(?P<actor>(?:the |your |its )?(?:market value|price) of (?:the |your |its )?(?P<object>{FIN})) (?P<verb>rises?|rose|falls?|fell|declines?|declined|increases?|decreases?) by {CASH_GROUP}'
PRODUCE = rf'(?P<verb>makes?|made|produces?|produced|manufactures?|manufactured) (?:(?P<count>{NUM}) |(?:a|an) )?(?:(?:new|final|finished) )?(?P<object>{GOODS}) (?:for|at|(?:that |which )?(?:sells? for|are priced at)) {CASH_GROUP}(?: (?P<each>each|apiece|per [a-z]+))?'
CHARGE = rf'(?P<verb>charges?|charged|bills?|billed) (?:(?P<other>{PERSON}) )?(?:(?:a |an )?(?P<fee>{FEE}) of )?{CASH_GROUP}(?: for (?P<work>{WORK}))?'
PAY = rf'(?P<verb>pays?|paid) (?:(?P<other>{DET} (?:local |domestic )?{PROVIDER}) )?{CASH_GROUP} (?:for (?P<work>{WORK})|(?:as |in )(?:a |an )?(?P<fee>{FEE}))'
REVERSE = rf'(?P<verb>refunds?|refunded|reverses?|reversed) (?:(?P<other>{PERSON}) )?(?:(?:a |the )?(?:current |same-period )?(?P<fee>{FEE}) of {CASH_GROUP}|(?P<returned>{CASH}) (?:of|for) (?:a |the )?(?:current |same-period )?(?P<work>{FEE}))'
REQUEST = r'(?:calculate|compute|find|determine|what is|what was|how much is) (?:the )?(?:(?:net )?(?:change in|effect on|contribution to) )?(?:GDP|gross domestic product)(?: for (?:this|the) economy)?'
RULES = [('existing_asset',TRADE),('principal',PRINCIPAL),('capital_revaluation',GAIN),
         ('new_final_goods',PRODUCE),('domestic_service',CHARGE),('domestic_service',PAY),('reversed_service',REVERSE)]

def full(pattern, s):
    return re.fullmatch(pattern, s, re.I)

def need(condition, reason):
    if not condition:
        raise ValueError(reason)

def events(stem):
    env = bindings(stem)
    need(len(env) == len(list(LITERAL.finditer(stem))) <= 16, 'operand width')
    out = []
    for left, right in scopes(stem):
        clause = stem[left:right]
        text = clause.strip()
        if full(REQUEST, text):
            continue
        offset = left + len(clause) - len(clause.lstrip())
        hit = full(REVALUE, text)
        if hit:
            kind = 'capital_revaluation'
            actor = hit['actor']
            actor_span = [offset+i for i in hit.span('actor')]
        else:
            for kind, rule in RULES:
                hit = full(rf'(?P<actor>{PARTY}) {rule}', text)
                if hit:
                    actor = hit['actor']
                    actor_span = [offset+i for i in hit.span('actor')]
                    break
                # Conjoined bare actions can only inherit the immediately preceding subject.
                if out and full(r'\s*,?\s*and\s*', stem[out[-1]['span'][1]:left]):
                    hit = full(rule, text)
                    if hit:
                        actor, actor_span = out[-1]['actor'], out[-1]['actor_span']
                        break
            need(hit, 'unqualified actor/action or unsupported source clause')
        g = hit.groupdict()
        other = g.get('other')
        personal = actor.lower() in ('you', 'a household', 'the household', 'a consumer', 'the consumer')
        personal = personal or (other or '').lower() in ('you','a household','the household','a consumer','the consumer')
        if kind in ('domestic_service','reversed_service'):
            provider = full(rf'{DET} (?:local |domestic )?{PROVIDER}', actor)
            if g['verb'].lower() in ('pay','pays','paid'):
                need(other and (g.get('work') or g.get('fee')), 'missing separately priced work or payee')
            else:
                related = any(e['type']=='existing_asset' and e['financial'] and
                              e['actor'].lower()==(other or '').lower() for e in out)
                implied = provider and actor.lower().endswith(('broker','agent')) and related
                need(provider and (g.get('work') or g.get('fee') or implied), 'missing provider or separately priced service')
            need(not other or other.lower()!=actor.lower(), 'self payment')
            # A named specialist's bill only establishes the service that the source prices.
            priced=(g.get('work') or g.get('fee') or '').lower()
            role=(other if g['verb'].lower() in ('pay','pays','paid') else actor).lower().split()[-1]
            named_services={'brokerage': {'broker','agent'}, 'commission': {'broker','agent'},
                            'repair': {'mechanic','technician','repairer'}, 'cleaning': {'cleaner'},
                            'restoration': {'curator','technician','repairer'}}
            for word, providers in named_services.items():
                if word in priced:
                    need(role in providers, 'provider does not witness named service')
        if kind=='new_final_goods' and g.get('count'):
            need(g.get('each') or ' for ' in text.lower(), 'quantity without total or unit price')
        local = {k:v for k,v in env.items() if left<=v['span'][0] and v['span'][1]<=right}
        # The verb, economic object or identified service must overlap the quoted evidence.
        anchors = [(name,[offset+i for i in hit.span(name)]) for name in ('verb','object','work','fee')
                   if g.get(name)]
        financial = bool(g.get('object') and full(FIN,g['object']))
        out.append(dict(type=kind,span=[left,right],source=clause,actor=actor,actor_span=actor_span,
                        action=g['verb'],other=other,other_span=([offset+i for i in hit.span('other')] if other else None),
                        object=g.get('object'),anchors=anchors,inputs=local,financial=financial,personal=personal))
    need(1<=len(out)<=4, 'event width')
    need({k for e in out for k in e['inputs']}==set(env), 'incomplete source operands')
    return out

def bind(stem, raw):
    need(raw and raw.get('complete'), 'incomplete Qwen ledger')
    ev = events(stem)
    lines = raw['output'].strip().splitlines()
    need(len(lines)==len(ev), 'incomplete ledger coverage')
    env = bindings(stem)
    used = set()
    for line in lines:
        parts = [s.strip() for s in line.split('|')]
        need(len(parts)==4, 'ledger syntax')
        quote, cls, sign, term = parts
        i, e, span = quote_location(quote, stem, ev)
        need(i not in used and any(span[0]<=a and b<=span[1] for _,(a,b) in e['anchors']),
             'duplicate event or quote misses action/object')
        need(any(name!='verb' and span[0]<=a and b<=span[1] for name,(a,b) in e['anchors']) or
             any(c.isalpha() for c in quote.lower().replace(e['action'].lower(),'').strip()),
             'quote only names a generic verb')
        used.add(i)
        category, direction, weight = LAW[e['type']]
        need((category,direction)==(cls.upper(),sign.upper()), 'Qwen class/sign disagrees with witnessed GDP event')
        value = Fraction(weight)
        units = {n:source_unit(stem,v) for n,v in e['inputs'].items()}
        need(all(k in ('count','dollar') for k in units.values()), 'invalid source dimension')
        operands=[]
        if weight:
            loc=resolve(stem,'GDP',quote,category,direction,term,env)
            need(loc['span']==span and loc['event_span']==e['span'] and set(loc['names'])==set(e['inputs']),
                 'operand address differs')
            need(len(loc['names'])==1 or e['type']=='new_final_goods', 'service price has extra operands')
            for n,u in zip(loc['names'],loc['units'],strict=True):
                operands.append(dict(address=n,unit=u,**env[n]))
                value*=Fraction(env[n]['rational'])
        e.update(quote=quote,quote_span=span,qwen_class=cls,qwen_direction=sign,raw_term=term,
                 operands=operands,source_units=units,weight=weight,contribution=str(value),unit='dollar')
    return ev

def project(case, raw):
    axis=structure(case)
    result=dict(slot=None,axis=axis['axis'],events=[],slots=[])
    try:
        need(2<=len(case['options'])<=10 and axis['axis']=='GDP','outside unique bounded GDP axis')
        ev=bind(case['stem'],raw)
        result['events']=ev
        value=sum(Fraction(e['contribution']) for e in ev)
        result['value']=str(value)
        from .mmlu_gdp_options import propositions
        result['slots']=propositions(case,ev,value)
        winners=[s for s in result['slots'] if s['entailed']]
        need(len(winners)==1,'no unique entailed complete option')
        result.update(slot=winners[0]['slot'],reason='witnessed GDP amount and complete option')
    except (ValueError,ZeroDivisionError) as exc:
        result['reason']=str(exc)
    return result

def two_votes(projected, evidence):
    """Only the additional source-aligned binary requirement differs in this ablation."""
    if projected['slot'] is None:
        return dict(slot=None,reason=projected['reason'])
    by_span={tuple(e['span']):e for e in evidence}
    if len(by_span)!=len(evidence) or len(evidence)!=len(projected['events']):
        return dict(slot=None,reason='two-vote action coverage')
    for e in projected['events']:
        vote={0:'NO',1:'YES PLUS',-1:'YES MINUS'}[e['weight']]
        w=by_span.get(tuple(e['span']),{})
        if w.get('votes')!=[vote,vote] or w.get('source')!=e['source'] or w.get('actor',{}).get('span')!=e['actor_span']:
            return dict(slot=None,reason='missing or disagreeing scope votes')
    return dict(slot=projected['slot'],reason='witness and both order votes')
