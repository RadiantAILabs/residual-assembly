"""A denomination resolves inside one quoted economic event. No options or controls enter here."""
import re
from fractions import Fraction
from itertools import product

from .mmlu_calculation import LITERAL, NUMBER
from .mmlu_span import _value_span


# Commas inside thousands and punctuation inside decimals are part of the number.
BOUNDARY = re.compile(r'[.!?](?=\s|$)|;|,\s+|\b(?:while|whereas|although|but|and|plus|including)\b', re.I)
PRICE_CONTINUATION = re.compile(r'\s*(?:(?:they|these|those|it)\s+)?(?:sells? (?:them |it )?for|(?:are|is) priced at|'
                                r'charges? (?:a unit price of )?)\s*\$', re.I)
NEGATED = re.compile(r"\b(?:not|never|no longer|without|instead of|unpaid|unrealized|cancelled|canceled)\b|n['’]t\b", re.I)
UNKNOWN = re.compile(r'\b(?:unknown|unspecified|undisclosed|unpriced|unreported|unquantified|unstated)\b|'
                     r'\b(?:price|fee|amount|cost|quantity)\s+(?:is |was )?(?:not (?:given|stated|specified)|missing)\b', re.I)
EVENT = re.compile(r'\b(?:pay(?:s)?|paid|purchas(?:e|ed|es)|buy(?:s)?|bought|sell(?:s)?|sold|resell(?:s)?|'
                   r'resold|produc(?:e|es|ed)|mak(?:e|es)|made|provid(?:e|es|ed)|earn(?:s|ed)?|'
                   r'refund(?:s|ed)?|charg(?:e|ed|es)|spen(?:d|ds|t)|cost(?:s)?|receiv(?:e|es|ed)|'
                   r'repair(?:s|ed)?|restor(?:e|ed|es)|fee|commission|harvest(?:s|ed)?|deliver(?:s|ed)?)\b', re.I)
SCALED = re.compile(r'\s*(?:hundreds?|thousands?|millions?|billions?|trillions?|[kmb](?=\b))\b', re.I)
OTHER_CURRENCY = re.compile(r'\s*(?:cents?|euros?|pounds?|yen|francs?|pesos?|rupees?|yuan|CAD|AUD|EUR|GBP)\b', re.I)
FACTOR = re.compile(r'(?P<sign>[+\-−]?)\s*(?P<money>\$)?\s*(?P<num>' + NUMBER +
                    r')\s*(?P<unit>dollars?|%|percent)?', re.I)
EACH = re.compile(r'\b(?:each|apiece|per unit|unit price|unit cost|a piece)\b', re.I)
PER = re.compile(r'\bper\s+([a-z]+)\b', re.I)
COUNT_NOUN = re.compile(r'\s+(?:(?:new|used|old|final|finished|identical|local|additional|small|large)\s+)*([a-z]+)\b', re.I)
SUBJECT = re.compile(r'\s*(?P<actor>(?:(?:a|an|the|this|that)\s+)?[A-Za-z][\w’\'-]*(?:\s+[A-Za-z][\w’\'-]*){0,4}?)\s+'
                     r'(?=(?:does |did |has |will |would |resells?\b|sells?\b|sell\b|sold\b|makes?\b|made\b|'
                     r'produces?\b|buys?\b|bought\b|pays?\b|paid\b|earns?\b|refunds?\b|receives?\b|'
                     r'provides?\b|charges?\b|spends?\b|repairs?\b|restores?\b|harvests?\b))', re.I)


def scopes(stem):
    """Conservative event islands. A coordinated unit price can complete its count."""
    start = 0
    events = []
    for boundary in BOUNDARY.finditer(stem):
        if (boundary[0].lower() == 'and' and PRICE_CONTINUATION.match(stem[boundary.end():])
                and len(list(LITERAL.finditer(stem[start:boundary.start()]))) == 1
                and '$' not in stem[start:boundary.start()]):
            continue
        if stem[start:boundary.start()].strip():
            events.append((start, boundary.start()))
        start = boundary.end()
    if stem[start:].strip():
        events.append((start, len(stem)))
    return events


def source_unit(stem, item):
    left, right = item['span']
    literal, prefix, tail = item['literal'], stem[:left].rstrip(), stem[right:]
    if (SCALED.match(tail) or OTHER_CURRENCY.match(tail) or prefix.endswith(('€', '£', '¥', '₹'))
            or re.search(r'\b(?:CAD|AUD|EUR|GBP)\s*\$?$', prefix, re.I)):
        return 'unsupported'
    if re.search(r'%|percent', literal, re.I):
        return 'percentage'
    if (Fraction(item['rational']) < 0 or prefix.endswith(('-', '−')) or
            re.search(r'(?:[-−]|\bnegative|\bminus)\s*\$?\s*$', prefix, re.I) or
            (prefix.endswith('(') and tail.lstrip().startswith(')')) or re.match(r'\s*/\s*\d', tail) or
            re.match(r'[\w%]', tail)):
        return 'unsupported'
    if '$' in literal or prefix.endswith('$') or re.match(r'\s*dollars?\b', tail, re.I):
        return 'dollar'
    return 'count'


def singular(noun):
    noun = noun.casefold()
    if noun.endswith('ies'):
        return noun[:-3] + 'y'
    if noun.endswith(('ches', 'shes', 'xes')):
        return noun[:-2]
    return noun.removesuffix('s')


def check_units(stem, scope, names, env, direction):
    units = [source_unit(stem, env[name]) for name in names]
    if 'unsupported' in units or 'percentage' in units:
        raise ValueError('unsupported source denomination')
    if len(names) == 1:
        if units[0] == 'count' and direction != 'ZERO':
            raise ValueError('counted term requires exactly one monetary factor')
        if units[0] == 'dollar' and (EACH.search(scope) or PER.search(scope)):
            raise ValueError('unit price lacks its source quantity')
        return units
    if sorted(units) != ['count', 'dollar']:
        raise ValueError('product requires a quantity and its unit price')
    count = env[names[units.index('count')]]
    tail = stem[count['span'][1]:]
    noun = COUNT_NOUN.match(tail)
    if not noun or not (EACH.search(scope) or PER.search(scope)):
        raise ValueError('quantity and unit price relation absent')
    # The noun counted must actually head the price phrase. A nearby number of
    # workers, months or locations cannot price a different good sold "each".
    cash = env[names[units.index('dollar')]]
    end_noun = count['span'][1] + noun.end()
    if end_noun <= cash['span'][0]:
        bridge = stem[end_noun:cash['span'][0]].strip()
        price_link = (r'(?:(?:which|that)\s+)?(?:(?:are |were |is |was )?(?:priced|valued|sold|selling) (?:at|for)|'
                      r'(?:each )?(?:sell[s]? for|cost[s]?)|(?:and )?(?:sells?|sold) (?:them |it )?for|'
                      r'for|at|with (?:a |an )?unit (?:price|cost) of)')
    else:
        bridge = stem[cash['span'][1]:count['span'][0]].strip()
        price_link = r'(?:dollars? )?(?:each|apiece|per [a-z]+) (?:for|on|times)'
    if not re.fullmatch(price_link, bridge, re.I):
        raise ValueError('quantity is not attached to the quoted unit price')
    count_unit = singular(noun[1])
    for per in PER.finditer(scope):
        if singular(per[1]) not in ('unit', count_unit):
            raise ValueError('quantity and price units disagree')
    return ['quantity:' + count_unit if unit == 'count' else 'dollar/' + count_unit for unit in units]


def candidates(token, local, stem):
    token = token.strip()
    if re.fullmatch(r'n\d+', token):
        return [token] if token in local else []
    m = FACTOR.fullmatch(token)
    if not m or m['sign'] in ('-', '−') or (m['unit'] or '').lower() in ('%', 'percent'):
        raise ValueError('unsupported source amounts')
    value = Fraction(m['num'].replace(',', ''))
    dollars = bool(m['money'] or m['unit'])
    return [name for name, item in local.items()
            if Fraction(item['rational']) == value and (not dollars or source_unit(stem, item) == 'dollar')]


def check_meaning(scope, axis, kind, sign):
    """Veto explicit contradictions. Classes and signed decisions always come from Qwen."""
    if UNKNOWN.search(scope):
        raise ValueError('unresolved source event')
    if NEGATED.search(scope) and sign != 'ZERO':
        raise ValueError('negated or unrealized source event')
    if kind == 'TRANSFER' and axis == 'GDP' and sign != 'ZERO':
        raise ValueError('asset transfer sign conflicts with GDP class')
    # An explicitly described rise/fall in the requested measure fixes its signed meaning.
    target = re.escape(axis)
    down = r'(?:decreas(?:e|es|ed)|fall(?:s)?|fell|drop(?:s|ped)?|lower(?:s|ed)?|reduc(?:e|es|ed))'
    up = r'(?:increas(?:e|es|ed)|ris(?:e|es)|rose|rais(?:e|es|ed)|grew)'
    for direction, pattern in [('MINUS', down), ('PLUS', up)]:
        if re.search(r'\b(?:' + target + r'\s+' + pattern + '|' + pattern + r'\s+(?:(?:its|the)\s+)?' +
                     target + r')\b', scope, re.I) and sign != direction:
            raise ValueError('explicit flow direction disagrees')
    # These predicates describe the denomination of an explicitly named flow.
    # A charge on an asset and a transfer of the asset are separate events.
    if (re.search(r'\b(?:resells?|resold|resale of)\b', scope, re.I)
            and re.search(r'\b(?:used|existing|secondhand|second-hand)\b', scope, re.I)
            and kind != 'TRANSFER'):
        raise ValueError('existing-asset amount assigned to another role')
    if re.search(r'\b(?:for (?:new )?(?:restoration|repair|cleaning|labor|labour|work)|service fee)\b',scope,re.I) and kind != 'SERVICE':
        raise ValueError('service amount assigned to another role')
    if axis in ('revenue', 'profit') and re.search(r'\b(?:refunds? (?:a |the )?(?:customer|\$)|pays? .*?\brefund)', scope,re.I) and sign != 'MINUS':
        raise ValueError('refund direction disagrees')


def resolve(stem, axis, quote, kind, direction, term, env):
    if not re.search(r'\b[A-Za-z]{2,}\b',quote) or quote.casefold() in ('the','and','it','of','to','for','in','on'):
        raise ValueError('ambiguous or absent source entity')
    factors = term.split('*')
    if len(factors) not in (1,2):
        raise ValueError('unsupported source amounts')
    matches = []
    for left, right in scopes(stem):
        clause = stem[left:right]
        if quote.casefold() not in clause.casefold():
            continue
        local = {k:v for k,v in env.items() if left <= v['span'][0] and v['span'][1] <= right}
        possible = [candidates(factor, local, stem) for factor in factors]
        if not all(possible):
            continue
        span = _value_span(clause, quote)
        if not span:
            raise ValueError('ambiguous quoted source location')
        a, b = span
        if (a and clause[a-1].isalnum() and clause[a].isalnum()) or (b < len(clause) and clause[b-1].isalnum() and clause[b].isalnum()):
            continue
        assignments = [list(names) for names in product(*possible) if len(set(names)) == len(names)]
        if len(assignments) > 1:
            raise ValueError('ambiguous literal source location')
        if not assignments:
            raise ValueError('aliased or missing numeric input')
        matches.append(([left+a,left+b], [left,right], assignments[0], local))
    if len(matches) != 1:
        raise ValueError('ambiguous or absent transaction and amount')
    span, bounds, names, local = matches[0]
    if len(names) != len(set(names)):
        raise ValueError('aliased or missing numeric input')
    clause = stem[slice(*bounds)]
    check_meaning(clause, axis, kind, direction)
    if set(names) != set(local):
        raise ValueError('unassigned quantities')
    units = check_units(stem, clause, names, env, direction)
    actor = SUBJECT.match(clause)
    actor_left = bounds[0]
    if not actor and EVENT.match(clause.lstrip()):
        for start, end in reversed(scopes(stem)):
            if end > bounds[0]:
                continue
            if re.fullmatch(r'\s*(?:,?\s*and)\s*', stem[end:bounds[0]], re.I):
                actor = SUBJECT.match(stem[start:end])
                actor_left = start
            break
    actor_record = (dict(text=actor['actor'], span=[actor_left+i for i in actor.span('actor')])
                    if actor else None)
    return dict(span=span, event_span=bounds, event=clause, actor=actor_record,
                names=names, units=units)


def check_coverage(stem, env):
    if len(list(LITERAL.finditer(stem))) != len(env):
        raise ValueError('source quantity limit exceeded')
    for left,right in scopes(stem):
        clause=stem[left:right]
        if UNKNOWN.search(clause):
            raise ValueError('unresolved source event')
        if any(left<=v['span'][0] and v['span'][1]<=right for v in env.values()):
            continue
        if EVENT.search(clause) and not re.match(r'\s*(?:what|calculate|estimate|compute|determine|which|how|find)\b',clause,re.I):
            raise ValueError('transaction has no explicit quantity')
