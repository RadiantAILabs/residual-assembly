"""Proof of each complete, source-projected alternative in a bounded GDP vocabulary."""
import re
from fractions import Fraction
from .mmlu_accounting import ASSET, CASH, FIN, full, need
from .mmlu_denomination import singular

AXIS = r'(?:GDP|gross domestic product)'
PREFIX = r'(?:this|it) (?:will|would) '
CHANGE = r'(?P<direction>increase|decrease|raise|lower|reduce)'
COST = rf'(?:the )?(?:total )?(?:cost|price|market value|purchase price) of (?:the |these |those )?(?P<asset>{ASSET})'

def amount(text):
    return Fraction(text.replace('$','').lower().replace('dollars','').replace('dollar','').replace(',','').strip())

def asset_event(noun, ev):
    matching=[e for e in ev if e['object'] and singular(noun.lower())==singular(e['object'].lower())]
    need(len(matching)==1 and matching[0]['type']=='existing_asset','option asset is not a unique excluded source object')
    return matching[0]

def proposition(text,ev,value):
    t=text.strip().removesuffix('.').strip()
    m=full(rf'(?P<sign>[+-]?)(?P<amount>{CASH})',t)
    if m:
        a=amount(m['amount'])*(-1 if m['sign']=='-' else 1)
        return dict(rule='explicit dollar scalar',asserted=str(a),entailed=a==value)
    if full(rf'(?:this |it )?(?:has|will have|would have) no (?:effect|impact) on (?:the )?{AXIS}',t):
        return dict(rule='zero GDP change',asserted='0',entailed=value==0)
    m=full(PREFIX+CHANGE+rf' (?:the )?{AXIS} by (?P<expr>.+)',t)
    if m:
        sign=1 if m['direction'].lower() in ('increase','raise') else -1
        expr=m['expr']
        if full(CASH,expr):
            a=sign*amount(expr)
            return dict(rule='signed dollar GDP change',asserted=str(a),entailed=a==value)
        expr_match=full(COST+rf'(?: (?P<op>plus|minus) (?P<cash>{CASH}))?',expr)
        need(expr_match,'unproved GDP expression')
        asset=asset_event(expr_match['asset'],ev)
        prices=[Fraction(asset['inputs'][n]['rational']) for n,u in asset['source_units'].items() if u=='dollar']
        need(len(prices)<=1,'ambiguous asset price')
        offset=amount(expr_match['cash']) if expr_match['cash'] else Fraction(0)
        if (expr_match['op'] or '').lower()=='minus':
            offset=-offset
        a=sign*(prices[0]+offset) if prices else None
        return dict(rule='affine asset-cost expression',asset_span=asset['span'],price=str(prices[0]) if prices else None,
                    coefficient=sign,constant=str(sign*offset),asserted=None if a is None else str(a),entailed=a==value)
    m=full(PREFIX+CHANGE+rf' (?:the )?investment component of {AXIS} and (?:therefore|thus) (?:overall |total )?{AXIS}',t)
    if m:
        # A household buys financial assets, and separately consumes intermediation.
        # Capitalized service costs on business investment are outside this proof.
        allowed=all((e['type']=='existing_asset' and e['financial'] and e['personal']) or
                    (e['type'] in ('domestic_service','reversed_service') and e['personal']) for e in ev)
        need(allowed,'investment-component classification unresolved')
        return dict(rule='household financial transfer and consumption have zero investment change',
                    investment='0',total=str(value),entailed=False)
    m=full(rf'(?:this|it) (?:will|would) have a variable effect on {AXIS} depending on (?:the )?(?:current )?(?:market value|price|cost) of (?:the |these )?(?P<asset>{ASSET})',t)
    if m:
        asset=asset_event(m['asset'],ev)
        return dict(rule='independently priced production is invariant to excluded asset value',
                    asset_span=asset['span'],asset_coefficient=0,total=str(value),entailed=False)
    raise ValueError('unproved complete option or complement')

def propositions(case,ev,value):
    return [dict(slot=i,text=t,**proposition(t,ev,value)) for i,t in enumerate(case['options'])]
