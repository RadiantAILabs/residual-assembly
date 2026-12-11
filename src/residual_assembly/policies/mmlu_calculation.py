import re
from fractions import Fraction

NUMBER = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+'

LITERAL = re.compile(r'(?<![\w.])(?P<sign>[+\-−]?)\$?(?P<value>'+NUMBER+r')(?P<percent>\s*(?:%|percent\b))?',re.I)

SCALAR = re.compile(r'\s*\$?\s*([+\-−]?(?:'+NUMBER+r')(?:\s*/\s*\d+)?)\s*(%|percent|years?|dollars?|units?|days?|hours?|minutes?|seconds?|ways?|bits?|bytes?|times)?\s*\.?\s*',re.I)

DELTA = re.compile(r'(?:this (?:will|would)|it (?:will|would))\s+(increase|decrease|raise|reduce|lower)\s+(?:the )?([\w -]{1,45}?)\s+by\s+(.+)',re.I)

ZERO = re.compile(r'(?:this |it )?(?:has|will have|would have) no (?:effect|impact) on (?:the )?([\w -]{1,45})\.?',re.I)

def bindings(stem):
    values={}
    for i,m in enumerate(LITERAL.finditer(stem)):
        if i==48: break
        v=Fraction((m['sign']+m['value']).replace('−','-').replace(',',''))
        if m['percent']: v/=100
        values['n'+str(i)]=dict(literal=m[0],span=list(m.span()),rational=str(v))
    return values

def scalar(s):
    m=SCALAR.fullmatch(s)
    if not m: return None
    num=m[1].replace(',','').replace('−','-').replace(' ','')
    try: value=Fraction(num)
    except (ZeroDivisionError,ValueError): return None
    unit=(m[2] or '').lower().rstrip('s')
    if unit in ('percent','%'): value/=100;unit='ratio'
    if '$' in s: unit='dollar'
    return value,unit
