import re

def quote_location(quote, stem, evidence):
    if not re.search(r'[A-Za-z]{2}',quote) or quote.casefold() in {'the','and','you','for','a','it','of','in','on','your','this'}:
        raise ValueError('missing source phrase')
    hits=list(re.finditer(r'(?<!\w)'+re.escape(quote)+r'(?!\w)',stem,re.I))
    if len(hits)!=1: raise ValueError('source phrase is absent or ambiguous')
    start,end=hits[0].span()
    matches=[(i,e) for i,e in enumerate(evidence) if e['span'][0]<=start and end<=e['span'][1]]
    if len(matches)!=1: raise ValueError('source phrase crosses action scope')
    return *matches[0], [start,end]
