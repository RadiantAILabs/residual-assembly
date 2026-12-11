from .mmlu_calculation import bindings

CLASSIFY = (
    'Build an economic transaction ledger for the requested measurement. Identify each distinct '
    'transaction and associate only its own quantities with it. For each, copy a short unique '
    'entity or action phrase exactly from the unmarked question. Classify PRODUCT (new good), '
    'SERVICE (new work), TRANSFER (exchange of an existing asset or a payment without new production), '
    'or UNKNOWN. Independently decide its contribution to the requested axis: PLUS, MINUS, ZERO or UNKNOWN. '
    'Use ONE line per transaction with four fields separated by | characters:\n'
    'source phrase | class | direction | amount\n'
    'For amount give the associated input name, or multiply the unit price and quantity names with *. '
    'Even for ZERO list the associated input names. A count alone is not a money value. '
    'Use every supplied numeric input exactly once. Do not invent missing values. If the evidence is '
    'insufficient, no transactions determine the answer, or an input cannot be assigned, output UNKNOWN. '
    'If another transaction lacks a necessary price or count, return UNKNOWN. Only emit ledger lines or UNKNOWN. No prose, headings or quotes.'
)

DOMESTIC = ('Gross domestic product measures the market value of current final production within the economy. '
            'A change in ownership of an existing asset does not itself produce output. '
            'A newly provided service is production; use its stated price. Value final goods at quantity times unit price.')

def fields(stem, axis):
    values = bindings(stem)
    marked = stem
    for name, item in reversed(values.items()):
        end = item['span'][1]
        marked = marked[:end] + ' [' + name + ']' + marked[end:]
    data = dict(question=stem, annotated=marked, measure=axis, supplied={k:v['rational'] for k,v in values.items()})
    if axis == 'GDP':
        data['definition'] = DOMESTIC
    return data
