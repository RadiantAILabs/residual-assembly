"""Frozen strongest-reader incumbent followed by source-grounded national accounting."""
from fractions import Fraction
from residual_assembly.runtime.policy import Port
from . import mmlu_projection as src
from .mmlu_accounting import bind
from .mmlu_gdp_options import propositions
from .mmlu_native import LETTERS
from .mmlu_validation import validate


def native_answer(row):
    return src.native_choice(row['native'], row['width'])


def conflict_options(row, ordinary):
    return src.conflicts(row['native'], row['width'], row['form'], ordinary)


def relation_margins(row, candidates):
    search = row['search']
    if bool(candidates) != (search is not None):
        raise ValueError('bound call presence differs from conflict trigger')
    if search is None:
        return []
    stages = ['condition', 'requested', 'conclusion']
    for i, name in enumerate(stages):
        if name not in search:
            raise ValueError('missing bound generation')
        f = search[name]
        valid = f['terminated'] and f['chars'] and not f['control']
        if name == 'conclusion':
            pairs = search['logits']
            if len(pairs) != len(candidates):
                raise ValueError('candidate count differs from relation batch')
            if valid and f['colon']:
                return [yes-no for yes,no in pairs]
        if not valid:
            if any(s in search for s in stages[i+1:]):
                raise ValueError('extraneous bound generation')
            return []
    return []


def top_note(margins):
    return max(range(len(margins)), key=margins.__getitem__) if margins else -1


def grounded_read(row, rank):
    if rank < 0:
        return False
    condition = row['search']['condition']
    return len(condition['occurrences']) == 1


def prior_answer(ordinary, candidates, rank, bound):
    return candidates[rank] if bound else ordinary


def monetary_scope(row):
    counts = row['screen']
    return counts is not None and counts[0] > 0 and counts[1] >= 2


def measured_axis(row):
    return src.measured(row['axis'])


def bind_ledger(row):
    try:
        events = bind(row['case']['stem'], row['ledger'])
        for event in events:
            event['anchors'] = [list(anchor) for anchor in event['anchors']]
        return events
    except (ValueError, ZeroDivisionError):
        return []


def cash_total(events):
    return str(sum(Fraction(e['contribution']) for e in events))


def prove_options(row, events, value):
    try:
        return [p['entailed'] for p in propositions(row['case'],events,Fraction(value))]
    except (ValueError, ZeroDivisionError):
        return []


def unique_option(proofs):
    return proofs.index(True) if proofs.count(True)==1 else -1


def unprotected(row, ordinary, bound):
    n = row['native']
    return (not bound and bool(ordinary) and n['channel']=='final' and
            n['last_line']==ordinary and set(n['declarations'])=={ordinary})


PORTS = {
    'validate': Port(('json',),'json',validate),
    'native_answer': Port(('json',),'text',native_answer),
    'conflict_options': Port(('json','text'),'json',conflict_options),
    'relation_margins': Port(('json','json'),'json',relation_margins),
    'top_note': Port(('json',),'int',top_note),
    'grounded_read': Port(('json','int'),'bool',grounded_read),
    'prior_answer': Port(('text','json','int','bool'),'text',prior_answer),
    'monetary_scope': Port(('json',),'bool',monetary_scope),
    'measured_axis': Port(('json',),'text',measured_axis),
    'is_gdp': Port(('text',),'bool',lambda axis: axis=='GDP'),
    'bind_ledger': Port(('json',),'json',bind_ledger),
    'complete_events': Port(('json',),'bool',bool),
    'cash_total': Port(('json',),'text',cash_total),
    'prove_options': Port(('json','json','text'),'json',prove_options),
    'unique_option': Port(('json',),'int',unique_option),
    'has_option': Port(('int',),'bool',lambda i: i>=0),
    'unprotected': Port(('json','text','bool'),'bool',unprotected),
    'option_letter': Port(('int',),'text',lambda i: LETTERS[i]),
}
