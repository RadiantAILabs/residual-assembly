from residual_assembly.policies.livecode_source import need

def encode(tok, row):
    p = row['proposal']
    parts = [
        ('head', 'Review two bounded Python implementations for the specification.\nSpecification:\n' + row['prompt'] +
         '\nProducer from the source:\n'),
        ('producer', p['producer']),
        ('bridge', '\nConsumer from the source:\n'),
        ('consumer', p['consumer']),
        ('choices', f"\nA. Keep {p['value']} = {p['perm']}[{p['query']}].\n"
         f"B. First invert the permutation so inverse[original address] = sorted position. "
         f"Use {p['value']} = inverse[{p['query']}].\n"
         "Compare the address accepted by the producer with the address the consumer supplies. "
         "If the direction is ambiguous choose A.\nProducer domain"),
        ('read1', '?'), ('after1', ' Consumer domain'), ('read2', '?'),
        ('tail', ' Choose the implementation that matches the specification. Answer with A or B.\nAnswer:')]
    ids, spans = [], {}
    for k, part in parts:
        start = len(ids)
        ids.extend(tok.encode(part, add_special_tokens=False))
        spans[k] = [start,len(ids)]
    need(len(ids) <= 1024 and all(a < b for a,b in spans.values()), 'encoder budget')
    choices = [tok.encode(x, add_special_tokens=False) for x in (' A',' B')]
    need(all(len(x)==1 for x in choices), 'single-token forced choice')
    return dict(ids=ids, spans=spans, choices=[x[0] for x in choices])
