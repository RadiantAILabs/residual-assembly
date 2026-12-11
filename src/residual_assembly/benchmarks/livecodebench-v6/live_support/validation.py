import hashlib
from .common import EOS, LIMIT, MODEL, digest, need, settings
from .render import final_text, render
import math
def validate_native(r, row, index, tok):
    prompt, thinking = render(tok, row, 'posttrained')
    ids = tok.encode(prompt, add_special_tokens=False)
    need(r['index']==index and r['id']==row['id'] and r['benchmark']=='livecodebench' and
         r['model_manifest']==MODEL and r['case_sha256']==r['public_sha256']==digest(row), 'native identity')
    need(thinking and r['arm']=='ordinary' and r['hook'] is None and r['reasoning_enabled'] is True and
         r['assistant_prefix'] is False and r['settings']==settings(row['id']), 'native request settings')
    need(r['prompt_sha256']==hashlib.sha256(prompt.encode()).hexdigest() and
         r['input_ids_sha256']==digest(ids) and r['input_tokens']==len(ids), 'native input')
    trace = r['token_ids']
    need(0<len(trace)<=LIMIT and all(type(i) is int and i>=0 for i in trace) and
         not EOS.intersection(trace[:-1]), 'native trace')
    end = trace[-1] in EOS
    need((end or len(trace)==LIMIT) and r['stop']==('eos' if end else 'length'), 'native termination')
    content = tok.decode(trace[:-1] if end else trace, skip_special_tokens=False)
    need(r['raw_generation']==tok.decode(trace, skip_special_tokens=False) and
         (r['prediction'],r['answer_channel'])==final_text(content, thinking), 'native decode')
    need(math.isfinite(r['elapsed_seconds']) and r['elapsed_seconds']>0, 'native time')


def validate_field(r, row, index, tok, draft):
    first = row['prompt']
    label = "\n\nDraft working notes (may be incomplete):\n"
    user = first+label+draft+"\n\nFinish the solution now. Return a complete Python program in one fenced code block."
    chat = tok.apply_chat_template([dict(role='user',content=user)], tokenize=False, enable_thinking=False,
                                   add_generation_prompt=True)
    opening = "```python\n"
    original_length = len(tok.encode(chat, add_special_tokens=False))
    begin = chat.index(user)
    enc = tok(chat+opening, add_special_tokens=False, return_offsets_mapping=True)
    expected_ranges = []
    for lo, hi in [(begin,begin+len(first)),(begin+len(first+label),begin+len(first+label+draft))]:
        positions = [i for i,(a,b) in enumerate(enc.offset_mapping) if a<hi and b>lo]
        expected_ranges.append([positions[0],positions[-1]+1])
    need(r['index']==index and r['id']==row['id'] and r['arm']=='code_field' and r['model_manifest']==MODEL and
         r['fires']==1 and r['ranges']==expected_ranges and r['input_tokens']==len(enc.input_ids), 'field identity')
    need(r['prefix_cost']==len(enc.input_ids)-original_length==3 and
         tok.decode(enc.input_ids[original_length:])==opening, 'field debit')
    trace = r['token_ids']
    need(0<len(trace)<=2045 and all(type(i) is int and i>=0 for i in trace) and not EOS.intersection(trace[:-1]) and
         (trace[-1] in EOS or len(trace)==2045), 'field termination')
    need(r['prediction']==opening+tok.decode(trace,skip_special_tokens=True) and
         math.isfinite(r['elapsed_seconds']) and r['elapsed_seconds']>0, 'field decode')
