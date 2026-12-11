"""Data-only receipt preparation for a new, reviewed public economics input."""
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
import re

from residual_assembly.policies import mmlu_projection as proj
from residual_assembly.policies.mmlu_ledger import CLASSIFY, fields
from residual_assembly.policies.mmlu_validation import validate
from residual_assembly.policies.mmlu_surface import accounting_source_allowed, validate_case

HERE = Path(__file__).resolve().parent
HEAD = ("Answer the following multiple choice question. The last line of your response should be in the following "
        "format: 'Answer: A/B/C/D/E/F/G/H/I/J' (e.g. 'Answer: A').")
SYSTEM = dict(cpu=[4,6],threads=2,runtime=['3.12.16','2.10.0+cu126','5.21.0'],model_manifest=proj.MODEL)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    require(len(dict(pairs))==len(pairs),'duplicate JSON key')
    return dict(pairs)


def load(path, pin=None, *, limit=64 * 1024 * 1024):
    with path.open('rb') as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, 'input file exceeds byte limit')
    if pin is not None:
        require(re.fullmatch('[a-f0-9]{64}',pin) and hashlib.sha256(raw).hexdigest()==pin,'unexpected receipt bytes')
    return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda _: invalid_number())


def invalid_number():
    raise ValueError('non-finite JSON number')


def save(path, value):
    data=(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    with NamedTemporaryFile(dir=path.parent,delete=False) as temporary:
        pending=Path(temporary.name)
        try:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(pending,path)
        finally:
            pending.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def check_model(checkpoint, *, tokenizer_only=False):
    manifest=HERE/'posttrained-files.sha256'
    require(hashlib.sha256(manifest.read_bytes()).hexdigest()==proj.MODEL,'unexpected checkpoint manifest')
    for line in manifest.read_text().splitlines():
        pin,name=line.split()
        if tokenizer_only and name.startswith('model.safetensors'):
            continue
        with (checkpoint/name).open('rb') as stream:
            require(hashlib.file_digest(stream,'sha256').hexdigest()==pin,'checkpoint differs: '+name)


def contract(case, axis='GDP'):
    return [CLASSIFY,fields(case['stem'],axis),96]


def messages(case, axis='GDP'):
    instruction,data,_=contract(case,axis)
    return [dict(role='system',content=instruction),dict(role='user',content=json.dumps(data,ensure_ascii=False))]


def render_public(case):
    validate_case(case)
    options = '\n'.join(chr(65+i) + ') ' + v for i, v in enumerate(case['options']))
    return HEAD + '\n\n' + case['stem'] + '\n\n' + options


def public_case(public):
    require(type(public) is dict and set(public)=={'id','benchmark','prompt'} and public['benchmark']=='mmlu_pro'
            and isinstance(public['id'],str) and re.fullmatch(r'[A-Za-z0-9_/-]{1,128}',public['id'])
            and isinstance(public['prompt'],str) and len(public['prompt'])<=32768,'invalid public record')
    require(public['prompt'].startswith(HEAD + '\n\n'), 'unexpected public prompt header')
    case = proj.case_from_prompt(public['prompt'])
    require(public['prompt'] == render_public(case), 'ambiguous or noncanonical public prompt')
    return case


def native_binding(public, native):
    require(native['id']==public['id'] and native['benchmark']=='mmlu_pro' and native['arm']=='ordinary'
            and native['case_sha256']==proj.digest(public) and native['model_manifest']==proj.MODEL
            and native['hook'] is None and native['reasoning_enabled'] is True and native['assistant_prefix'] is False
            and native['history_condition'] is None,'native provenance differs')
    ids=native['token_ids']
    require(isinstance(ids,list) and 0<len(ids)<=32768 and all(type(i) is int and 0<=i<248320 for i in ids)
            and native['stop'] in ('eos','length') and (native['stop']=='eos' or len(ids)==32768),'native token envelope')
    ends={248044:'<|endoftext|>',248046:'<|im_end|>'}
    ended=ids[-1] in ends
    require(ended==(native['stop']=='eos') and not any(i in ends for i in ids[:-1]),'native stop mismatch')
    raw=native['raw_generation']
    require(isinstance(raw,str) and len(raw)<=1048576,'native generation text size')
    if ended:
        terminator=ends[ids[-1]]
        require(raw.endswith(terminator),'native terminator text mismatch')
        raw=raw[:-len(terminator)]
    _, boundary, final=raw.partition('</think>')
    expected=('final',final.lstrip()) if boundary else ('reasoning_incomplete','')
    require((native['answer_channel'],native['prediction'])==expected,'native final channel differs from generation')
    settings=native['settings']
    require(type(settings.get('seed')) is int and 0<=settings['seed']<2**32 and
            settings==dict(seed=settings['seed'],temperature=1.0,top_p=.95,top_k=20,presence_penalty=1.5,
                           max_new_tokens=32768),'native sampling ABI differs')


def search_packet(public, case, native):
    width=len(case['options'])
    n=proj.native_evidence(native['prediction'],native['raw_generation'],native['answer_channel'],width)
    options=proj.conflicts(n,width,proj.form_counts(case['options']),proj.native_choice(n,width))
    if not options:
        return None
    notes={chr(66+i):f"Proposed option {letter}. {case['options'][ord(letter)-65]}" for i,letter in enumerate(options)}
    return dict(id=public['id'],question=case['stem'],notes=notes)


def check_bound(public, case, native, receipt):
    """Verify original per-option scorer prompts, using the generations before the relation read."""
    from residual_assembly.backends.qwen35.search_prompts import stage_prompt, scorer_prompts, parse_field, InvalidField
    from residual_assembly.compiler.search_plan import parse
    packet=search_packet(public,case,native)
    require(packet is not None and receipt['id']==public['id'],'bound call identity')
    plan=parse((HERE/'bound.ra').read_text())['search_steps']
    stages=[e for e in receipt['trace'] if e['op'] in ('ground','read')]
    require(1<=len(stages)<=3,'bound call count')
    facts={}
    for stage,op in zip(stages,plan):
        require(stage['op']==op['op'] and stage['name']==op['name'],'bound program differs')
        if op['op']=='ground':
            require(stage['prompt']==stage_prompt(case['stem'],op['question']),'ground prompt differs')
            raw=stage['raw_text']
            require(raw==''.join(g['raw_text'] for g in stage['generations']),'ground generation text differs')
            try:
                val,_=parse_field(raw,'')
            except InvalidField:
                require(stage is stages[-1],'continued after incomplete ground')
                break
            facts[op['name']]=dict(name=op['name'],value=val,address=None)
        else:
            operands=[facts[k] for k in op['using']]
            key=re.sub(r'\{(\w+)\}',lambda m:facts[m[1]]['value'],op['key'])
            prefix,suffixes=scorer_prompts(case['stem'],operands,key,packet['notes'])
            require(stage['prompt']==stage_prompt(case['stem'],op['question'],operands,packet['notes']) and
                    stage['selection']['prefix']==prefix and stage['selection']['suffixes']==suffixes,'relation candidates or prompt differ')


def check_ledger(public,case,native_pin,stage):
    if stage.get('schema')=='mmlu.ledger/1':
        require(stage['model_manifest']==proj.MODEL and stage['public_sha256']==proj.digest(public)
                and stage['native_sha256']==native_pin and stage['call_sha256']==proj.digest(contract(case)),
                'ledger call binding differs')
    else:
        key=stage['identity']
        require(key['name']=='ledger' and key['public']==proj.digest(public) and key['parent']==native_pin
                and key['abi']==proj.digest([*contract(case),dict(SYSTEM,host=os.environ['RA_MMLU_ARCHIVE_HOST'])]),'ledger source or stage ABI differs')
    r=stage['read']
    if r.get('stop')=='input_cap':
        require(type(r['input_tokens']) is int and r['input_tokens']>=1024 and 'output' not in r,'ledger input cap')
        return r
    ra=r['generations']
    require(len(ra)==2 and [g['name'] for g in ra]==['begin_ledger','finish_ledger'] and
            [g['token_artifact'] for g in ra]==['opening','entries'] and r['tokens']==ra[0]['tokens']+ra[1]['tokens']
            and len(ra[0]['tokens'])==1 and 1<=len(ra[1]['tokens'])<=95 and
            all(type(i) is int and 0<=i<248320 for i in r['tokens']) and
            type(r['complete']) is bool and r['stop']==ra[1]['stop'] and
            r['complete']==(r['tokens'][-1]==248046 and 248046 not in r['tokens'][:-1] and r['stop']=='EOS'),
            'ledger generations or completion differ')
    inputs=ra[0]['steps'][0]['input_ids']
    require(len(inputs)==r['input_tokens'] and proj.digest(inputs)==r['input_ids_sha256'],'ledger prompt IDs')
    for g,limit in zip(ra,[1,95],strict=True):
        tokens=g['tokens']
        require(g['captures']==g['replacements']==[] and len(tokens)==len(g['steps']) and
                g['stop']==('EOS' if tokens[-1]==248046 else 'budget') and
                (tokens[-1]==248046 or len(tokens)==limit) and 248046 not in tokens[:-1], 'ledger stage boundary')
        for i,(t,step) in enumerate(zip(tokens,g['steps'],strict=True)):
            require(step==dict(emitted=t,input_ids=inputs if i==0 else [tokens[i-1]],source_token_position=None),
                    'ledger stage token or continuation differs')
        inputs=inputs+tokens
    return r


def prepare_pinned(public,native,native_pin,search,stage):
    case=public_case(public)
    native_binding(public,native)
    if search is not None:
        check_bound(public,case,native,search)
    read=check_ledger(public,case,native_pin,stage) if stage is not None else None
    # The caller supplies a reviewed economics case. The monetary and axis gates run again.
    return {'row':validate(proj.prepare(case,native,accounting_source_allowed(case),search,read))}
