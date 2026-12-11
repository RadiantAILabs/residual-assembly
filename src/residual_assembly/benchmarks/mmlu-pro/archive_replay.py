"""Custodial, read-only replay of the registered 70/4/2. No publisher or grader."""
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from residual_assembly.policies import mmlu_projection as project
from residual_assembly.runtime.policy import execute
from residual_assembly.policies.mmlu_native import LETTERS, strict_final
from residual_assembly.policies.mmlu_extraction import _extract_from_answer_payloads
from producers.receipts import native_binding, check_bound, check_ledger

PKG = Path(__file__).resolve().parent
SIZES = {'original':70, 'transfer':4, 'economics':2}
INPUT_MANIFEST = '5921a669baf8c8b78a79132c084afed2e1e058bd815cb741bb437bd1745af43d'
BOUND_RUN = 'choice-reader/bound-options/runs/621c551d65b58c43bfbd8898e898637a4139523a1dfca11e95e585f5403e437a'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, pin):
    raw = path.read_bytes()
    require(sha(raw)==pin, 'archive checksum mismatch: '+path.name)
    return json.loads(raw)


def read_json(path):
    return json.loads(path.read_bytes())


def archive_rows(overnight, benchmark, panel, token_audit=None):
    study = overnight/'mmlu_accounting'
    raw = (study/'INPUTS.sha256').read_bytes()
    require(sha(raw)==INPUT_MANIFEST,'predecision input manifest')
    pins = {f:p for p,f in (line.split() for line in raw.decode().splitlines())}
    enrolled = checked(study/'inputs'/f'{panel}.json', pins[f'inputs/{panel}.json'])['rows']
    require(len(enrolled)==len({r['id'] for r in enrolled})==SIZES[panel],'panel size')
    bound_run = benchmark/BOUND_RUN
    if panel=='original':
        inv = checked(overnight/'coverage/study/inventory/mmlu70.json',
                      'b4f971b2c06c0482b5b1d6249b26d37d5dcc9be5c0cf109bd361c9366d41583d')
        eligible = checked(overnight/'mmlu_repair2/study/eligibility.json',
                           'be443792a995e42c87467378fafcc429ac4d77e49e40f0abcb22d121a00b094d')
        screen = {r['id']:r['open'] for r in eligible}
        archive = benchmark/'incoming/secondary-full/mmlu_pro.jsonl.gz'
        require(sha(archive.read_bytes())==inv['public_source']['sha256'],'public options archive')
        public = {}
        with gzip.open(archive,'rb') as stream:
            for m,line in zip(inv['rows'],stream,strict=True):
                require(sha(line)==m['public_line_sha256'],'source line')
                public[m['id']]=json.loads(line)
        parents = {}
        for shard in (benchmark/'results/secondary-full/raw/mmlu_pro').glob('*.jsonl.gz'):
            with gzip.open(shard,'rb') as stream:
                for line in stream:
                    uid = json.loads(line)['id']
                    require(uid not in parents,'duplicate native parent')
                    parents[uid]=line
        roster = checked(bound_run/'inputs/manifest.json','3ebe4ed8bf1aa83707d1120170fec697b5f4d31f40475cfa2653c42c6de23382')
        bound_paths = {r['id']:r['path'] for r in roster if r['suite']=='mmlu_pro'}
    else:
        cohort = overnight/('mmlu_repair2' if panel=='transfer' else 'mmlu_property_type')
        parent_dir = cohort/'stable/transfer-parents'
        public = {r['id']:r['public'] for r in read_json(cohort/'study'/f'{panel}.json')}
        screen = {uid:True for uid in public}
        parents = {uid:(parent_dir/(uid.split('/')[1]+'.json')).read_bytes() for uid in public}
    for ref in enrolled:
        uid = ref['id']
        require(re.fullmatch(r'mmlu_pro/\d+',uid) and project.digest(public[uid])==ref['case_sha256']
                and sha(parents[uid])==ref['parent_sha256'], 'case or native identity')
        case = project.case_from_prompt(public[uid]['prompt'])
        native = json.loads(parents[uid])
        require(native['id']==uid and native['case_sha256']==ref['case_sha256'] and native['arm']=='ordinary'
                and native['index']==ref['index'], 'native parent custody')
        native_binding(public[uid],native)
        width = len(case['options'])
        n = project.native_evidence(native['prediction'],native['raw_generation'],native['answer_channel'],width)
        official=_extract_from_answer_payloads(native['prediction'],set(LETTERS[:width])) or ''
        strict=strict_final(native['prediction'],LETTERS[:width]) if native['answer_channel']=='final' else None
        projected_strict=n['last_line'] if n['channel']=='final' and n['last_line'] in LETTERS[:width] and set(n['declarations'])=={n['last_line']} else None
        require(official==project.native_choice(n,width) and strict==projected_strict,'native extractor projection mismatch')
        candidates = project.conflicts(n,width,project.form_counts(case['options']),project.native_choice(n,width))
        num = uid.split('/')[1]
        receipt = None
        provenance = dict(public_sha256=ref['case_sha256'], native_sha256=ref['parent_sha256'],
                          native_tokens_sha256=project.digest(native['token_ids']))
        if candidates:
            if panel=='original':
                file = bound_paths[uid]
                require(re.fullmatch(r'mmlu_pro-\d+\.json',file),'bound filename')
                raw = (bound_run/'receipts'/file).read_bytes()
                packet = read_json(bound_run/'inputs'/file)
                receipt = json.loads(raw)
                provenance['bound_sha256'] = sha(raw)
            else:
                path = (cohort/'out/economics/controls' if panel=='economics' else cohort/'stable/transfer')/(num+'.json')
                raw = path.read_bytes()
                rec = json.loads(raw)
                require(rec['case_sha256']==ref['case_sha256'] and rec['parent_sha256']==ref['parent_sha256'],'bound ancestry')
                packet,receipt = rec['bound']['packet'],rec['bound']['receipt']
                provenance['bound_container_sha256'] = sha(raw)
            check_bound(public[uid],case,native,receipt)
            notes = {chr(66+i):f'Proposed option {l}. {case["options"][ord(l)-65]}' for i,l in enumerate(candidates)}
            require(receipt['id']==uid and packet['question']==case['stem'] and list(packet['notes'].items())==list(notes.items()),'bound packet order')
        read = None
        source = None
        screen_counts = project.screen_counts(case,screen[uid])
        money = bool(screen_counts and screen_counts[0] and screen_counts[1]>=2)
        if money and project.measured(project.axis_evidence(case))=='GDP':
            source = ref['source']
            require(source['case']==case and project.digest(source)==ref['source_sha256'],'accounting source custody')
            call, = [c for c in source['calls'] if c['name']=='ledger']
            p = overnight/'mmlu_zero/out'/panel/'stages'/num/'ledger.json'
            stage = checked(p,call['stage_sha256'])
            require(stage['identity']['public']==ref['case_sha256'] and stage['identity']['parent']==ref['parent_sha256']
                    and stage['read']==call['read'] and source['system']['model_manifest']==project.MODEL,'ledger custody')
            read = check_ledger(public[uid],case,ref['parent_sha256'],stage)
            provenance['ledger_stage_sha256'] = call['stage_sha256']
        row = project.prepare(case,native,screen[uid],receipt,read)
        if token_audit is not None:
            token_audit(public[uid],native,receipt,source)
        yield ref['index'],row,provenance


def replay(config, overnight, benchmark):
    """Seal model inputs before joining per-row predictions to signed output hashes."""
    aggregate = read_json(PKG/'evidence/aggregate.json')
    summary = {}
    release_rows = {}
    comparisons = {}
    for panel in SIZES:
        inputs = list(archive_rows(overnight,benchmark,panel))
        predictions = [execute(config,{'row':row}) for _,row,_ in inputs]
        seal = checked(overnight/'mmlu_accounting/out'/panel/'seal.json',aggregate['release']['seals'][panel])
        counts = Counter()
        pins = []
        safe = []
        for (idx,row,orig),prediction,ref in zip(inputs,predictions,seal['rows'],strict=True):
            values = {step['let']:step['value'] for step in prediction['trace'] if 'let' in step}
            require(idx==ref['index'] and orig['public_sha256']==ref['case_sha256'] and orig['native_sha256']==ref['parent_sha256'], 'signed decision order')
            prior = values['prior']
            answer = prediction['value']
            require(sha(prior.encode())==ref['strong'] and answer==ref['arms']['accounting']['utf8'] and
                    sha(answer.encode())==ref['accounting'],'decision bytes differ on '+panel+' index '+str(idx))
            require((row['screen'] is not None)==ref['screened'] and values['admitted']==ref['eligible'] and
                    (values.get('axis') or None)==ref['structural_axis'],'predecision stage parity')
            counts['exact']+=1
            counts['native_to_prior_changes']+=values['ordinary']!=prior
            counts['prior_to_final_changes']+=answer!=prior
            counts['conflicts']+=bool(values['candidates'])
            counts['bound_reads_accepted']+=values['bound']
            counts['positive_screen']+=row['screen'] is not None
            counts['monetary']+=values['admitted']
            counts['gdp']+=values.get('gdp',False)
            counts['unique_proofs']+=values.get('supported',False)
            counts['public_rows']+=row['case'] is None
            pins.append(dict(index=idx,packet_sha256=project.digest({'row':row}),**orig,
                             native_answer_sha256=sha(values['ordinary'].encode()),
                             prior_sha256=ref['strong'],accounting_sha256=ref['accounting']))
            if row['case'] is None:
                safe.append({'row':row})
        summary[panel]=dict(counts)
        comparisons[panel]=pins
        release_rows[panel]=safe
    return summary,release_rows,comparisons
