#!/usr/bin/env python3
"""Verify this installed-core delivery. All scored data stay on the verifier side."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from residual_assembly.compiler.core import build_plan, compile_program, load_plan
from residual_assembly.runtime.policy import execute
from residual_assembly.policies import mmlu_projection as projection
from residual_assembly.policies.mmlu_accounting import project

from archive_replay import SIZES, checked, read_json, replay, require, sha
from fixtures.accounting_units import run as host_units
from fixtures.reviewed_cases import run as reviewed_cases

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/'evidence'
FIXTURES = HERE/'fixtures'
KEY = 'ed5a92b7dfde44ab807806179ff86ce2a762e95d134613d774e63a9e0bbff11b'
MANIFEST = '71a5ca9bf6fe36fd25836983da528f204212a2f605b1413c153002ab8e0e9b2a'


def installed_runtime():
    from residual_assembly.policies import mmlu
    manifest=HERE/'RUNTIME.sha256'
    for line in manifest.read_text().splitlines():
        pin,filename=line.split()
        parts=Path(filename).parts
        if parts[:4]==('core','src','residual_assembly','policies') and len(parts)==5 and parts[4].startswith('mmlu') and parts[4].endswith('.py'):
            path=Path(mmlu.__file__).with_name(parts[4])
        elif parts[0]=='package' and '..' not in parts and len(parts)>=2:
            path=HERE.joinpath(*parts[1:])
        else:
            raise ValueError('unexpected production file')
        require(sha(path.read_bytes())==pin,'production file differs: '+filename)
    return sha(manifest.read_bytes())


def historical_scores():
    key, manifest = EVIDENCE/'verifier.pem', EVIDENCE/'FINAL.sha256'
    require(sha(key.read_bytes())==KEY and sha(manifest.read_bytes())==MANIFEST,'verifier identity')
    subprocess.run(['openssl','pkeyutl','-verify','-rawin','-pubin','-inkey',str(key),'-in',str(manifest),
                    '-sigfile',str(EVIDENCE/'FINAL.ed25519')],check=True,stdout=subprocess.DEVNULL)
    members = dict((name,pin) for pin,name in (line.split() for line in manifest.read_text().splitlines()))
    scores = checked(EVIDENCE/'aggregate.json',members['aggregate.json'])
    for name in ('grade-timing.json','replayed-release.json','fixture-replay.json'):
        checked(EVIDENCE/name,members[name])
    require(read_json(EVIDENCE/'replayed-release.json')['common_seal']==scores['release'],
            'published independent replay seal differs')
    seals = checked(EVIDENCE/'ALL-SEALS.json',scores['common_seal'])
    require(scores['release']==seals and sha((EVIDENCE/'INPUTS.sha256').read_bytes())==seals['inputs'],'signed scientific ancestry')
    return {k:{name:v['correct'][name] for name in ('native','strong','accounting')} for k,v in scores['panels'].items()}


def negative_tests(config, example):
    from residual_assembly.policies.mmlu import top_note
    require(top_note([-4,-4,-8])==0 and top_note([-4,-1,-2])==1,'stable negative-margin ranking')
    def change(row, path, value):
        target=row
        for key in path[:-1]:
            target=target[key]
        target[path[-1]]=value
    def rejected(packet):
        try:
            execute(config,packet)
        except ValueError:
            return
        raise AssertionError('malformed input accepted')
    cases=[
        (['gold'],'B'), (['eligible'],True), (['selected'],1), (['id'],'mmlu_pro/1'),
        (['width'],True), (['native','winner'],'B'), (['axis','mode'],'invalid'),
        (['axis','numeric'],False), (['form'],[1,0]), (['screen'],[1,1]),
        (['ledger','output'],'lamp | PRODUCT | PLUS | 7'),
        (['ledger','case_sha256'],'f'*64), (['ledger','model_manifest'],'f'*64),
        (['ledger','complete'],1), (['ledger'],None), (['case','options',0],'$155'),
        (['native','mentions'],['C']), (['source_slot'],1)
    ]
    for path,value in cases:
        test=deepcopy(example)
        change(test,path,value)
        rejected({'row':test})
    rejected({'row':example,'gold':'B'})
    rejected(example)
    def answer(row):
        return execute(config,{'row':row})['value']
    def ledger(row, output, complete=True):
        row['ledger']=projection.ledger_evidence(row['case'],dict(output=output,complete=complete))
    # Valid but incorrect or incomplete reads must preserve actual native bytes.
    for output,complete in [('UNKNOWN',True),('other quote | PRODUCT | PLUS | 56',True),
                            ('lamps | PRODUCT | MINUS | 7*8',True),('lamps | PRODUCT | PLUS | n1*n0',False)]:
        r=deepcopy(example)
        ledger(r,output,complete)
        require(answer(r)=='A','failed ledger changed the incumbent')
    ambiguous=deepcopy(example)
    ambiguous['native']['declarations']=['C','A']
    require(answer(ambiguous)=='A','ambiguous strict extraction bypassed protection')
    positional=deepcopy(example)
    opts=positional['case']['options']
    opts[1],opts[2]=opts[2],opts[1]
    positional['axis']=projection.axis_evidence(positional['case'])
    ledger(positional,positional['ledger']['output'])
    require(answer(positional)=='C','original option ordering was ignored')
    registered=read_json(FIXTURES/'registered-carries.json')
    base=next(p['row'] for p in registered['original'] if p['row']['search'] and 'logits' in p['row']['search'])
    from producers.native_sample import stop_ids
    for configured in (248044,[248044],[248044,248046]):
        eos=stop_ids(configured,248046)
        require(eos=={248044,248046},'model plus tokenizer EOS')
        for terminal in eos:
            stream=[32,terminal,45]
            require(next(i for i,t in enumerate(stream) if t in eos)==1,'native termination')
    probe=deepcopy(base)
    probe['native']=dict(payloads=['A'],declarations=['A'],last_line='A',channel='final',think_closed=True,mentions=['B'])
    probe['search']['logits']=[[0,1],[2,0]]
    probe['search']['condition']=projection.field('prıce\n','The price index rose.')
    require(answer(probe)=='A','dotless i failed case-folded ground protection')
    probe['search']['condition']=projection.field('PRICE\n','The price index rose.')
    require(answer(probe)=='B','unique matching condition should allow B')
    for val in [True, '1', float('nan'), float('inf')]:
        r=deepcopy(base)
        r['search']['logits'][0][0]=val
        rejected({'row':r})
    r=deepcopy(base)
    r['search']['logits'].pop()
    rejected({'row':r})
    r=deepcopy(base)
    r['search']['selected_address']='B'
    rejected({'row':r})
    for i in range(len(base['search']['logits'])):
        r=deepcopy(base)
        pairs=r['search']['logits']
        for j in range(len(pairs)):
            pairs[j]=[-1 if i==j else -3,0]
        ordinary=projection.native_choice(r['native'],r['width'])
        candidates=projection.conflicts(r['native'],r['width'],r['form'],ordinary)
        require(answer(r)==candidates[i],'relation did not follow changed Qwen margins')
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overnight',type=Path,help='custodied frozen study collection')
    parser.add_argument('--benchmark',type=Path,help='custodied benchmark archive root')
    args=parser.parse_args()
    if (args.overnight is None)!=(args.benchmark is None):
        parser.error('provide both archive roots')
    runtime_hash=installed_runtime()
    config=load_plan(HERE/'policy.tqc')
    plan=build_plan(compile_program(HERE/'policy.ra'))
    require(plan==read_json(HERE/'policy.tqc'),'compiled source differs')
    scores=historical_scores()
    expected=read_json(FIXTURES/'cli-expected.json')
    example=read_json(FIXTURES/'cli-example.json')
    value=execute(config,example)['value']
    require(dict(value=value,utf8_bytes=len(value.encode()),sha256=sha(value.encode()))==expected,'CLI example')
    fallback=execute(config,read_json(FIXTURES/'cli-fallback.json'))
    require(fallback['value']=='A' and any(s.get('unless')=='grounded' and s['taken'] for s in fallback['trace']),
            'genuine malformed ledger must retain the synthetic wrong incumbent')
    expectations=read_json(EVIDENCE/'historical-expectations.json')
    probes=read_json(FIXTURES/'historical-ledgers.json')
    for probe,ref in zip(probes,expectations,strict=True):
        require(sha(probe['ledger']['output'].encode())==probe['output_sha256'],'fixture read checksum')
        res=project(probe['case'],probe['ledger'])
        require(dict(name=probe['name'],value=res.get('value'),slot=res['slot'])==ref,'historical fixture differs')
    compact=read_json(FIXTURES/'registered-carries.json')
    pins=read_json(EVIDENCE/'parity.json')
    cover={}
    for panel,n in SIZES.items():
        by_input={r['packet_sha256']:r for r in pins[panel]}
        require(len(pins[panel])==n,'missing registered comparison')
        for packet in compact[panel]:
            output=execute(config,packet)
            trace={s['let']:s['value'] for s in output['trace'] if 'let' in s}
            ref=by_input[projection.digest(packet)]
            require(sha(trace['ordinary'].encode())==ref['native_answer_sha256'] and sha(trace['prior'].encode())==ref['prior_sha256']
                    and sha(output['value'].encode())==ref['accounting_sha256'],'public replay mismatch')
        cover[panel]=len(compact[panel])
    require(cover==dict(original=68,transfer=4,economics=2),'public fixture coverage')
    result=dict(runtime_manifest_sha256=runtime_hash,compiled_sha256=sha((HERE/'policy.tqc').read_bytes()),signed_correct=scores,public_replay=cover,host_fixtures=len(host_units()),historical_ledgers=len(probes),
                authored_ledger_support=sum(ref['slot'] is not None for ref in expectations),
                corruption_and_counterfactuals=negative_tests(config,example['row']))
    result['reviewed_public_fixtures']=reviewed_cases(config)
    if args.overnight is not None:
        counts,release_rows,references=replay(config,args.overnight,args.benchmark)
        require(counts==read_json(EVIDENCE/'counts.json') and compact==release_rows and pins==references,'archival release differs')
        result['full_registered_replay']=counts
    require('torch' not in sys.modules and 'transformers' not in sys.modules,'model-free replay imported a model dependency')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
