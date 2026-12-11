#!/usr/bin/env python3
"""Run native sampling, conditional Qwen stages, and the installed policy on a new economics case."""
import argparse
import hashlib
from pathlib import Path
import platform
import sys

from producers import receipts
from residual_assembly.policies import mmlu_projection as p
from residual_assembly.compiler.core import load_plan
from residual_assembly.runtime.policy import execute

from residual_assembly.policies.mmlu_surface import BLOCK, accounting_source_allowed, safe_fragment


def reviewed_public(case):
    prompt = receipts.render_public(case)
    return dict(id='economics/'+p.digest(case)[:20], benchmark='mmlu_pro', prompt=prompt)


def local_stages(case,public,native,native_pin,checkpoint):
    packet = receipts.search_packet(public,case,native)
    counts = p.screen_counts(case,accounting_source_allowed(case))
    gdp = bool(counts and counts[0] and counts[1]>=2 and p.measured(p.axis_evidence(case))=='GDP')
    if packet is None and not gdp:
        return None,None
    import torch
    import transformers
    from residual_assembly.backends.qwen35.engine import Engine
    from residual_assembly.backends.qwen35 import composition
    from residual_assembly.backends.qwen35.search import _execute,validate_packet
    from residual_assembly.backends.qwen35.search_native import NativeSearch
    from residual_assembly.backends.qwen35.search_prompts import parse_field, InvalidField
    from residual_assembly.compiler import composition_plan,search_plan

    engine=Engine(checkpoint,configure_threads=False,device='cpu',precision='bf16')
    torch.set_num_threads(2)
    search=None
    if packet:
        class ReviewedSearch(NativeSearch):
            def ground(self,prompt):
                emission=super().ground(prompt)
                try:
                    value,_=parse_field(emission['raw_text'],emission['first_raw'])
                except InvalidField:
                    return emission
                safe_fragment(value)
                receipts.require(not BLOCK.search(value) or value.casefold() in case['stem'].casefold(),
                                 'unreviewed ground phrase outside source scope')
                return emission
        validate_packet(packet)
        steps=search_plan.parse((receipts.HERE/'bound.ra').read_text())['search_steps']
        with torch.inference_mode():
            search=_execute(steps,packet,ReviewedSearch(engine))
    if not gdp:
        return search,None
    prompt=engine.tok.apply_chat_template(receipts.messages(case),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=engine.encode(prompt)
    if len(ids)+1>1024:
        read=dict(stop='input_cap',prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),input_tokens=len(ids))
    else:
        plan=composition_plan.parse((receipts.HERE/'ledger.ra').read_text())
        runs=composition.execute(plan,engine,prompt)['generations']
        tokens=runs[0]['tokens']+runs[1]['tokens']
        eos=engine.tok.eos_token_id
        end=eos not in tokens[:-1] and tokens[-1]==eos and runs[1]['stop']=='EOS'
        read=dict(prompt=prompt,input_tokens=len(ids),input_ids_sha256=p.digest(ids),tokens=tokens,stop=runs[1]['stop'],
                  complete=end,generations=runs,output=engine.tok.decode(tokens[:-1] if end else tokens,
                      skip_special_tokens=False,clean_up_tokenization_spaces=False))
    stage=dict(schema='mmlu.ledger/1',public_sha256=p.digest(public),native_sha256=native_pin,model_manifest=p.MODEL,
               call_sha256=p.digest(receipts.contract(case)),producer=dict(python=platform.python_version(),
               torch=str(torch.__version__),transformers=transformers.__version__,device='cpu'),read=read)
    return search,stage


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--plan-only','--check',action='store_true')
    parser.add_argument('--case-sha256',help='detached digest of the reviewed public case file')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    case=receipts.load(args.case,args.case_sha256,limit=256 * 1024)
    public=reviewed_public(case)
    if args.plan_only:
        print('Public economics case',p.digest(public),'option count',len(case['options']))
        return
    if not args.model or not args.out or type(args.seed) is not int or not 0<=args.seed<2**32:
        parser.error('generation requires a local --model, explicit uint32 --seed, and new --out directory')
    receipts.require(sys.platform.startswith('linux'),'local generation requires Linux')
    receipts.check_model(args.model)
    from producers.native_sample import sample
    args.out.mkdir(exist_ok=False,parents=True)
    receipts.save(args.out/'public.json',public)
    native=sample(args.model,public,args.seed)
    native_pin=receipts.save(args.out/'native.json',native)
    bound,ledger=local_stages(case,public,native,native_pin,args.model)
    pins={'native.json':native_pin}
    for filename,value in [('bound.json',bound),('ledger.json',ledger)]:
        if value is not None:
            pins[filename]=receipts.save(args.out/filename,value)
    packet=receipts.prepare_pinned(public,native,native_pin,bound,ledger)
    receipts.save(args.out/'row.json',packet)
    receipts.save(args.out/'receipt-hashes.json',pins)
    config=load_plan(Path(__file__).resolve().with_name('policy.tqc'))
    print(execute(config,packet)['value'])


if __name__=='__main__':
    main()
