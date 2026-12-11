#!/usr/bin/env python3
"""Custodial tokenizer-only audit of issued native outputs and the frozen GDP reads."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from archive_replay import archive_rows, SIZES, read_json, require
from producers.receipts import check_model, messages
from residual_assembly.policies import mmlu_projection as proj


def encode(tok, prompt):
    return tok.encode(prompt,add_special_tokens=False)


def chat(tok,msgs,thinking):
    return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=thinking)


def verify_native(tok,public,n):
    ids=n['token_ids']
    prompt=chat(tok,[dict(role='user',content=public['prompt'])],True)
    encoded=encode(tok,prompt)
    require(hashlib.sha256(prompt.encode()).hexdigest()==n['prompt_sha256'] and proj.digest(encoded)==n['input_ids_sha256']
            and len(encoded)==n['input_tokens'],'native prompt token binding')
    ends={248044,tok.eos_token_id}
    ended=ids[-1] in ends
    require(not ends.intersection(ids[:-1]) and n['stop']==('eos' if ended else 'length'),'native EOS')
    text=tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False)
    parts=text.split('</think>',1)
    channel=('final',parts[1].lstrip()) if len(parts)==2 else ('reasoning_incomplete','')
    require(tok.decode(ids,skip_special_tokens=False)==n['raw_generation'] and channel==(n['answer_channel'],n['prediction']),'native decode')


def verify_search(tok,s):
    for step in s['trace']:
        if step['op'] not in ('ground','read'):
            continue
        for g in step['generations']:
            text=tok.decode(g['tokens'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            require(text==g['raw_text'],'search generation decode')
        if step['op']=='read':
            sel=step['selection']
            require(encode(tok,sel['prefix'])==sel['prefix_ids'],'relation prefix token identity')
            for suffix,ids in zip(sel['suffixes'],sel['suffix_ids'],strict=True):
                require(encode(tok,sel['prefix']+suffix)==sel['prefix_ids']+ids,'relation suffix token identity')


def verify_read(tok,case,r,ledger):
    if ledger:
        require(chat(tok,messages(case,proj.measured(proj.axis_evidence(case))),False)==r['prompt'],'ledger call template differs')
    ids=encode(tok,r['prompt'])
    require(proj.digest(ids)==r['input_ids_sha256'] and len(ids)==r['input_tokens'],'prompt tokens')
    tokens=r['tokens']
    ended=tokens[-1]==tok.eos_token_id
    require(r['complete']==ended and tok.eos_token_id not in tokens[:-1] and
            tok.decode(tokens[:-1] if ended else tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)==r['output'],
            'raw generation IDs and decode')
    if ledger:
        prefix=[]
        for g,limit in zip(r['generations'],[1,95],strict=True):
            seq=g['tokens']
            require(0<len(seq)<=limit and len(g['steps'])==len(seq) and not g['captures'] and not g['replacements']
                    and (seq[-1]==tok.eos_token_id or len(seq)==limit),'two-generation ledger cap')
            for i,(step,t) in enumerate(zip(g['steps'],seq,strict=True)):
                require(step==dict(emitted=t,source_token_position=None,input_ids=ids+prefix if i==0 else [seq[i-1]]),'ledger sequential inputs')
            prefix.extend(seq)
        require(prefix==tokens,'ledger token concatenation')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('overnight','benchmark','tokenizer'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    from transformers import AutoTokenizer
    check_model(args.tokenizer,tokenizer_only=True)
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True,trust_remote_code=False)
    counts=Counter()
    def audit(public,native,search,source):
        verify_native(tok,public,native)
        counts['native_parents']+=1
        counts['native_generated_tokens']+=len(native['token_ids'])
        if search is not None:
            verify_search(tok,search)
            counts['bound_receipts']+=1
        if source:
            for call in source['calls']:
                verify_read(tok,source['case'],call['read'],call['name']=='ledger')
                counts['GDP_existing_model_calls']+=1
                counts['GDP_generated_tokens']+=len(call['read']['tokens'])
    for name in SIZES:
        list(archive_rows(args.overnight,args.benchmark,name,token_audit=audit))
    probes=read_json(Path(__file__).resolve().parent/'fixtures/historical-ledgers.json')
    for probe in probes:
        path=args.overnight/'mmlu_zero/synthetic/stages'/probe['name']/'ledger.json'
        require(hashlib.sha256(path.read_bytes()).hexdigest()==probe['stage_sha256'],'historical ledger stage pin')
        verify_read(tok,probe['case'],read_json(path)['read'],True)
        counts['authored_task_ledgers']+=1
    print(json.dumps(dict(counts),indent=2))


if __name__=='__main__':
    main()
