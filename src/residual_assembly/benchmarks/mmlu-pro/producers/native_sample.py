"""MMLU specialization of the archived score-panel.predict CUDA sampler."""
import hashlib
from time import monotonic

from residual_assembly.policies.mmlu_projection import digest, MODEL


def stop_ids(model_eos, tokenizer_eos):
    return ({model_eos} if isinstance(model_eos,int) else set(model_eos)) | {tokenizer_eos}


def sample(checkpoint, public, seed):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, TopKLogitsWarper, TopPLogitsWarper

    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
    model,info=Qwen3_5ForCausalLM.from_pretrained(checkpoint,dtype=torch.bfloat16,local_files_only=True,
        attn_implementation='sdpa',output_loading_info=True,trust_remote_code=False)
    if any(info.get(k) for k in ('missing_keys','mismatched_keys','error_msgs')):
        raise ValueError('incomplete native checkpoint')
    model.eval().requires_grad_(False).to('cuda')
    start=monotonic()
    prompt=tok.apply_chat_template([dict(role='user',content=public['prompt'])],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=True)
    ids=tok.encode(prompt,add_special_tokens=False)
    limit=32768
    if len(ids)+limit>model.config.max_position_embeddings:
        raise ValueError('native context budget')
    generator=torch.Generator(device='cuda').manual_seed(seed)
    eos=stop_ids(model.config.eos_token_id,tok.eos_token_id)
    data=torch.tensor([ids],device='cuda')
    cache=None
    keep_k,keep_p=TopKLogitsWarper(20),TopPLogitsWarper(.95)
    tokens=[]
    with torch.inference_mode():
        for chunk in data.split(1024,dim=1):
            out=model(input_ids=chunk,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
        seen=torch.zeros_like(out.logits[:,-1],dtype=torch.bool)
        for step in range(limit):
            logits=out.logits[:,-1].float()-1.5*seen
            logits=keep_p(data,keep_k(data,logits))
            nxt=torch.multinomial(logits.softmax(-1),1,generator=generator)
            token=nxt.item()
            tokens.append(token)
            if token in eos or step+1==limit:
                break
            seen[0,token]=True
            out=model(input_ids=nxt,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
    ended=tokens[-1] in eos
    decoded=tok.decode(tokens[:-1] if ended else tokens,skip_special_tokens=False)
    parts=decoded.split('</think>',1)
    return dict(id=public['id'],benchmark='mmlu_pro',arm='ordinary',model_manifest=MODEL,
                case_sha256=digest(public),public_sha256=digest(public),input_tokens=len(ids),
                input_ids_sha256=digest(ids),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                token_ids=tokens,raw_generation=tok.decode(tokens,skip_special_tokens=False),
                prediction=parts[1].lstrip() if len(parts)==2 else '',
                answer_channel='final' if len(parts)==2 else 'reasoning_incomplete',hook=None,
                history_condition=None,assistant_prefix=False,reasoning_enabled=True,
                stop='eos' if ended else 'length',elapsed_seconds=monotonic()-start,
                settings=dict(seed=seed,temperature=1.0,top_p=.95,top_k=20,presence_penalty=1.5,max_new_tokens=limit))
