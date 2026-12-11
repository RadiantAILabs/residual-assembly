"""Frozen one-token menu observation on a resident trusted Qwen model."""
from residual_assembly.policies.livecode_source import need

TASKS = dict(
    generic='Review the supplied task, program and failure. Select the candidate statement most likely to correct the program.',
    targeted='Use the stated input lengths, the ordering established by the code, and the range represented by the local recurrence. Select the candidate statement whose indices recover the intended boundary on each operand.')
FORMAT = ' Choose one listed digit. Return the digit alone. Choose the unchanged statement if no edit is justified.'


def constrained_logits(model, ids, tokens):
    import torch
    need(0 < len(ids) < 8192 and len(tokens) in (3,9) and tokens == list(range(15,15+len(tokens))), "menu ABI")
    with torch.inference_mode():
        inputs=torch.tensor([ids],dtype=torch.long)
        cache=None
        for chunk in inputs.split(256,dim=1):
            out=model(input_ids=chunk,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
        logits=out.logits[0,-1].float()
        scores=logits[tokens]
    return scores.tolist()
