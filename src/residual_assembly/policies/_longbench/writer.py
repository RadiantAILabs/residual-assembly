"""Compiled original search writer with host-source reads and an injected physical projection."""
from residual_assembly.backends.qwen35 import search, search_evidence
from residual_assembly.backends.qwen35.search_prompts import stage_prompt
from .windows import encode, prompt, request
from .support import canonical, need, sha, steps, tokenizer, label_ids

def execute(case,arm,project):
    view = case["views"][arm]
    sources = view["sources"]
    q = request(case["question"],case["options"])
    notes = dict(zip("AB",[s["text"] for s in sources],strict=True))
    packet = dict(id=case["document_sha256"],question=q,notes=notes)
    search.validate_packet(packet)
    ops = steps()
    class Port:
        def read(self,raw,actual_notes,mode,eligible,scorer,*,value_limit):
            need(actual_notes==notes and scorer is None and value_limit==1 and eligible in (["A","B"],["B"]),
                 "unexpected address port")
            j = int(eligible==["B"])
            need(mode==ops[j]["mode"] and raw==stage_prompt(q,ops[j]["question"],notes=notes),
                 "unexpected compiled address input")
            # Host dereference is explicit. The VM collects each complete original note.
            address = eligible[0]
            return dict(first_raw=address,raw_text=address+": loaded\n",addressed_by="host_source_order",
                        source_id=sources[j]["source_id"])
        def collect_evidence(self,native,p,parts):
            need(p==packet and [f["address"] for f,_ in parts]==["A","B"] and not any(s for _,s in parts),
                 "unexpected evidence operands")
            return search_evidence._collect(tokenizer(),p,parts)
        def write_evidence(self,native,question,instruction,evidence):
            texts = search_evidence._source_texts(evidence)
            need(question==q and instruction==ops[-2]["instruction"] and texts==list(notes.values()),
                 "writer did not receive original snippets")
            raw = prompt(question,texts,instruction)
            ids = encode(raw)
            need(sha(raw.encode())==view["prompt_sha256"] and sha(canonical(ids))==view["input_ids_sha256"]
                 and len(ids)==view["positions"], "writer transport differs from budget")
            label_ids(raw, ids)
            choice = project(raw)
            return dict(value=choice["value"],decision=choice,source_ids=[s["source_id"] for s in sources])
    port = Port()
    result = search._execute(ops,packet,port,evidence_ops=port)
    need(result["status"]=="returned" and result["value"] in ("","A","B","C","D")
         and [e["op"] for e in result["trace"]]==["read","read","collect","write","return"],"incomplete VM")
    return result
