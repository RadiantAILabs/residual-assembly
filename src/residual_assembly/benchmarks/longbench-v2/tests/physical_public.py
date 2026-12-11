"""Byte-level BF16 head witness independent of Torch, Transformers or a model call."""
import hashlib
import math
from pathlib import Path
import struct

LABELS={"<|endoftext|>":248044,"<|im_end|>":248046,"A":32,"B":33,"C":34,"D":35}
def need(test, why):
    if not test:
        raise ValueError(why)
def unpack(b):
    return [struct.unpack(">f",struct.pack(">I",n<<16))[0] for (n,) in struct.iter_unpack("<H",b)]
def hashbytes(b):
    return hashlib.sha256(b).hexdigest()

def check_heads(folder,head,physical):
    need({k:r["id"] for k,r in head["rows"].items()}==LABELS and
         head["revision"]==physical["model_revision"] and head["matrix_sha256"]==physical["trained_matrix_sha256"],
         "checkpoint row identity")
    data=(folder/"trained-answer-rows.bf16").read_bytes()
    trained={}
    for j,k in enumerate(sorted(LABELS)):
        w=data[5120*j:5120*(j+1)]
        need(hashbytes(w)==head["rows"][k]["sha256"],"trained BF16 answer row")
        trained[k]=unpack(w)
    need(len(data)==5120*len(LABELS),"training row count")
    chunk=(2560+248320)*2
    n=0
    with (folder/"observed-heads.bf16").open("rb") as f:
        for c in physical["terminal_pairs"]:
            for a in ("scoped","unscoped"):
                n+=1
                t=c["arms"][a]
                raw=f.read(chunk)
                need(t["pass_no"]==n and len(raw)==chunk and hashbytes(raw)==t["rows_sha256"],"retained physical head")
                h,v=unpack(raw[:5120]),unpack(raw[5120:])
                need(all(map(math.isfinite,h)) and all(map(math.isfinite,v)),"nonfinite BF16")
                full=max(range(len(v)),key=v.__getitem__)
                need(full==t["full_vocab_winner_id"] and v[full]==t["full_vocab_max"],"full-vocabulary readout")
                for k,token in LABELS.items():
                    pred=(t["scores"] if len(k)==1 else t["eos_scores"])[k]
                    prod=[x*y for x,y in zip(h,trained[k],strict=True)]
                    bound=math.ldexp(1.,max(-126,math.frexp(abs(pred))[1]-1)-8)+2560/(2**24-2560)*math.fsum(map(abs,prod))
                    need(pred==v[token] and abs(pred-math.fsum(prod))<=bound,"trained projection and observed score")
        need(n==12 and not f.read(1),"12 physical projections")
