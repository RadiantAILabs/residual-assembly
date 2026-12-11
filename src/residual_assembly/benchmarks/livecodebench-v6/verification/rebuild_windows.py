import json, hashlib, gzip, sys, os
from pathlib import Path
import argparse
PKG=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PKG))
from residual_assembly.policies.livecode_source import candidate_layouts, digest, CUT, WIDTH, need, encode, CUE
from upstream.render import render
from transformers import AutoTokenizer
ap=argparse.ArgumentParser(description="Reconstruct every legal writer input without loading model weights.")
for arg in ("archive","checkpoint","output"):
 ap.add_argument("--"+arg,type=Path,required=True)
args=ap.parse_args()
a=args.archive.resolve()
m=a/"coding_middle"
k=args.checkpoint
h=lambda x:hashlib.sha256(x).hexdigest()
assert h((m/'gpu/release/posttrained-files.sha256').read_bytes()) == 'a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd'
for line in (m/'gpu/release/posttrained-files.sha256').read_text().splitlines():
 pin,name=line.split()
 if not name.startswith('model.safetensors-'): assert h((k/name).read_bytes())==pin
tok=AutoTokenizer.from_pretrained(k,local_files_only=True,trust_remote_code=False)
def obj(p): return json.loads(p.read_bytes())
def env(p):
 e=obj(p); b=e['receipt']; assert digest(b)==e['sha256'] and b['request']==obj(p.with_suffix('.attempt'))
 return b['request'],b['value']
arch=json.loads(gzip.decompress((m/'gpu/archival.json.gz').read_bytes()))
jobs=[(p['row'],p['prefix'],m/'returns/archival'/f'archival-{i:02d}') for i,p in enumerate(arch)]
for i,row in enumerate(obj(m/'gpu/primary.json')):
 folder=m/'returns/fresh'/f'fresh-{i:02d}'
 r,n=env(folder/'native.json'); folder=a/'coding_middle_recovery/returns/GPU'/folder.name
 if folder.exists(): jobs.append((row,n['token_ids'][:CUT],folder))
out=args.output
if not __debug__: raise ValueError('custody assertions must be enabled')
with out.open('x') as f:
 for row,prefix,folder in jobs:
  q,v=env(folder/'rank.json'); prompt=encode(tok,render(tok,row,'posttrained')[0])
  base,pos,starts=candidate_layouts(tok,row['prompt'],prefix)
  assert starts==v['starts'] and q['addresses']==digest(starts) and v['rank_input_sha256']==digest(prompt+prefix+encode(tok,CUE))
  opts={}
  for s in starts:
   ids=base.ids.copy(); ids[pos:pos+WIDTH]=prefix[s:s+WIDTH]; opts[s]=digest(ids)
  prefix_hash=h(json.dumps(prefix).encode()); assert q['prefix_sha256']==prefix_hash
  record=dict(prompt=h(row['prompt'].encode()),prefix=prefix_hash,control_input=digest(base.ids),slot=pos,
    starts=starts,inputs=list(opts.values()),masses=v['masses'],rank_request=digest(q),rank_return=h((folder/'rank.json').read_bytes()),
    rank_input=v['rank_input_sha256'],native_input=v['origin_input_sha256'],prompt_tokens=v['prompt_tokens'],
    block=v['block'],query_reads=v['query_reads'],cue=v['cue_ids'],writers=[])
  for arm in ('control','middle'):
   rq,w=env(folder/(arm+'.json')); trace=w['token_ids']; assert rq['rank_sha256']==digest(v) and rq['model']==q['model'] and rq['public_sha256']==q['public_sha256'] and rq['prefix_sha256']==prefix_hash and rq['origin']==q['origin']
   assert rq['input_ids_sha256']==w['input_ids_sha256'] and w['prediction']=='```python\n'+tok.decode(trace,skip_special_tokens=True)
   assert rq['ranges']==base.ranges and rq['input_tokens']==len(base.ids) and rq['standalone_draft_tokens']==base.draft_count
   assert w['input_ids_sha256'] in [record['control_input'],*opts.values()] and w['fires']==1
   record['writers'].append(dict(request=digest(rq),receipt=h((folder/(arm+'.json')).read_bytes()),input=w['input_ids_sha256'],
       answer=h(w['prediction'].encode()),trace=digest(trace),tokens=len(trace),last=trace[-1],cap=rq['cap'],ranges=rq['ranges'],
       input_tokens=w['input_tokens'],standalone=base.draft_count,block=rq['first_write_block'],factor=rq['multiplier'],fires=w['fires']))
  f.write(json.dumps(record,separators=(',',':'))+'\n');f.flush();print(len(starts),flush=True)
