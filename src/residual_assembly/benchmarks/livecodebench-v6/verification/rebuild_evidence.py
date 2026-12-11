"""Offline reconstruction on custodian machine. No submitted module is loaded."""
import gzip, hashlib, json, os, sys, tarfile
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from transformers import AutoTokenizer
import argparse
p=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(p))
from upstream.project import *
from upstream.render import render
from upstream.inverse_input import encode as inverse_encode
from residual_assembly.policies.livecode_edits import options,splice
from residual_assembly.policies.livecode_inverse import propose
from residual_assembly.policies.livecode_source import replay,layout,final_text
if not __debug__: raise ValueError("custody assertions must be enabled")
ap=argparse.ArgumentParser(description="Rebuild predictions from external original source custody; emit hashes only.")
for arg in ("archive","public-sources","checkpoint","pilot-root","confirmation-root","windows"):
 ap.add_argument("--"+arg,type=Path,required=True)
args=ap.parse_args()
a=args.archive.resolve()
legacy=args.public_sources
k=args.checkpoint
from replay import evaluate
from upstream.batch import batch
from residual_assembly.policies.livecode_trust import ARCHIVE_ROOT
tok=AutoTokenizer.from_pretrained(k,local_files_only=True,trust_remote_code=False)

h=lambda f:sha((a/f).read_bytes())
def read(f): return json.loads((a/f).read_bytes())
def signed(folder,key):
 s=read(folder+'/evidence/public-signature.json');assert s['public_key']==key
 body=s['body']; assert body['phase']=='public-signature'
 Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(bytes.fromhex(s['signature']),json.dumps(body,separators=(',',':'),sort_keys=True).encode())
 for name,pin in body['files'].items(): assert h(folder+'/'+name)==pin
 return body['files']
auth={f:signed(f,key) for f,key in [('coding_verified_menu','894f956a257a29fb75d4a5cca9557d5160793971c6ccfe29dc0dcdb384713094'),('coding_menu_transfer','1e02b00e25db7e1a36ec03b3139babb01dfe840312e1d6720bf4f0260cf8ab9e')]}
def keyed(rows): return {r['id']:r for r in rows}
def collect(folder, code, raw, method, suite, v):
 path='evidence/requests/'+v['wire_sha256']+'.json';sig=auth[folder]; assert path in sig
 rec=read(folder+'/'+path);assert rec['result']==v and rec['request_sha256']==v['request_sha256']
 assert rec.get('manifest',rec.get('public_manifest'))==sig['PUBLIC.sha256']
 return public_run(raw,code,method,suite,v,sig[path],sig['PUBLIC.sha256'])
inv=read('coding_inverse/public/screen/seal.json')
assert h('coding_inverse/public/screen/seal.json')=='f3b424f31456de80ab33e40088213caf2acdd08a708b67d1693aee4165d38801'
def inverse_public(uid,source,raw,method,suite):
 v=keyed(inv['rows'])[uid]['arms'][source]
 path='coding_inverse/public/screen/'+digest([inv['manifest'],uid,v['request_sha256']])+'.json'
 assert read(path)=={k:x for k,x in v.items() if k not in ['answer_sha256','code_sha256']}
 assert v['answer_sha256']==text_sha(raw) and v['code_sha256']==text_sha(extract(raw))
 return public_run(raw,extract(raw),method,suite,v,h(path),inv['manifest'])
def indexed(c,raw,s):
 return dict(answer=text_sha(raw),code=text_sha(c),run=s)
def source_public(uid,raw,r,fresh=False):
 if 'abi' not in r: return None
 suite=r['suite'] if fresh else r['examples'];method=r['abi']['fn_name']
 assert list(map(digest,suite))==r['example_sha256'] and digest(suite)==r['suite_sha256']
 c=extract(raw)
 if not fresh: assert r['arms']['middle']['code']==c
 else: assert keyed(read('coding_menu_transfer/protocol/sources.json')['rows'])[uid]['middle_code']==c
 run=None
 if c:
  if fresh:
   v=keyed(read('coding_menu_transfer/evidence/public-gate.json')['rows'])[uid]['full'];run=collect('coding_menu_transfer',c,raw,method,suite,v)
  else: run=inverse_public(uid,'middle',raw,method,suite)
 return dict(suite=digest(suite),abi=digest(method),examples=list(map(digest,suite)),middle=indexed(c,raw,run),
             history=None,alternates=[],inverse=None,menu=None)
menus=read('coding_verified_menu/protocol/menus.json')['0']; realjob,=read('coding_index/protocol/jobs.json'); par,=read('coding_index/evidence/parents.json')
tri=keyed(read('coding_syntax/public/triage/seal.json')['rows'])
def menu_data(uid,public,hist):
 s=realjob['suite'];fn=realjob['method'];c=realjob['code'];raw=realjob['raw'];trace=realjob['trace']
 assert uid==par['id']==menus['id'] and raw and extract(raw)==c
 assert tri[uid]['arms']['incumbent']==par['historical_public']
 mf=read('coding_syntax/public/triage/seal.json')['manifest']
 def prior(answer,v):
  assert v['answer_sha256']==text_sha(answer) and v['code_sha256']==text_sha(extract(answer))
  path='coding_syntax/public/triage/'+digest([mf,uid,v['request_sha256']])+'.json'
  assert read(path)=={k:x for k,x in v.items() if k not in ('answer_sha256','code_sha256')}
  return indexed(extract(answer),answer,public_run(answer,extract(answer),fn,s,v,h(path),mf))
 public['history']=prior(hist,par['historical_public'])
 loc=read('coding_syntax/public/location.json');assert loc==par['location'] and loc['result']['parser']['runtime_location']==trace
 tar=a/'operations-revised/receipts/code-public-repair/return.tar.gz'
 assert sha(tar.read_bytes())=='413df03acb0883933380cda2a4f59f9c7547c1cc281f1d855d47a5ac703b6140'
 with tarfile.open(tar) as t:
  for o in par['alternate_origins']:
   kind=o['writer']; req=o['request_sha256']; blob=t.extractfile('./requests/'+req+'.json').read()
   b=json.loads(blob);assert digest(b['receipt'])==b['sha256'] and digest(b['receipt']['request'])==req
   assert b['receipt']['request']['case']==uid and b['receipt']['value']['prediction']==raw and sha(blob)==o['receipt_sha256']
   public['alternates'].append(dict(kind=kind,request=req,receipt=sha(blob),source=prior(raw,tri[uid]['arms'][kind])))
 candidates=[]
 ds=options(c,**trace);g=read('coding_verified_menu/evidence/public-gate.json')['rows'][uid]
 for d,u,v in zip(ds,menus['candidates'],g['candidates'],strict=True):
  code=d['code'];answer=splice(raw,c,code,extract); assert u['code']==code and u['answer']==answer and d['offsets']==u['offsets'] and d['label']==u['label']==str(v['label'])
  full=collect('coding_verified_menu',code,answer,fn,s,v['full'])
  for i,w in enumerate(v['witnesses']):
   assert w['example_sha256']==digest(s[i]) and w['index']==i
   if i>=full['reached']:
    single=read('coding_verified_menu/evidence/requests/'+w['wire_sha256']+'.json')['result']
    assert single['status']==w['status'];collect('coding_verified_menu',code,answer,fn,[s[i]],single)
   else: assert w['request_sha256']==full['request'] and w['wire_sha256']==full['wire'] and w['status']==('pass' if i<full['passed'] else full['status'])
  candidates.append(dict(offsets=d['offsets'],**indexed(code,answer,full)))
 reads={}
 for arm in ('targeted','generic'):
  path=f'coding_index/draws/0/{arm}.json';d=read(path);key=d['key']
  assert h(path)==menus['scores'][arm]['receipt_sha256'] and d['constrained_logits']==menus['scores'][arm]['logits']
  assert text_sha(d['prompt'])==key['prompt_sha256'] and digest(tok.encode(d['prompt'],add_special_tokens=False))==key['input_ids_sha256']
  data,_=json.JSONDecoder().raw_decode(d['prompt'].split('<|im_start|>user\n',1)[1])
  assert data['program']==c and data['choices']=={v['label']:v['statement'] for v in ds} and data['location']==trace and data['public_input']==s[0]['input'] and data['expected']==s[0]['output']
  reads[arm]=vector(d['constrained_logits'],key['label_token_ids'],key['input_ids_sha256'],key['input_tokens'],digest(key),h(path))
 public['menu']=dict(origin=text_sha(raw),base=text_sha(c),line=trace['line'],statement=text_sha(trace['statement']),location=h('coding_syntax/public/location.json'),arity=len(ds[0]['offsets']),candidates=candidates,reads=reads)
def inverse_data(r,public,raw):
 c=extract(raw);result=propose(c) if c and public['middle']['run']['status']=='mismatch' else None
 assert bool(result)==('proposal' in r)
 if not result: return
 uid=r['id'];code=result['code'];answer='```python\n'+code+'\n```'
 plan=keyed(read('coding_inverse/cases/inputs.json'))[uid]; ds=inverse_encode(tok,r);assert all(plan[k]==v for k,v in ds.items())
 rec=keyed(read('coding_inverse/sealed/reads.json')['rows'])[uid];assert rec['plan']==digest(plan) and text_sha(code)==plan['inverse'] and plan['source']==text_sha(c)
 reads={arm:vector(v['logits'],plan['choices'],digest(ds['ids']),len(ds['ids']),digest(plan),h('coding_inverse/sealed/reads.json')) for arm,v in rec['arms'].items()}
 public['inverse']=dict(base=text_sha(c),producer=result['producer_lines'],consumer=result['consumer_lines'],
   candidate=indexed(code,answer,inverse_public(uid,'inverse',answer,r['abi']['fn_name'],r['examples'])),reads=reads)
def archive_rec(entry,kind):
 recorded=entry[kind+'_receipt']
 marker='/study/benchmarks/' if entry['cohort']=='original30' else '/study/live/'
 suffix=Path(recorded.split(marker,1)[1])
 assert not suffix.is_absolute() and '..' not in suffix.parts
 root=args.pilot_root if entry['cohort']=='original30' else args.confirmation_root
 path=root/suffix
 blob=path.read_bytes();pin=sha(blob);assert pin==entry[kind+'_receipt_sha256']
 r,=(x for x in map(json.loads,gzip.decompress(blob).splitlines()) if x['index']==entry['index'] and x['id']==entry['id'])
 if kind=='native': return r.get('ordinary',r),pin
 return (r if entry['member']=='row' else r[entry['member']]),pin
def env(path):
 d=read(path);b=d['receipt'];assert digest(b)==d['sha256'] and b['request']==read(Path(path).with_suffix('.attempt'))
 return b['value'],h(path)
win={w['prompt']:w for w in map(json.loads,args.windows.read_text().splitlines())}
def evidence(row,n,nref,hist,href,fresh):
 prompt=row['prompt'];uid=row['id'];prefix=n['token_ids'][:30720];text=tok.decode(prefix,skip_special_tokens=False);audit,draft=replay(n['token_ids'],tok)
 markers=[text.count(s) for s in ('</think>','<|im_end|>','<|endoftext|>')]
 trace=n['token_ids'];eos={248044,248046}; assert not eos.intersection(trace[:-1]) and (trace[-1] in eos or len(trace)==32768)
 content=tok.decode(trace[:-1] if trace[-1] in eos else trace,skip_special_tokens=False); assert final_text(content,True)[0]==n['prediction']
 native_input=digest(tok.encode(render(tok,row,'posttrained')[0],add_special_tokens=False))
 assert native_input==n['input_ids_sha256'];ph=text_sha(prompt)
 hobj=None
 if draft is not None:
  l=layout(tok,prompt,draft);ht=hist['token_ids']; assert hist['fires']==1 and hist['prefix_cost']==3 and hist['ranges']==l.ranges and hist['input_tokens']==len(l.ids)
  assert hist['prediction']=='```python\n'+tok.decode(ht,skip_special_tokens=True)
  hobj=dict(answer=text_sha(hist['prediction']),receipt=href,input=digest(l.ids),trace=digest(ht),tokens=len(ht),last=ht[-1],cap=2045,block=27,factor=4,fires=1)
 e=dict(version=1,model=n['model_manifest'],protocol='enrolled' if fresh else 'screened',prompt=ph,format=format_features(prompt,uid.split('/')[1]),
  native=dict(answer=text_sha(n['prediction']),input=native_input,receipt=nref,trace=digest(trace),tokens=len(trace),last=trace[-1],prefix=audit['prefix_sha256'],prefix_tokens=len(prefix),markers=markers),
  history=hobj,window=win.get(ph),public=None)
 f=e['format'];opened=draft is not None and (fresh or f['samples'] and (not f['nonnumeric'] or f['structures']))
 assert bool(opened)==(e['window'] is not None)
 parents={text_sha(n['prediction']):n['prediction']}
 if hobj: parents[hobj['answer']]=hist['prediction']
 if opened:
  folder=(a/'coding_middle_recovery/returns/GPU'/f"fresh-{n['index']:02d}" if fresh else folders[uid]);raw=env(folder/'middle.json')[0]['prediction']
  for arm in ('control','middle'):
   value=env(folder/(arm+'.json'))[0]['prediction']
   parents[text_sha(value)]=value
 else: raw=hist['prediction'] if hobj else n['prediction']
 return e,raw,parents
folders={read(path/'middle.attempt')['id']:path for path in (a/'coding_middle/returns/archival').glob('archival-*')}
native_rows=keyed([*map(json.loads,gzip.decompress((legacy/'pilot-public.jsonl.gz').read_bytes()).splitlines()),*map(json.loads,(legacy/'worker/public.jsonl').read_bytes().splitlines())])
ri=keyed(read('coding_inverse/cases/screen.json')['rows']);out=[]; material=[]
records={r['row']['evidence']['prompt']:r for r in map(json.loads,(p/'fixtures/archive.jsonl').read_bytes().splitlines())}
checks={r['prompt']:r for r in json.loads((p/'verification/expected.json').read_bytes())}
def emit(e,parents):
 original=records[e['prompt']]['row']
 assert e==original['evidence']
 call=dict(row=dict(original,blobs=parents,mode='literal'))
 value,_=evaluate(call)
 assert text_sha(value)==checks[e['prompt']]['output']
 out.append(e)
assert h('coding/study/bindings.json')=='f02e0a4da76702bc430c0e35719d9feb616293e3399e63527e9b96db06c8082e'
for b in read('coding/study/bindings.json'):
 uid=b['id']; row=native_rows[uid]; n,nref=archive_rec(b,'native');ht,href=archive_rec(b,'prior')
 e,raw,parents=evidence(row,n,nref,ht,href,False);r=ri[uid];assert text_sha(raw)==r['arms']['middle']['answer_sha256']
 u=e['public']=source_public(uid,raw,r)
 if u:
  inverse_data(r,u,raw)
  diag=keyed(read('coding_public_repair/diagnostic/public.json')['rows']).get(uid)
  if not extract(raw) and diag:
   hist=ht['prediction'];code=extract(hist)
   req=digest(dict(code=code,fn_name=r['abi']['fn_name'],examples=r['examples']))
   assert req==diag['request_sha256'] and digest(r['examples'][diag['example_index']])==diag['publisher_example_sha256']
   u['diagnostic']=dict(answer=text_sha(hist),code=text_sha(code),suite=u['suite'],abi=u['abi'],request=req,
    receipt=h('coding_public_repair/diagnostic/public.json'),exception=diag['exception'],index=diag['example_index'],
    example=diag['publisher_example_sha256'])
  if not extract(raw) and diag and diag['exception'] in ('SyntaxError','IndentationError','TabError'):
   assert par['id']==uid and par['historical_public']['request_sha256']==diag['request_sha256']
   menu_data(uid,u,ht['prediction'])
   parents[text_sha(realjob['raw'])]=realjob['raw']
 emit(e,parents)
for i,(row,r) in enumerate(zip(read('coding_middle/gpu/primary.json'),read('coding_menu_transfer/protocol/public-cases.json'),strict=True)):
 uid=row['id'];folder=f'fresh-{i:02d}';n,nref=env('coding_middle/returns/fresh/'+folder+'/native.json')
 hf=Path('coding_middle_recovery/returns/GPU')/folder/'historical.json'
 ht,href=env(hf) if (a/hf).exists() else (n,nref)
 e,raw,parents=evidence(row,n,nref,ht,href,True);e['public']=source_public(uid,raw,r,True)
 if e['public']['middle']['run'] and e['public']['middle']['run']['status']=='mismatch': assert propose(extract(raw)) is None
 emit(e,parents)
assert len(out)==58 and batch(out)[0]==ARCHIVE_ROOT
print('58 authenticated projections and 58 complete literal UTF-8 submissions reproduced.')
