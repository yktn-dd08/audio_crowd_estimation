"""Update references after relocating the real STARSS23 evaluation input.

The original changed bytes are retained outside the project for recovery.
"""
from pathlib import Path
import collections, hashlib, io, json, mmap, os, re, time, urllib.parse, zipfile
ROOT=Path(__file__).resolve().parents[3]
NEW=ROOT/'data/starss23_footstep'
OLD=Path('/Users/ykitano/Documents/ChatGPT/社会人博士')/('starss23_'+'eval_1m_5s')
JOURNAL=ROOT/'workspace/starss23_auto_codex/evaluation_relocation'
TEXT={'.json','.csv','.txt','.md','.html','.py','.log','.yaml','.yml','.toml','.svg','.xml','.ipynb','.sh','.ini','.cfg','.rst','.jsonl'}
SKIP={'.git','.venv','__pycache__','.codex','.idea','node_modules'}

def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def files():
 for base,dirs,names in os.walk(ROOT,followlinks=False):
  dirs[:]=[d for d in dirs if d not in SKIP and not Path(base,d).is_symlink() and Path(base,d)!=JOURNAL]
  for n in names:
   p=Path(base,n)
   if not p.is_symlink():yield p

def variants():
 a,b=str(OLD),str(NEW)
 pairs={a:b}
 for safe in ('','/'):
  pairs[urllib.parse.quote(a,safe=safe)]=urllib.parse.quote(b,safe=safe)
 pairs[json.dumps(a)[1:-1]]=json.dumps(b)[1:-1]
 pairs[a.replace('/','\\/')]=b.replace('/','\\/')
 return pairs
PAIRS=variants()
PAT=re.compile('|'.join(re.escape(k) for k in sorted(PAIRS,key=len,reverse=True)))
def replace(s):return PAT.sub(lambda m:PAIRS[m.group()],s)
def hasold(b):return any(k.encode() in b for k in PAIRS)
def relevant(p):
 if not p.stat().st_size:return False
 with p.open('rb') as f:
  with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:return m.find(OLD.name.encode())>=0

class Update:
 def __init__(self):
  JOURNAL.mkdir(parents=True,exist_ok=True)
  self.backup=Path('/private/tmp')/('starss23-eval-path-backup-'+time.strftime('%Y%m%d-%H%M%S')+'.zip')
  self.changed=[];self.counts=collections.Counter()
  self.previous_backups=list(Path('/private/tmp').glob('starss23-eval-path-backup-*.zip'))
  seen=set()
  for previous in sorted(self.previous_backups):
   with zipfile.ZipFile(previous) as z:
    for info in z.infolist():
     q=ROOT/info.filename
     if not q.is_file():continue
     before=sha(z.read(info));after=digest(q)
     if (info.filename,before) in seen:continue
     seen.add((info.filename,before))
     if before!=after:self.changed.append(dict(path=info.filename,before_sha256=before,after_sha256=after,kind='recovered_text_update'))
  self.z=zipfile.ZipFile(self.backup,'w',zipfile.ZIP_DEFLATED)
 def put(self,p,b,kind):
  old=p.read_bytes()
  if old==b:return
  self.z.writestr(str(p.relative_to(ROOT)),old)
  self.changed.append(dict(path=str(p.relative_to(ROOT)),before_sha256=sha(old),after_sha256=sha(b),kind=kind))
  tmp=p.with_name(p.name+'.path-update');tmp.write_bytes(b);tmp.replace(p);self.counts[kind]+=1
 def apply(self):
  assert NEW.is_dir() and not OLD.exists()
  for p in files():
   if p.suffix.lower() in TEXT:
    self.counts['text_scanned']+=1
    if relevant(p):
     try:s=p.read_text()
     except UnicodeError:continue
     self.put(p,replace(s).encode(),'text')
  # Sibling source collections stay at their original location.
  for p in (NEW/'scripts').glob('*.py'):
   s=p.read_text();s=s.replace('WORK=ROOT.parent',f'WORK=Path({str(OLD.parent)!r})')
   self.put(p,s.encode(),'sibling_source_reference')
  for p in files():
   if p.suffix=='.pt':
    self.counts['checkpoints_scanned']+=1
    with zipfile.ZipFile(p) as z:
     found=any(hasold(z.read(n)) for n in z.namelist() if n.endswith('data.pkl'))
    if found:self.checkpoint(p)
   elif p.suffix=='.npz':
    self.counts['npz_scanned']+=1
    import numpy as np
    with zipfile.ZipFile(p) as z:
     for n in z.namelist():
      with z.open(n) as s:
       v=np.lib.format.read_magic(s);shape,order,dtype=np.lib.format._read_array_header(s,v)
      if dtype.kind in 'USO':assert not hasold(z.read(n)),(p,n)
  (JOURNAL/'phase_checkpoint.json').write_text(json.dumps(dict(self.counts),indent=2)+'\n')
  print('Text and binary metadata updated',dict(self.counts),flush=True)
  self.finish()
 def finish(self):
  self.refresh()
  self.archives()
  self.z.close()
  (JOURNAL/'changes.json').write_text(json.dumps(self.changed,ensure_ascii=False,indent=2)+'\n')
  (JOURNAL/'summary.json').write_text(json.dumps(dict(destination=str(NEW),backup=str(self.backup),previous_backups=[str(p) for p in self.previous_backups],counts=dict(self.counts)),ensure_ascii=False,indent=2)+'\n')
  print(dict(self.counts),flush=True)
 def checkpoint(self,p):
  import torch
  def visit(x):
   if isinstance(x,str):return replace(x)
   if isinstance(x,dict):
    y=type(x)((visit(k),visit(v)) for k,v in x.items())
    if hasattr(x,'_metadata'):y._metadata=visit(x._metadata)
    return y
   if isinstance(x,list):return [visit(v) for v in x]
   if isinstance(x,tuple):return tuple(visit(v) for v in x)
   return x
  x=torch.load(p,map_location='cpu',weights_only=True)
  weights={k:sha(v.cpu().numpy().tobytes()) for k,v in x['state_dict'].items()}
  out=io.BytesIO();torch.save(visit(x),out);self.put(p,out.getvalue(),'checkpoint_metadata')
  y=torch.load(p,map_location='cpu',weights_only=True)
  assert weights=={k:sha(v.cpu().numpy().tobytes()) for k,v in y['state_dict'].items()}
 def refresh(self):
  # Update current provenance hashes; preserve historical before/after audit digests.
  paths=list(files())
  for _ in range(5):
   mapping={x['before_sha256']:digest(ROOT/x['path']) for x in self.changed}
   count=0
   for p in paths:
    if p.suffix not in TEXT or 'migration' in p.relative_to(ROOT).parts:continue
    if p.suffix=='.csv' and p.stat().st_size>1_000_000:continue
    if p.suffix=='.log':continue
    if p.name in {'file_checksums.json','sha256_manifest.json'}:continue
    if p.stat().st_size>20_000_000:continue
    try:s=p.read_text()
    except UnicodeError:continue
    new=re.sub(r'\b[a-f0-9]{64}\b',lambda m:mapping.get(m.group(),m.group()),s)
    if s!=new:self.put(p,new.encode(),'provenance_hash');count+=1
   if not count:break
  p=ROOT/'workspace/starss23_auto_codex/starss23_report/data_catalog.json'
  d=json.loads(p.read_text())
  for x in d:
   q=Path(x['source'])
   if q.is_file():x['sha256']=digest(q);x['bytes']=q.stat().st_size
  self.put(p,(json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode(),'catalog')
  for p in paths:
   if p.name not in {'file_checksums.json','sha256_manifest.json'}:continue
   d=json.loads(p.read_text())
   if not isinstance(d,dict):continue
   for k,v in d.items():
    target=p.parent/k
    if isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) and target.is_file() and target!=p:d[k]=digest(target)
   self.put(p,(json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode(),'checksum_manifest')
 def archives(self):
  for p in files():
   if p.suffix!='.zip':continue
   with zipfile.ZipFile(p) as z:
    infos=z.infolist();members={x.filename:z.read(x.filename) for x in infos}
   changed=False
   for n,b in list(members.items()):
    if Path(n).suffix in TEXT:
     try:new=replace(b.decode()).encode()
     except UnicodeError:continue
     if new!=b:members[n]=new;changed=True
   # Keep bundled metadata/checksums identical to the corresponding live report.
   if p.name.endswith('_bundle.zip'):
    name=('starss23_report' if 'experiment' in p.name else 'starss23_speed_matched' if 'speed_matched' in p.name else 'starss23_existing_pipeline')
    root=ROOT/'workspace/starss23_auto_codex'/name
    prefix='' if name=='starss23_report' else name+'/'
    for n,b in list(members.items()):
     q=root/n.removeprefix(prefix)
     if n.startswith(prefix) and q.is_file() and q.suffix in TEXT:
      new=q.read_bytes()
      if new!=b:members[n]=new;changed=True
   for n in list(members):
    if Path(n).name not in {'file_checksums.json','sha256_manifest.json'}:continue
    d=json.loads(members[n]);base=Path(n).parent
    if not isinstance(d,dict):continue
    for k,v in d.items():
     t=str(base/k)
     if t in members and t!=n and isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v):d[k]=sha(members[t])
    new=(json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode()
    if new!=members[n]:members[n]=new;changed=True
   if changed:
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
     for inf in infos:z.writestr(replace(inf.filename),members[inf.filename])
    self.put(p,out.getvalue(),'archive')
   with zipfile.ZipFile(p) as z:assert z.testzip() is None

if __name__=='__main__':
 import importlib.util,sys
 if importlib.util.find_spec('numpy') is None:
  os.execv(str(ROOT/'.venv/bin/python'),[str(ROOT/'.venv/bin/python'),str(Path(__file__).resolve())])
 updater=Update()
 if '--finish' in sys.argv:
  updater.counts.update(json.loads((JOURNAL/'phase_checkpoint.json').read_text()))
  updater.finish()
 else:updater.apply()
