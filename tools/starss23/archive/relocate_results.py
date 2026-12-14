"""Move STARSS23 results and update operational references without changing data.

The original bytes of changed metadata are kept in a temporary rollback archive.
Directories are renamed on the same filesystem; immutable payloads retain inodes.
"""
from __future__ import annotations
import argparse,collections,hashlib,io,json,os,re,shutil,time,urllib.parse,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'workspace'/'starss23_auto_codex'
NAMES=['starss23','starss23_comparison','starss23_improved','starss23_distribution_match','starss23_gaussian_noise','starss23_speed_matched','starss23_existing_pipeline','starss23_report']
TEXT={'.json','.csv','.txt','.md','.html','.py','.log','.yaml','.yml','.toml','.svg','.xml','.prj','.cpg'}


def sha(data):return hashlib.sha256(data).hexdigest()
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
 return h.hexdigest()
def write_json(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


class Migration:
 def __init__(self):
  plan=DEST/'migration'/'plan.json'
  if plan.exists():self.plan=json.loads(plan.read_text())
  else:
   entries=[]
   for name in NAMES:
    p=ROOT/'workspace'/name
    if p.exists():entries.append(dict(source_parts=['workspace',name],destination_parts=[name],kind='directory'))
   for p in sorted((ROOT/'output'/'pdf').glob('*starss23*')):
    if p.is_file():entries.append(dict(source_parts=list(p.relative_to(ROOT).parts),destination_parts=['reports','pdf',p.name],kind='file'))
   for name in ['starss23','starss23_speed_matched','starss23_existing_pipeline']:
    p=ROOT/'tmp'/'pdfs'/name
    if p.exists():entries.append(dict(source_parts=list(p.relative_to(ROOT).parts),destination_parts=['qa','pdf',name],kind='directory'))
   for p in sorted(Path('/private/tmp').glob('starss23*.log')):
    entries.append(dict(source_parts=list(p.parts),destination_parts=['logs',p.name],kind='file'))
   self.plan=dict(created_local=time.strftime('%Y-%m-%dT%H:%M:%S'),entries=entries)
  self.mapping={}
  for e in self.plan['entries']:
   src=Path(*e['source_parts']);src=src if src.is_absolute() else ROOT/src;dst=DEST.joinpath(*e['destination_parts'])
   self.mapping[str(src)]=str(dst)
   if str(src).startswith(str(ROOT)+os.sep):self.mapping[str(src.relative_to(ROOT))]=str(dst.relative_to(ROOT))
   if str(src).startswith('/private/tmp/'):self.mapping[str(src).replace('/private/tmp/','/tmp/',1)]=str(dst)
  variants=dict(self.mapping)
  for old,new in self.mapping.items():
   variants[urllib.parse.quote(old,safe='')]=urllib.parse.quote(new,safe='')
   variants[old.replace('/','\\/')]=new.replace('/','\\/')
  self.mapping=variants
  self.pattern=re.compile('(?:'+'|'.join(re.escape(p) for p in sorted(variants,key=len,reverse=True))+r')(?![A-Za-z0-9_-])')
  self.counts=collections.Counter();self.changed=[]
  prior=DEST/'migration'/'changed_files.json'
  self.prior_changes=json.loads(prior.read_text()) if prior.exists() else []
  backupdir=Path(self.plan.get('rollback_directory','/private/tmp/codex-starss23-relocation-'+time.strftime('%Y%m%d-%H%M%S')))
  self.plan['rollback_directory']=str(backupdir);backupdir.mkdir(exist_ok=True)
  self.backup=backupdir/'changed_files.zip'
  self._backup_handle=None
  self._backed=set()
  if self.backup.exists():
   with zipfile.ZipFile(self.backup) as z:self._backed=set(z.namelist())
 def replace(self,s):return self.pattern.sub(lambda m:self.mapping[m.group()],s)
 def backup_bytes(self,p,data):
  name=sha(str(p).encode())
  if name in self._backed:return
  if self._backup_handle is None:self._backup_handle=zipfile.ZipFile(self.backup,'a',zipfile.ZIP_DEFLATED,compresslevel=3)
  self._backup_handle.writestr(name,data);self._backed.add(name)
 def close(self):
  if self._backup_handle is not None:self._backup_handle.close()
 def update(self,p,data,kind='text'):
  old=p.read_bytes()
  if data==old:return False
  self.backup_bytes(p,old);tmp=p.with_name(p.name+'.relocating');tmp.write_bytes(data);tmp.replace(p)
  self.changed.append(dict(path=str(p.relative_to(ROOT)),before_sha256=sha(old),after_sha256=sha(data),kind=kind))
  self.counts[kind]+=1;return True
 def iter_files(self):
  for directory,subdirs,files in os.walk(DEST,followlinks=False):
   subdirs[:]=[d for d in subdirs if d!='__pycache__' and not Path(directory,d).is_symlink()]
   for name in files:
    p=Path(directory,name)
    if not p.is_symlink() and 'migration' not in p.relative_to(DEST).parts:yield p
 def apply(self):
  if (DEST/'migration'/'apply_summary.json').exists():
   raise RuntimeError('Relocation already applied; use --stage verify or --stage finalize instead')
  (DEST/'migration').mkdir(parents=True,exist_ok=True)
  write_json(DEST/'migration'/'plan.json',self.plan)
  inventory=[];metric_hashes={}
  # Snapshot immutable payload identities before moving, including symlink objects.
  for e in self.plan['entries']:
   src=Path(*e['source_parts']);src=src if src.is_absolute() else ROOT/src;dst=DEST.joinpath(*e['destination_parts'])
   if not src.exists():
    if dst.exists():continue
    raise FileNotFoundError(src)
   if dst.exists():raise FileExistsError(dst)
   if src.is_dir():
    for base,dirs,files in os.walk(src,followlinks=False):
     for name in files:
      p=Path(base,name)
      if p.is_symlink():continue
      st=p.stat();q=dst/p.relative_to(src)
      if p.suffix in {'.wav','.npz','.npy','.png','.jpg','.svg','.shp','.shx','.dbf','.prj','.cpg'}:inventory.append(dict(path=str(q.relative_to(DEST)),inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns))
      if p.name in {'comparison.csv','predictions.csv','predictions_per_seed.csv','all_epoch_histories.csv'}:metric_hashes[str(q.relative_to(DEST))]=digest(p)
   dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(src),str(dst));self.counts['moved_'+e['kind']]+=1
  write_json(DEST/'migration'/'payload_inventory.json',inventory);write_json(DEST/'migration'/'numeric_result_checksums.json',metric_hashes)
  for base,dirs,files in os.walk(DEST,followlinks=False):
   for name in dirs+files:
    p=Path(base,name)
    if p.is_symlink():
     target=os.readlink(p);updated=self.replace(target)
     if updated!=target:
      p.unlink();p.symlink_to(os.path.relpath(updated,p.parent),target_is_directory=Path(updated).is_dir());self.counts['symlinks']+=1
  for p in self.iter_files():
   if p.suffix.lower() in TEXT:
    data=p.read_bytes()
    try:s=data.decode('utf-8')
    except UnicodeDecodeError:continue
    new=self.replace(s)
    if new!=s:self.update(p,new.encode('utf-8'))
  # Update repository source defaults/configs, retaining their locations and imports.
  for folder in ['analysis','tools','template','simulation','preprocess','common','model']:
   for base,dirs,files in os.walk(ROOT/folder):
    dirs[:]=[d for d in dirs if d not in {'__pycache__','.git'}]
    for name in files:
     p=Path(base,name)
     if p==Path(__file__).resolve() or p.suffix.lower() not in TEXT:continue
     try:s=p.read_text()
     except UnicodeDecodeError:continue
     new=self.replace(s)
     if new!=s:self.update(p,new.encode())
  self.torch_metadata();self.numpy_metadata()
  write_json(DEST/'migration'/'changed_files.json',self.changed);write_json(DEST/'migration'/'apply_summary.json',dict(self.counts))
  print('Moved and rewrote',dict(self.counts),flush=True)
 def torch_metadata(self):
  import torch
  def visit(x):
   if isinstance(x,str):return self.replace(x)
   if isinstance(x,dict):
    result=type(x)((visit(k),visit(v)) for k,v in x.items())
    if hasattr(x,'_metadata'):result._metadata=visit(x._metadata)
    return result
   if isinstance(x,list):return [visit(v) for v in x]
   if isinstance(x,tuple):return tuple(visit(v) for v in x)
   return x
  verified=[]
  for p in self.iter_files():
   if p.suffix!='.pt':continue
   with zipfile.ZipFile(p) as z:
    pickles=[n for n in z.namelist() if n.endswith('data.pkl')]
    blob=b''.join(z.read(n) for n in pickles)
   if not self.pattern.search(blob.decode('latin1')):continue
   before=torch.load(p,map_location='cpu',weights_only=True);after=visit(before)
   before_weights={k:sha(v.detach().cpu().numpy().tobytes()) for k,v in before['state_dict'].items()}
   buffer=io.BytesIO();torch.save(after,buffer);self.update(p,buffer.getvalue(),'torch_metadata')
   check=torch.load(p,map_location='cpu',weights_only=True)
   assert before_weights=={k:sha(v.detach().cpu().numpy().tobytes()) for k,v in check['state_dict'].items()}
   verified.append(dict(path=str(p.relative_to(DEST)),state_dict_sha256=before_weights))
  write_json(DEST/'migration'/'updated_checkpoint_tensor_verification.json',verified)
 def numpy_metadata(self):
  import numpy as np
  checked=0
  for p in self.iter_files():
   if p.suffix!='.npz':continue
   with zipfile.ZipFile(p) as z:
    for name in z.namelist():
     with z.open(name) as stream:
      ver=np.lib.format.read_magic(stream);shape,order,dtype=np.lib.format._read_array_header(stream,ver)
     if dtype.kind in 'US':
      arr=np.load(io.BytesIO(z.read(name)),allow_pickle=False)
      assert not any(self.pattern.search(str(s)) for s in arr.ravel()),(p,name)
   checked+=1
  self.counts['npz_checked']=checked
 def refresh_hash_references(self):
  # Refresh only digests of files whose bytes changed during relocation.
  # Original data/audio hashes remain unchanged; before/after digests stay in the journal.
  for iteration in range(6):
   candidates=collections.defaultdict(set)
   for item in self.prior_changes+self.changed:
    p=ROOT/item['path']
    if p.is_file():candidates[item['before_sha256']].add(digest(p))
   replacements={old:next(iter(values)) for old,values in candidates.items() if len(values)==1 and old not in values}
   if not replacements:break
   pattern=re.compile(r'\b[0-9a-f]{64}\b')
   count=0
   for p in self.iter_files():
    if p.suffix.lower() not in TEXT:continue
    try:text=p.read_text()
    except UnicodeDecodeError:continue
    new=pattern.sub(lambda m:replacements.get(m.group(),m.group()),text)
    if new!=text:count+=int(self.update(p,new.encode(),'digest_reference'))
   print('Checksum reference pass',iteration+1,'updated',count,flush=True)
   if not count:break
  # The consolidated report catalog also stores the lengths of its source tables.
  p=DEST/'starss23_report'/'data_catalog.json'
  if p.exists():
   items=json.loads(p.read_text())
   for item in items:
    source=Path(item['source'])
    if source.is_file():item['sha256']=digest(source);item['bytes']=source.stat().st_size
   self.update(p,(json.dumps(items,ensure_ascii=False,indent=2)+'\n').encode(),'catalog')
 def finalize(self):
  self.refresh_hash_references()
  # Refresh conventional relative-path checksum manifests after text/PDF regeneration.
  updated=[]
  for p in self.iter_files():
   if p.name not in {'file_checksums.json','sha256_manifest.json'}:continue
   d=json.loads(p.read_text())
   if not isinstance(d,dict) or not all(isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) for v in d.values()):continue
   for name in d:
    target=p.parent/name
    if target.is_file() and target!=p:d[name]=digest(target)
   self.update(p,(json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode(),'checksum_manifest');updated.append(str(p.relative_to(DEST)))
  self.rewrite_archives()
  write_json(DEST/'migration'/'finalize_summary.json',dict(checksum_manifests=updated,counts=dict(self.counts)))
  write_json(DEST/'migration'/'changed_files.json',self.prior_changes+self.changed)
 def rewrite_archives(self):
  pdfs=DEST/'reports'/'pdf'
  for p in pdfs.glob('*.zip'):
   stem=p.name.replace('_bundle.zip','.pdf');pdf=pdfs/stem
   with zipfile.ZipFile(p) as z:members={n:z.read(n) for n in z.namelist()};infos=z.infolist()
   names={info.filename:self.replace(info.filename) for info in infos}
   assert len(set(names.values()))==len(names)
   members={names[name]:data for name,data in members.items()}
   for n,b in list(members.items()):
    if n.endswith('.pdf') and pdf.exists():members[n]=pdf.read_bytes()
    elif Path(n).suffix.lower() in TEXT:
     try:members[n]=self.replace(b.decode()).encode()
     except UnicodeDecodeError:pass
   # For entries also present in the relocated reports, use the updated current copy.
   if 'experiment_report_bundle' in p.name:
    root=DEST/'starss23_report';prefix=''
   elif 'speed_matched' in p.name:root=DEST/'starss23_speed_matched';prefix='starss23_speed_matched/'
   else:root=DEST/'starss23_existing_pipeline';prefix='starss23_existing_pipeline/'
   for n in list(members):
    local=root/n.removeprefix(prefix)
    if n.startswith(prefix) and local.is_file() and local.suffix in TEXT|{'.pdf','.png','.npz','.npy'}:members[n]=local.read_bytes()
   for n in list(members):
    if Path(n).name not in {'file_checksums.json','sha256_manifest.json'}:continue
    d=json.loads(members[n]);base=Path(n).parent
    if isinstance(d,dict):
     for k,v in d.items():
      target=str(base/k)
      if target in members and target!=n and isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v):d[k]=sha(members[target])
     members[n]=(json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode()
   output=io.BytesIO()
   with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for info in infos:z.writestr(names[info.filename],members[names[info.filename]])
   self.update(p,output.getvalue(),'archives')
   with zipfile.ZipFile(p) as z:assert z.testzip() is None
 def verify(self):
  stale=[];checked=collections.Counter();broken=[]
  for p in self.iter_files():
   if p.suffix.lower() in TEXT:
    try:s=p.read_text()
    except UnicodeDecodeError:continue
    if self.pattern.search(s):stale.append(str(p.relative_to(DEST)))
    checked['text_files']+=1
   elif p.suffix=='.pt':
    with zipfile.ZipFile(p) as z:
     if any(self.pattern.search(z.read(n).decode('latin1')) for n in z.namelist() if n.endswith('data.pkl')):stale.append(str(p.relative_to(DEST)))
    checked['checkpoints']+=1
   elif p.suffix=='.zip':
    with zipfile.ZipFile(p) as z:
     assert z.testzip() is None
     for n in z.namelist():
      if self.pattern.search(n):stale.append(str(p.relative_to(DEST))+'::member::'+n)
      if Path(n).suffix.lower() in TEXT:
       try:s=z.read(n).decode()
       except UnicodeDecodeError:continue
       if self.pattern.search(s):stale.append(str(p.relative_to(DEST))+'::'+n)
    checked['archives']+=1
  for base,dirs,files in os.walk(DEST,followlinks=False):
   for name in dirs+files:
    p=Path(base,name)
    if p.is_symlink() and not p.exists():broken.append(str(p.relative_to(DEST)))
  payload=json.loads((DEST/'migration'/'payload_inventory.json').read_text());immutable=0;changed_payload=[]
  for item in payload:
   p=DEST/item['path'];st=p.stat()
   if p.suffix in {'.wav','.npz','.npy','.png','.jpg','.shp','.shx','.dbf'}:
    if (st.st_ino,st.st_size,st.st_mtime_ns)!=(item['inode'],item['size'],item['mtime_ns']):changed_payload.append(item['path'])
    immutable+=1
  hashes=json.loads((DEST/'migration'/'numeric_result_checksums.json').read_text());bad_metrics=[name for name,value in hashes.items() if digest(DEST/name)!=value]
  missing_old=[]
  for e in self.plan['entries']:
   src=Path(*e['source_parts']);src=src if src.is_absolute() else ROOT/src
   if src.exists():missing_old.append('/'.join(e['source_parts']))
  result=dict(checked=dict(checked),stale_operational_path_files=stale,broken_symlinks=broken,immutable_payload_files_checked=immutable,changed_payload_files=changed_payload,numeric_result_files_checked=len(hashes),changed_numeric_results=bad_metrics,remaining_old_sources=missing_old)
  write_json(DEST/'migration'/'verification.json',result)
  print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
  assert not(stale or broken or changed_payload or bad_metrics or missing_old)


def main():
 a=argparse.ArgumentParser();a.add_argument('--stage',choices=['apply','finalize','verify'],required=True);args=a.parse_args();m=Migration()
 try:getattr(m,args.stage)()
 finally:m.close()
if __name__=='__main__':main()
