"""Check relocated input integrity, paths, archived metadata and evaluation labels."""
from pathlib import Path
import ast,collections,html,json,os,re,subprocess,sys,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from relocate_evaluation import ROOT,NEW,OLD,JOURNAL,TEXT,files,relevant,hasold,digest,replace

def main():
 assert NEW.exists() and not OLD.exists()
 original=json.loads(Path('/private/tmp/starss23-eval-move-before.json').read_text())
 changes=[];unchanged=collections.Counter()
 for item in original:
  p=NEW/item['path'];assert p.is_file()
  if digest(p)!=item['sha256']:changes.append(item['path'])
  else:unchanged[p.suffix]+=1
 assert not any(Path(x).suffix=='.wav' or (Path(x).suffix=='.csv' and x.startswith('clips/')) for x in changes),changes
 original_bytes={}
 for archive in sorted(Path('/private/tmp').glob('starss23-eval-path-backup-*.zip')):
  if not zipfile.is_zipfile(archive):continue
  with zipfile.ZipFile(archive) as z:
   for info in z.infolist():
    if info.filename not in original_bytes:original_bytes[info.filename]=z.read(info)
 for x in changes:
  if Path(x).suffix=='.csv':
   key=str((NEW/x).relative_to(ROOT))
   assert replace(original_bytes[key].decode())==(NEW/x).read_text(),x
 stale=[];counts=collections.Counter();broken=[]
 for p in files():
  if p.suffix.lower() in TEXT:
   counts['text_files']+=1
   if relevant(p):stale.append(str(p.relative_to(ROOT)))
  elif p.suffix=='.pt':
   counts['checkpoints']+=1
   with zipfile.ZipFile(p) as z:
    if any(hasold(z.read(n)) for n in z.namelist() if n.endswith('data.pkl')):stale.append(str(p))
  elif p.suffix=='.zip':
   counts['zip_archives']+=1
   with zipfile.ZipFile(p) as z:
    assert z.testzip() is None
    for n in z.namelist():
     if OLD.name in n or (Path(n).suffix in TEXT and hasold(z.read(n))):stale.append(str(p)+'::'+n)
  elif p.suffix=='.pdf':
   counts['pdf_files']+=1
   s=subprocess.run(['pdftotext',str(p),'-'],capture_output=True,check=True).stdout
   if OLD.name.encode() in s:stale.append(str(p))
 for base,dirs,names in os.walk(ROOT,followlinks=False):
  dirs[:]=[d for d in dirs if d not in {'.git','.venv','.codex','node_modules','__pycache__','.idea'}]
  for n in dirs+names:
   p=Path(base,n)
   if p.is_symlink() and not p.exists():broken.append(str(p))
 assert not stale,stale
 assert not broken,broken
 links=0
 for page in NEW.glob('*.html'):
  from urllib.parse import urlsplit,unquote
  for link in re.findall(r'(?:href|src)=[\"\x27]([^\"\x27]+)[\"\x27]',page.read_text()):
   u=urlsplit(html.unescape(link))
   if u.scheme or not u.path:continue
   assert (page.parent/unquote(u.path)).exists(),link
   links+=1
 for p in NEW.glob('clips/*/signal_info.json'):
  def visit(x):
   if isinstance(x,str) and x.startswith(str(NEW)):assert Path(x).exists(),x
   elif isinstance(x,dict):
    for v in x.values():visit(v)
   elif isinstance(x,list):
    for v in x:visit(v)
  visit(json.loads(p.read_text()))
 for p in (NEW/'scripts').glob('*.py'):
  ast.parse(p.read_text());assert 'WORK=ROOT.parent' not in p.read_text()
 manifests=0
 for p in files():
  if p.name not in {'sha256_manifest.json','file_checksums.json'}:continue
  d=json.loads(p.read_text())
  if not isinstance(d,dict):continue
  for k,v in d.items():
   q=p.parent/k
   if isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) and q.exists() and q!=p:assert digest(q)==v,(p,k)
  manifests+=1
 old_metrics=ROOT/'workspace/starss23_auto_codex/migration/numeric_result_checksums.json'
 metric_hashes=json.loads(old_metrics.read_text())
 for n,h in metric_hashes.items():assert digest(ROOT/'workspace/starss23_auto_codex'/n)==h,n
 result=dict(passed=True,destination=str(NEW),original_files=len(original),unchanged_by_extension=dict(unchanged),changed_metadata=changes,scanned=dict(counts),old_paths_remaining=stale,broken_symlinks=broken,html_local_links=links,checksum_manifests=manifests,numerical_result_files_unchanged=len(metric_hashes))
 (JOURNAL/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
