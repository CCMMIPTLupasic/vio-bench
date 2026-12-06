"""Lossless deduplicated transport of large repeated measurement journals."""
import gzip,hashlib,json,shutil,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/m3ed-sparse-stereo-20261205'


def sha(path):
 digest=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
 return digest.hexdigest()


def pack():
 root=D/'journal-blobs';root.mkdir(exist_ok=True);rows=[]
 for p in (D/'gpu/jobs').glob('*/*/*/sparse-stereo-measurements.csv'):
  digest=sha(p);dest=root/(digest+'.csv.gz')
  if not dest.exists():
   with p.open('rb') as src,gzip.open(dest,'wb',compresslevel=3) as out:shutil.copyfileobj(src,out)
  rows.append(dict(path=str(p.relative_to(D)),SHA256=digest,bytes=p.stat().st_size,blob=str(dest.relative_to(D))))
 result=dict(files=rows,original_bytes=sum(x['bytes'] for x in rows),unique_compressed_bytes=sum(p.stat().st_size for p in root.glob('*.gz')),scope='Lossless transport only; original files retained; decompressed SHA256 verified on destination')
 (D/'journal-index.json').write_text(json.dumps(result,indent=2));return result


def restore():
 index=json.loads((D/'journal-index.json').read_text())
 for row in index['files']:
  p=D/row['path'];blob=D/row['blob'];assert D.resolve() in p.resolve().parents and D.resolve() in blob.resolve().parents
  if p.exists() and sha(p)==row['SHA256']:continue
  tmp=p.with_suffix('.restore-tmp');p.parent.mkdir(parents=True,exist_ok=True)
  with gzip.open(blob,'rb') as src,tmp.open('wb') as out:shutil.copyfileobj(src,out)
  assert sha(tmp)==row['SHA256'];tmp.replace(p)
 print(json.dumps(dict(restored_files=len(index['files']),all_SHA256_verified=True)))


if __name__=='__main__':
 if '--restore' in sys.argv:restore()
 else:print(json.dumps({k:v for k,v in pack().items() if k!='files'}))
