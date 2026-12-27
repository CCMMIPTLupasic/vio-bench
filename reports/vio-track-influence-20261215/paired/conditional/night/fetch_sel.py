from pathlib import Path
import sys,zipfile
r=Path.home()/'vb/twig-spatial-20261216'
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for d in sorted(r.glob('n1/runner.log')):
  for f in sorted(d.parent.glob('*/state.json')):
   if '"running"' in f.read_text(): continue
   if f.parent.name.split('-')[0] not in sys.argv[1:] and len(sys.argv)>1:continue
   for name in ('protocol.json','state.json','result.json','live.txt','arrival.npy','fresh.npz'):
    p=f.parent/name
    if p.exists():z.write(p,str(p.relative_to(r)))
