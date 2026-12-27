from pathlib import Path
import sys,zipfile
r=Path.home()/'vb/twig-ablation-20261215'
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for d in sorted(r.glob('g[0-9]*/runner.log')):
  for f in sorted(d.parent.glob('*/state.json')):
   if '"running"' in f.read_text(): continue
   for name in ('protocol.json','state.json','result.json','live.txt','arrival.npy','conditional.npz','groups.txt','pooled.txt'):
    p=f.parent/name
    if p.exists():z.write(p,str(p.relative_to(r)))
