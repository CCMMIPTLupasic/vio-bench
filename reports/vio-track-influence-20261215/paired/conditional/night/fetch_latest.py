from pathlib import Path
import sys,zipfile
r=Path.home()/'vb/twig-spatial-20261216'
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for d in sorted(r.glob('n[0-9]*/runner.log')):
  if int(d.parent.name[1:])<36:continue
  for x in ('sand','ponds'):
   for name in (x+'-input.json',x+'.npz'):
    p=d.parent/name
    if p.exists():z.write(p,str(p.relative_to(r)))
  for f in sorted(d.parent.glob('*/state.json')):
   if '"running"' in f.read_text(): continue
   for name in ('protocol.json','state.json','result.json','live.txt','arrival.npy','conditional.npz','groups.txt','pooled.txt'):
    p=f.parent/name
    if p.exists():z.write(p,str(p.relative_to(r)))
