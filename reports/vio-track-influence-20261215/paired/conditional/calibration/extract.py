from pathlib import Path
import sys,zipfile,io,json
r=Path.home()/'vb/twig-calibration-20261216'
b=io.BytesIO()
limit=999
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
 for x in r.glob('c[0-9]*/runner.log'):
  p=x.parent
  if int(p.name[1:])>limit:continue
  for f in [x,*p.glob('*.json'),*p.glob('*.npz')]:
   if f.stat().st_size<5*1024**2:z.write(f,str(f.relative_to(r)))
  for state in p.glob('*/state.json'):
   for f in state.parent.iterdir():
    if f.is_file() and f.stat().st_size<2*1024**2:z.write(f,str(f.relative_to(r)))
sys.stdout.buffer.write(b.getvalue())
