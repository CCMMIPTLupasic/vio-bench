from pathlib import Path
import sys,zipfile
r=Path.home()/'vb/twig-spatial-20261216'
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['sand','ponds']:
  for k in ('-input.json','.npz'):
   p=r/('m3ed-'+name)/(name+k)
   if p.exists():z.write(p,p.name)
  for p in r.glob('n*/'+name+'-capture/fresh.npz'):
   z.write(p,name+'-fresh.npz')
