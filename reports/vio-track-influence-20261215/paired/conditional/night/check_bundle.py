from pathlib import Path
import tempfile,sys,zipfile,subprocess,csv,os
import numpy as np
d=Path(__file__).absolute().parent
key=d.relative_to(d.parents[4])
with tempfile.TemporaryDirectory(prefix='twig-verified-') as name:
 root=Path(name)
 with zipfile.ZipFile(d/'twig-spatial-sources.zip') as f:f.extractall(root)
 wd=root/key
 print('temporary',wd,flush=True)
 subprocess.run([sys.executable,'reproduce.py',*sys.argv[1:]],cwd=wd,check=True)
 for item in ['overview','results','crossed','transfer','detrend','logscore','replay','direction','direction_control','triangulate','neighbors','local','local_diff','camera']:
  if not (d/(item+'.csv')).exists():continue
  rows=lambda path:list(csv.DictReader(open(path/(item+'.csv'))))
  a,b=rows(d),rows(wd)
  assert len(a)==len(b)
  for ra,rb in zip(a,b):
   assert ra.keys()==rb.keys()
   for k,v in ra.items():
    if v!=rb[k]:np.testing.assert_allclose(float(v),float(rb[k]),atol=2.e-7,rtol=2.e-6,err_msg=f'{item}/{k}')
  print('verified',item,len(a))
 print('archive reproduced OK')
