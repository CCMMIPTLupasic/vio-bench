from pathlib import Path
import tempfile,subprocess,sys,zipfile,os,hashlib,json
d=Path(__file__).parent
with tempfile.TemporaryDirectory() as tmp:
 with zipfile.ZipFile(d/'twig-track-sources.zip') as z:z.extractall(tmp)
 p=Path(tmp)/'reports/vio-track-influence-20261215/paired'
 subprocess.run([sys.executable,p/'recompute.py'],cwd=tmp,check=True)
 for name in ['trajectory.csv','stress.csv','winter.json','cpu.json','combined.json','m3ed-revision-error.csv']:
  print('identical',name,(p/name).read_bytes()==(d/name).read_bytes())
  assert (p/name).read_bytes()==(d/name).read_bytes()
