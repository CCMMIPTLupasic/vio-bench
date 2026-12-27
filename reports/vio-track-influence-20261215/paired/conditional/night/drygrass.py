from pathlib import Path
import os,subprocess,sys,zipfile,io
r=Path.home()/'vb/twig-spatial-20261216'
d=r/'check-input'
d.mkdir()
with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
 assert set(z.namelist())=={'grass.py','compressed.py'}
 z.extractall(d)
code="""from grass import prepare
from pathlib import Path
import tempfile
for name in ['grass2','grass1','rough']:
 with tempfile.TemporaryDirectory(dir='.') as tmp:
  prepare(name,Path(tmp).resolve(),Path.cwd(),limit=32)
"""
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-c',code],check=True,cwd=d,timeout=140)
