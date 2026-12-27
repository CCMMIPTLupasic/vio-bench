from urllib.request import urlopen
import xml.etree.ElementTree as ET
import importlib.util
from pathlib import Path
import subprocess
print(subprocess.check_output([str(Path.home()/'mamba/envs/leap/bin/python'),'-c','import importlib.util as t;print(t.find_spec("h5py"),t.find_spec("fsspec"))'],text=True))
for u in ['https://m3ed-dist.s3.amazonaws.com/?list-type=2&max-keys=4','https://m3ed.io/sequences/']:
 try:
  with urlopen(u,timeout=12) as res:
   msg=res.read().decode()
   print(u,msg[:550] if 's3.' in u else [x.strip() for x in msg.splitlines() if 'forest_sand_1' in x][:2])
 except Exception as e: print(e)
