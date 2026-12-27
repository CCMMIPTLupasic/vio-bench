from pathlib import Path
import numpy as np,zipfile,io,json,sys
def verify(archive):
 with zipfile.ZipFile(archive) as z:
  for key in ['c17','c18','c19','c20']:
   for p in z.namelist():
    if not p.startswith(key+'/') or 'input.json' not in p:continue
    print(key,p,json.loads(z.read(p)).get('n'))
 for f in ['lidarA','lidarB','lidarC','lidarD']:
  with zipfile.ZipFile(dict(lidarA='depthTree.zip',lidarB='depthSand.zip',lidarC='depthPonds.zip',lidarD='depthCity.zip')[f]) as z:
   meta=json.loads(z.read(f+'/summary.json'));print(f,meta['name'],meta['frames'],meta['stable_n'])
if __name__=='__main__':verify(sys.argv[1])
