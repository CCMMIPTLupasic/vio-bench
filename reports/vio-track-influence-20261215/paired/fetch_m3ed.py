from pathlib import Path
import zipfile,sys
r=Path.home()/'vb'
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_STORED) as out:
 for d in ['m3ed']:
  cache=r/'track-geometry-20261211-090236/captures'/d/'vo/track_cache'
  for p in sorted(cache.glob('frame_*.npz')):
   idx=int(p.stem.split('_')[1])
   out.write(p,d+'/'+p.name)
  out.write(cache/'manifest.json',d+'/manifest.json')
