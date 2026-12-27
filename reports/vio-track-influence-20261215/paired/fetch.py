from pathlib import Path
import zipfile,sys
r=Path.home()/'vb'
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_STORED) as out:
 for d in ['m3ed','winter','summer','garden','park','rosario']:
  cache=r/'track-geometry-20261211-090236/captures'/d/'vo/track_cache'
  for p in sorted(cache.glob('frame_*.npz')):
   idx=int(p.stem.split('_')[1])
   if idx<15 or (idx-13)%12 not in (6,8,10): continue
   out.write(p,d+'/'+p.name)
  out.write(cache/'manifest.json',d+'/manifest.json')
