"""Stage the downscaled right eyes of the two frozen FoMo sequences."""
from pathlib import Path
import hashlib, urllib.request, json, os, time, sys, shutil, tempfile, subprocess, re
from concurrent.futures import ThreadPoolExecutor
root=Path.home()/'vb'
run=Path(__file__).parent
from datetime import datetime,timezone
import cv2,numpy as np
cv2.setNumThreads(1)
cutoff=float((run.parent/'deadline').read_text())
def get(f,folder):
 dest=folder/f['image']
 if dest.exists():return dest.stat().st_size
 key=f['source_stereo']['keys'][1]
 if not re.fullmatch(r'data/[0-9-]+/red_[0-9-]+/zedx_right/[0-9]+[.]png',key):
  raise ValueError('Unexpected public dataset key')
 assert int(Path(key).stem)*1000==f['image_timestamp_ns'] and f['image']==str(f['image_timestamp_ns'])+'.png'
 for i in range(5):
  if time.time()>cutoff-90:raise TimeoutError
  try:
   with urllib.request.urlopen('https://fomo-dataset.s3.us-west-2.amazonaws.com/'+key,timeout=30)as fd:
    x=fd.read(8500000)
   if hashlib.sha256(x).hexdigest()!=f['source_stereo']['SHA256'][1]:
    raise ValueError('Unexpected FoMo image hash')
   img=cv2.imdecode(np.frombuffer(x,np.uint8),cv2.IMREAD_GRAYSCALE)
   assert img.shape==(1200,1920)
   small=cv2.resize(img,(640,400),interpolation=cv2.INTER_AREA)
   ok,payload=cv2.imencode('.png',small)
   assert ok and len(payload)<270000
   if shutil.disk_usage(folder).free<750*2**20:raise RuntimeError('Insufficient RAM disk')
   dest.write_bytes(payload.tobytes())
   return len(payload)
  except (OSError,ValueError):
   time.sleep(2**i)
 return 0
with tempfile.TemporaryDirectory(prefix='vb-fomo-right-',dir='/dev/shm')as home:
 (run/'ramdir').write_text(home)
 for ds in ('winter','summer'):
  rows=json.loads((root/'fomo-pilot-20261209-r3/prepared'/ds/'depth-manifest.json').read_text())['frames']
  d=Path(home)/ds/'data';d.mkdir(parents=True,exist_ok=True)
  total=0
  with ThreadPoolExecutor(max_workers=8)as workers:
   for j,n in enumerate(workers.map(lambda f:get(f,d),rows),1):
    total+=n
    if j%100==0:print(ds,j,total,round(time.time()))
   missed=[f for f in rows if not (d/f['image']).is_file()]
   if missed:
    print('retry',len(missed))
    assert all(workers.map(lambda f:get(f,d),missed))
  (d.parent/'data.csv').write_text(''.join(f"{f['image_timestamp_ns']},{f['image']}\n" for f in rows))
  (run/(ds+'.ready')).write_text(str(d))
  pending=run.parent/'power-right'/(ds+'.pending')
  pending.write_text(str(d))
  pending.replace(pending.with_suffix('.ready'))
  print('ready',ds,len(rows),total)
 while time.time()<cutoff and not (run/'release').exists():
  time.sleep(20)
print('staging cleaned')
