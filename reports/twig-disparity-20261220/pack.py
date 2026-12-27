from data import *
import hashlib
paths=[x for x in root.iterdir() if x.suffix in ('.md','.py','.csv','.patch','.pdf','.npz','.npy') and x.name!='inventory.py']
paths+=list((root/'runs').glob('*.npz'))
paths+=[root.parent/'twig-imu-20261220/inputs'/(n+'.npz') for n in runs]
paths+=[root.parent/'twig-scale-20261220'/x for x in ('scale_bias.py','replay.py')]
paths+=[e.root/x for x in ('experiment.py','matching.py','plan.py','audit.py','data/records/m3ed.npz','data/frozen/m3ed-main-observer.npz')]
paths+=[e.src/x for x in ('observer.lock.json','walkthrough.py','results.csv')]+list((e.src/'tools').rglob('*.py'))
paths+=[cal/x for x in ('metric_offset.py','bias_tracks.py','metric_hook.py','gyro-m3ed.npz','gyro-sand.npz','gyro-ponds.npz')]
target=root/'TWIG-disparity-sources.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 hashes=[]
 def put(x,b):
    f=str(x.relative_to(root.parent))
    hashes.append(hashlib.sha256(b).hexdigest()+'  '+f)
    z.writestr(f,b)
 for x in sorted(paths):put(x,x.read_bytes())
 for fname,members in [('final.zip',[f'c{runs[n][0]}/{n}-singleMetricSix/offset.txt' for n in runs]),('observed.zip',[f'probe{n}/{n}.npz' for n in runs if n!='city'])]:
    buf=io.BytesIO()
    with zipfile.ZipFile(cal/fname) as old,zipfile.ZipFile(buf,'w') as new:
        for m in members:new.writestr(m,old.read(m))
    put(cal/fname,buf.getvalue())
 z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 for name in z.namelist():
  if name.endswith('.py'):compile(z.read(name),name,'exec')
 print(len(z.namelist()),'files',target.stat().st_size)
