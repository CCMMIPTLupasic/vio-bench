from setup_exp import *
import zipfile,hashlib
target=out/'TWIG-tracks-scale-sources.zip'
files=[x for x in out.iterdir() if x.suffix in ('.md','.py','.npz','.csv','.patch','.pdf','.npy')]
files+=list(here.glob('*.py'))+[here/'results.csv']
for pattern in ('*-observer.npz','*-smooth3.npz'):files+=list((here/'runs').glob(pattern))
files+=list((here/'stress').glob('*-observer*.npz'))
files+=list((here.parent/'twig-imu-20261220/inputs').glob('*.npz'))
files+=[e.root/f for f in ('experiment.py','matching.py','plan.py','audit.py','validate_bias.py')]
files+=list((e.data/'records').glob('*.npz'))+list((e.data/'frozen').glob('*-main-observer.npz'))
files+=[e.src/f for f in ('walkthrough.py','results.csv','observer.lock.json')]
files+=list((e.src/'tools').rglob('*.py'))
files+=list(m.glob('track_cache/*.npz'))+list(m.glob('query_points/*.npz'))+list(s.glob('track_cache/*.npz'))+list(s.glob('depth/*.npz'))+[s/'metadata/data.csv']
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 hashes=[]
 for x in sorted(set(files)):
    f=str(x.relative_to(here.parent))
    hashes.append(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+f)
    z.write(x,f)
 z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 for name in z.namelist():
    if name.endswith('.py'):compile(z.read(name),name,'exec')
 print(len(z.namelist()),'files',target.stat().st_size)
