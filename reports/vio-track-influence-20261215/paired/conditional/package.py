import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile
d=Path(__file__).resolve().parent
root=d.parents[3]
base='reports/vio-track-influence-20261215/paired/'
target=d/'twig-conditional-sources.zip'
prefix=base+'conditional/'
reports=['endpoint.csv','path.csv','mix.csv','summary.csv','checks.json','effects.csv','metrics.csv','audit.json','twig-conditional.pdf','README.md']
with ZipFile(target,'w',ZIP_DEFLATED) as out, ZipFile(d.parent/'twig-track-sources.zip') as archive:
    for key in archive.namelist():
        if key.startswith("tools/native_joint/") and key.endswith('.py'):
            out.writestr('vio-track-influence/'+key,archive.read(key))
        elif key.startswith("reports/vio-window-study-20261212/") and key.endswith('.npz'):
            out.writestr(key,archive.read(key))
    out.writestr('requirements.txt',archive.read('requirements.txt')+b'torch\n')
    repo=root/'vio-track-influence/tools/track_influence'
    for k in ['__init__','core','study','paired','trajectories','conditional','conditional_step','conditional_hook','test_conditional_step','shared_hook','test_shared_hook']:
        out.write(repo/(k+'.py'),'vio-track-influence/tools/track_influence/'+k+'.py')
    out.write(d/'README.md','README.md')
    for key in ['measurements.zip','usage/measured.zip','usage/usage.json']:
        out.write(d.parent/key,base+key)
    for k in ['analyze','path_check','endpoint','mix','rolling','effects','paper','test_shared','test_placebo','test_pose_pass','pose_pass','bounded','shared','live_hook','hook','reproduce']:
        out.write(d/(k+'.py'),prefix+k+'.py')
    for name in reports+['final.zip','overlay.zip']:
        out.write(d/name,prefix+name)
    for pattern in ['*.svg','c[0-9]*.zip','d[0-9]*.zip']:
        for p in d.glob(pattern):out.write(p,prefix+p.name)
with ZipFile(target) as z:assert z.testzip() is None
(d/'SHA256SUMS').write_text(''.join(hashlib.sha256((d/k).read_bytes()).hexdigest()+'  '+k+'\n' for k in reports+[target.name]))
print(target.stat().st_size)
