from pathlib import Path
import hashlib,zipfile
d=Path(__file__).absolute().parent
root=d.parents[4]
target=d/'twig-threshold-sources.zip'
reports=['results.csv','transfer.csv','signals.csv','stress_result.csv','contrasts.csv','twig-threshold.pdf','README.md']
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z, zipfile.ZipFile(d.parent/'twig-conditional-sources.zip') as old:
    for key in old.namelist():
        if key.startswith("vio-track-influence/") and key.endswith('.py'):
            if (root/key).exists():z.write(root/key,key)
            else:z.writestr(key,old.read(key))
    z.writestr('requirements.txt',old.read('requirements.txt'))
    z.write(d/'README.md','README.md')
    def include(p):z.write(p,str(p.relative_to(root)))
    for k in ['score','perturb','strength','test_strength','check_signals','note','replay','reproduce']:
        include(d/(k+'.py'))
    for k in reports+['samples.npz','stress_grid.csv','runs.zip']:include(d/k)
    for p in d.glob('*.svg'):include(p)
    for k in ['e1','e2','e3','e4','e5','d1','d2','d3','final']:include(d.parent/(k+'.zip'))
    for k in ['analyze.py','effects.py','endpoint.py','summary.csv']:include(d.parent/k)
    for k in ['local_probe.py','stabilized.py','fresh.csv']:include(d.parent.parent/'usage'/k)
with zipfile.ZipFile(target) as z:assert z.testzip() is None
(d/'SHA256SUMS').write_text(''.join(hashlib.sha256((d/k).read_bytes()).hexdigest()+'  '+k+'\n' for k in reports+[target.name]))
print(target.stat().st_size)
