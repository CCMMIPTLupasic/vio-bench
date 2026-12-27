from pathlib import Path
import hashlib,zipfile
d=Path(__file__).absolute().parent
root=d.parents[4]
target=d/'twig-geometry-sources.zip'
reports=['results.csv','segments.csv','events.csv','diagnostics.csv','summary.csv','comparisons.csv','spatial.csv','twig-geometry.pdf','README.md']
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z, zipfile.ZipFile(d.parent/'twig-conditional-sources.zip') as old:
    def include(p):z.write(p,str(p.relative_to(root)))
    for key in old.namelist():
        if key.startswith("vio-track-influence/") and key.endswith('.py'):
            if (root/key).exists():z.write(root/key,key)
            else:z.writestr(key,old.read(key))
    for k in ['geometry_gate','test_geometry_gate']:include(root/'vio-track-influence/tools/track_influence'/(k+'.py'))
    z.writestr('requirements.txt',old.read('requirements.txt'))
    z.write(d/'README.md','README.md')
    for k in ['info','test_info','audit','segments','neighbors','reproduce','note']:include(d/(k+'.py'))
    for k in reports+['spatial.npz','runs.zip']:include(d/k)
    for p in d.glob('*.svg'):include(p)
    for k in ['e3','e5','d1','d2','g1','g2','g3']:include(d.parent/(k+'.zip'))
    for k in ['analyze.py','effects.py','endpoint.py','summary.csv']:include(d.parent/k)
    for filename,tag in [('final.zip','-shared/'),('threshold/runs.zip','-gate85/')]:
        import io
        stream=io.BytesIO()
        with zipfile.ZipFile(d.parent/filename) as source,zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as dst:
            for k in source.namelist():
                if tag in k:dst.writestr(k,source.read(k))
        z.writestr(str((d.parent/filename).relative_to(root)),stream.getvalue())
with zipfile.ZipFile(target) as z:assert z.testzip() is None
(d/'SHA256SUMS').write_text(''.join(hashlib.sha256((d/k).read_bytes()).hexdigest()+'  '+k+'\n' for k in reports+[target.name]))
print(target.stat().st_size)
