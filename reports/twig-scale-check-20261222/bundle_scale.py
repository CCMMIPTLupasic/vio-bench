from pathlib import Path
import os,hashlib,zipfile
with zipfile.ZipFile('TWIG-scale-check.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2)as z:
    sums=[]
    def add(d,name):
        z.writestr(name,d,compress_type=zipfile.ZIP_STORED if name.endswith(('.npz','.png'))else zipfile.ZIP_DEFLATED)
        sums.append(hashlib.sha256(d).hexdigest()+'  '+name)
    with zipfile.ZipFile(Path(os.environ['FUS'])/'TWIG-fusion.zip')as dep:
        for f in dep.namelist():
            assert not f.startswith('/') and '..' not in f.split('/')
            add(dep.read(f),'fusion/'+f)
    for name in ['controls.py','experiment_scale.py','anchor_scale.py','latent.py','metrics.csv','restart.csv','TWIG-anchors.pdf']:
        add((Path(os.environ['ANC'])/name).read_bytes(),'anchor/'+name)
    for pattern in ['*.py','*.csv','runs/*.npz','runs/*.csv','extra/*.npz','frame304.png','points.npz','setup.sh','README.md','TWIG-scale-check.pdf','reproduce.log']:
        for f in sorted(Path('.').glob(pattern)):add(f.read_bytes(),str(f))
    z.writestr('SHA256SUMS',chr(10).join(sums)+chr(10))
