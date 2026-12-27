import os,hashlib,zipfile
from pathlib import Path
src=Path(os.environ.get('TWIG_FACTORS','../twig-factors-20261222'))/'TWIG-factors-replay.zip'
patterns='*.py *.csv *.tpl README.md requirements.txt TWIG-explore.html TWIG-residuals.pdf TWIG-gyro.png verify_viewer.cjs pixels/*.npz panels/*.png panels/*.csv series/*.npz reweighted/*.npy reweighted/*.npz external/fetch.py external/mh05-*.csv external/other-*.zip'.split()
files=sorted(set(x for p in patterns for x in Path('.').glob(p)if x.name not in ('smoke.py','bundle.py','scalar_page.py')))
with zipfile.ZipFile('TWIG-residuals.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2)as z:
    checks=[]
    def add(data,name):
        z.writestr(name,data,compress_type=zipfile.ZIP_STORED if name.endswith(('.npz','.zip','.png'))else zipfile.ZIP_DEFLATED)
        checks.append(hashlib.sha256(data).hexdigest()+'  '+name)
    for f in files:add(f.read_bytes(),str(f))
    with zipfile.ZipFile(src)as old:
        for name in old.namelist():
            assert not name.startswith('/') and '..' not in name.split('/')
            add(old.read(name),'factors/'+name)
    z.writestr('SHA256SUMS','\n'.join(checks)+'\n')
