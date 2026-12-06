"""One uninterrupted SSH login owns tmpfs bootstrap, install and bounded lease."""
import json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/depth-mechanism-ablation-20261205'
g=json.loads((D/'grant.json').read_text());paths=json.loads((D/'paths.json').read_text());source=(D/'runtime/driver_keeper.py').read_text()
code='''from pathlib import Path
import json
b=Path(BASE);b.mkdir(mode=0o700,exist_ok=True)
h=b/'experiment';h.mkdir(exist_ok=True)
g=json.loads(GRANT)
for p in (b/'grant.json',h/'grant.json'):p.write_text(json.dumps(g,indent=2))
a=Path.home()/'vb/depth-mechanism-ablation-20261205'
if a.is_symlink():assert a.resolve(strict=False)==h
else:assert not a.exists();a.symlink_to(h,target_is_directory=True)
(b/'driver_keeper.py').write_text(SOURCE)
exec(compile(SOURCE,str(b/'driver_keeper.py'),'exec'))
'''
for key,val in dict(BASE=paths['remote_base'],GRANT=json.dumps(g),SOURCE=source).items():code=code.replace(key,repr(val))
subprocess.run(['ssh','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=9','gpu','PYTHONDONTWRITEBYTECODE=1 python3 -u -'],input=code,text=True,check=True)
