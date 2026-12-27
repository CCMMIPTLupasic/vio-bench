from pathlib import Path
import tempfile,subprocess,sys,zipfile
d=Path(__file__).parent.resolve()
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(d.parent/'twig-track-sources.zip') as z:
        z.extractall(tmp)
    r=Path(tmp)
    (r/'vio-track-influence').mkdir()
    (r/'tools').rename(r/'vio-track-influence/tools')
    p=r/'reports/vio-track-influence-20261215/paired/usage'
    p.mkdir()
    for f in [*d.glob('*.py'),d/'u1.zip',d/'u2.zip',d/'interim2.zip']:(p/f.name).write_bytes(f.read_bytes())
    for cmd in [['-m','pytest','test_more.py','test_usage.py','test_model.py','-q'],['forecast.py'],['local_probe.py'],['direction.py'],['validate_usage.py','interim2.zip'],['path_parts.py','interim2.zip'],['stabilized.py','interim2.zip'],['attitude.py','interim2.zip'],['paper.py']]:
        subprocess.run([sys.executable,*cmd],cwd=p,check=True)
    for name in ['local.json','fresh.json','local.csv','fresh.csv','direction.json','conditional.csv']:
        print('identical',name,(p/name).read_bytes()==(d/name).read_bytes())
