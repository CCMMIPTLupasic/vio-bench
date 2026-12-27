from pathlib import Path
import tempfile,hashlib,zipfile,os,subprocess,sys
bundle='TWIG-tracker.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED)as z:
    hashes=[]
    def add(f,name=None):
        data=f.read_bytes()
        name=name or str(f)
        hashes.append(hashlib.sha256(data).hexdigest()+'  '+name)
        z.writestr(name,data)
    for pat in ['ct/*','*.csv','tests.log','requirements.txt','TWIG-tracker.pdf','README.md','*.py','inputs/*','rig/*.py','tools/__init__.py','tools/native_joint/*.py','tuning.json','first-visible.patch']:
        for f in Path('.').glob(pat):
            if f.name in ('preview.py','pack.py','implement.py'):continue
            if f.name.startswith('test_') and f.stem[5:] not in 'first revision_model revisions_torch joint_packet packet_scale streaming velocity_window'.split():continue
            add(f)
    for name in ['records/m3ed.npz','frozen/m3ed-main-observer.npz']:
        add(Path(os.environ['RAW'])/name,'data/'+name)
    z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with tempfile.TemporaryDirectory() as t:
    with zipfile.ZipFile(bundle)as z:z.extractall(t)
    for line in hashes:
        h,f=line.split('  ',1)
        assert hashlib.sha256((Path(t)/f).read_bytes()).hexdigest()==h
    env=dict(os.environ,ROOT=t,RAW=t+'/data',PYTHONPATH='')
    for args in [['-m','pytest','-q'],['ct3.py'],['direction.py'],['match.py'],['support.py'],['-c','from cycle import *;run(("m3ed","twig","base"));replay(("m3ed","twig","veto"))'],['report.py']]:
        subprocess.run([sys.executable,*args],cwd=t,env=env,check=True)
    for name in ['ct3','direction','hold_ct3','hold_direction','inclusive_direction','matches','support']:
        assert Path(name+'.csv').read_bytes()==(Path(t)/(name+'.csv')).read_bytes()
    print('archive OK')
