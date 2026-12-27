from pathlib import Path
import tempfile,hashlib,zipfile,os,subprocess,sys
bundle='TWIG-conditional.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED)as z:
    hashes=[]
    def add(f,name=None):
        data=f.read_bytes()
        name=name or str(f)
        hashes.append(hashlib.sha256(data).hexdigest()+'  '+name)
        z.writestr(name,data)
    import csv
    paths=set()
    for tab in ['results','pathway','memory','shifted']:
        for row in csv.DictReader(open(tab+'.csv')):
            paths.add('ct/{route}-{config}-{model}'.format(**row))
    for fn in sorted(paths):
        for ext in ('.csv','.npz'):add(Path(fn+ext))
    for pat in ['fits/*','runs/*.csv','example.npz','*.csv','tests.log','requirements.txt','TWIG-conditional.pdf','README.md','*.py','inputs/*','measurements/*.npz','rig/*.py','tools/__init__.py','tools/native_joint/*.py','tuning.json','models.npz']:
        for f in Path('.').glob(pat):
            if f.name in ('inputs_extra.py','preview.py','pack.py','summary.py','permutation.py','replay.py','cost.py'):continue
            if f.name not in ('test_check.py','test_neighbors.py') and f.name.startswith('test_') and f.stem[5:] not in 'joint_packet packet_scale streaming velocity_window'.split():continue
            add(f)
    for n in ('m3ed','summer','winter','rosario'):
        for name in ['records/'+n+'.npz','frozen/'+n+'-main-observer.npz']:
            add(Path(os.environ['RAW'])/name,'data/'+name)
    z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with tempfile.TemporaryDirectory() as t:
    with zipfile.ZipFile(bundle)as z:z.extractall(t)
    for line in hashes:
        h,f=line.split('  ',1)
        assert hashlib.sha256((Path(t)/f).read_bytes()).hexdigest()==h
    env=dict(os.environ,ROOT=t,RAW=t+'/data',PYTHONPATH='',MPLCONFIGDIR=t+'/.mpl',XDG_CACHE_HOME=t)
    for args in [['-m','pytest','-q'],['verify_bias.py'],['location.py'],['modes.py'],['check_blocks.py'],['-c','from evaluate import task;task(("m3ed","shift-normal-plain","twig"));task(("sand","post-full-dual","klt"));import shifted,compare;shifted.collect();compare.collect()'],['report.py']]:
        subprocess.run([sys.executable,*args],cwd=t,env=env,check=True)
    import csv
    def results(root):
        return [float(r['ape']) for file in ('results.csv','shifted.csv')for r in csv.DictReader(open(Path(root)/file))]
    a,b=results(t),results('.')
    assert len(a)==len(b)==72 and max(abs(x-y)for x,y in zip(a,b))<1.e-7
    print('archive OK')
