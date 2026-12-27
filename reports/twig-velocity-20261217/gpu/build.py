from pathlib import Path
import os,json,zipfile
here=Path(os.environ['DAY'])
repo=Path(os.environ['REPO'])
f=zipfile.ZipFile(here/'../../../../n5.zip')
def change(name,pairs):
 t=f.read(name).decode()
 for x,y in pairs:
    assert t.count(x)==1,x
    t=t.replace(x,y)
 compile(t,name,'exec')
 Path(name).write_text(t)
change('runner.py',[
 ("    c=load(old/", "    spec.update(profile_name='balanced-'+mode[6:],pace=False,capture=False)\n    assert spec['stereo'] and spec['cli'] and spec['live'] and spec['p']==100\n    c=load(old/"),
 ("(dst/'pose_pass.py').read_bytes()","(dst/'tools/native_joint/streaming.py').read_bytes()"),
 ("for p in dst.glob('*.py')","for p in dst.rglob('*.py')"),
 ("twig-balanced-anchor-20261216","twig-velocity-20261217"),
 ("        record.update(poses=", """        assert np.isfinite(p).all()
        arrival=np.load(target/'arrival.npy')
        hz=(len(arrival)-1)/(arrival[-1,0]-arrival[0,0])
        record.update(hz_raw=float(hz) if hz>0 else None)
        record.update(poses="""),
 ("            target.mkdir()","            if (target/'state.json').exists() and load(target/'state.json')['status']=='done':continue\n            target.mkdir()"),
 ("            if ds in ('winter','summer')","            if ds in ('winter','summer')")])
change('start.py',[("sys.path.insert(0,str(Path.home()/'vb/balanced-20261213/balanced'))","sys.path.insert(0,str(Path(__file__).parent))"),("sys.path.insert(0,str(entry.parent))","sys.path.insert(1,str(entry.parent))")])
configs=['singlevelocity','singleobserver','singleturn-check']
jobs=[]
for i,ds in enumerate(['m3ed','winter','summer','rosario','park','garden']):
 for c in configs[i%3:]+configs[:i%3]:jobs.append([ds,c])
Path('jobs.json').write_text(json.dumps(jobs))
with zipfile.ZipFile('run.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('tools/__init__.py','')
 for p in (repo/'tools/native_joint').glob('*.py'):
    if not p.name.startswith('test_'):z.write(p,p.relative_to(repo))
 for file in ['start.py','runner.py','hook.py','jobs.json']:z.write(file)
 for file in ['tracking_log.py','evaluation.py']:z.writestr(file,f.read(file))
