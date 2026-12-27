"""Re-run an identical scored camera clock after dropping only unscored leading inputs."""
import zipfile,json
from pathlib import Path
RESTART={f'n{26+i}':x for i,x in enumerate([1,2,9,10,19,20])}
insert="""
def shorten(original,drop):
    origin=Path(original)
    target=Path(private)/'prefix'
    if not target.exists():
        (target/'mav0/cam0').mkdir(parents=True)
        shutil.copyfile(origin/'intrinsics.yaml',target/'intrinsics.yaml')
        (target/'mav0/cam0/data').mkdir()
        table='mav0/cam0/data.csv'
        lines=(origin/table).read_text().splitlines(True)
        assert lines[0].startswith('#') and len(lines)==1028
        (target/table).write_text(''.join(lines[:1]+lines[drop+1:]))
        m=load(origin/'depth-manifest.json')
        m['frames']=m['frames'][drop:]
        for i,row in enumerate(m['frames']):
            name=row['image']
            assert Path(name).name==name
            k='mav0/cam0/data/'+name
            shutil.copyfile(origin/k,target/k)
            assert hashlib.sha256((target/k).read_bytes()).hexdigest()==row['image_sha256']
            m['frames'][i]={k:row[k] for k in ('image_timestamp_ns','image','image_sha256','source_right_sha256')}
            m['frames'][i]['path']=None
        m['calibration_and_index'][table]=hashlib.sha256((target/table).read_bytes()).hexdigest()
        assert len(m['frames'])==len(lines)-1-drop
        assert int(lines[drop+1].split(',')[0])==m['frames'][0]['image_timestamp_ns']
        save(target/'depth-manifest.json',m)
    return str(target)
"""
def build(batch,drop):
 with zipfile.ZipFile('n16.zip') as f,zipfile.ZipFile(batch+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for name in ('pose_pass.py','evaluation.py','tracking_log.py','start.py','m3ed.npz'):z.writestr(name,f.read(name))
  s=f.read('hook.py').decode().replace("if mode=='dualFixed':alpha=1.","if mode in ('dualFixed','singleNormalized'):alpha=1.").replace('def install(mode):',"""def install(mode):
    if mode=='balanced':
        print('INSTALLED',mode,flush=True)
        return""")
  x=f.read('runner.py').decode()
  x=x.replace('def run(ds,mode,target,tmp):',insert+'\ndef run(ds,mode,target,tmp):').replace('    out=tmp/',f"""    drop={drop}
    n-=drop
    pos=cmd.index('--asl')+1
    cmd[pos]=shorten(cmd[pos],drop)
    spec=dict(spec,omitted=drop)
    out=tmp/""").replace("mode.startswith('single')","(mode.startswith('single') or mode=='balanced')").replace("n-(34 if ds=='m3ed' else 0)","993")
  x=x.replace("with (r/'.gpu-estimator.lock').open('a') as lock:", "with (r/'.gpu-estimator.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=dst,prefix='images-') as private:")
  assert 'as private:' in x
  assert x.count("mode=='balanced'")==2 and 'len(p)==993' in x
  for name,v in [('hook.py',s),('runner.py',x)]:
   compile(v,name,'exec')
   z.writestr(name,v)
  z.writestr('jobs.json',json.dumps([['m3ed',m] for m in ['balanced','singleNormalized','singleGuard','dualGuard']]))
 Path('launch_'+batch+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))
if __name__=='__main__':
 for batch,drop in RESTART.items():build(batch,drop)
