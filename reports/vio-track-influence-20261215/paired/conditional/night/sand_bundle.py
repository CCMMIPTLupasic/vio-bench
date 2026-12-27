from pathlib import Path
import json,sys,zipfile
def build(batch,ds,modes,capture=False):
 with zipfile.ZipFile('n11.zip') as src,zipfile.ZipFile(batch+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for k in ('start.py','pose_pass.py','evaluation.py','tracking_log.py'):z.writestr(k,src.read(k))
  z.writestr('hook.py',Path('capture.py').read_text() if capture else src.read('hook.py'))
  z.writestr('prepare_sand.py',Path('prepare_sand.py').read_text().replace('m3ed-sand','m3ed-'+ds).replace("'sand.npz'",repr(ds+'.npz')).replace("'sand-input.json'",repr(ds+'-input.json')))
  z.writestr('jobs.json',json.dumps([[ds,m] for m in modes]))
  s=src.read('runner.py').decode()
  a=s.index('    spec=dict(')
  b=s.index('    env=dict(os.environ',a)
  s=s[:a]+'''    spec=dict(spec,ds=ds,stereo=True)
    c=load(old/'plan.json')['cases'][0]
    c['config']=str(asl/'gyro.json')
    cmd=load(old/'command.json')
    fb=load(asl/'depth-manifest.json')['source']['fb']
    for flag,val in [('--asl',str(asl)),('--z-max',str(fb/2)),('--gyro-bias-ba-config',c['config'])]:
        cmd[cmd.index(flag)+1]=val
'''+s[b:]
  s=s.replace('from grass import prepare','from prepare_sand import prepare')
  a=s.index('        with tempfile.TemporaryDirectory(dir=dst')
  b=s.index('            for ds,mode in jobs:',a)
  s=s[:a]+'''        asl,inputs=prepare(jobs[0][0],dst)
'''+''.join(v[4:] for v in s[b:s.index("    print('finished'")].splitlines(True))+"    print('finished',flush=True)\n"
  if capture:
   s=s.replace("(() if (mode=='balanced' or mode.startswith('single')) else ('groups.txt','pooled.txt'))","('fresh.npz',)")
   assert s.count('fresh.npz')==2
  compile(s,'runner.py','exec')
  z.writestr('runner.py',s)
 Path('launch_'+batch+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))
if __name__=='__main__':build(sys.argv[1],sys.argv[2],sys.argv[3:],sys.argv[3:]==['capture'])
