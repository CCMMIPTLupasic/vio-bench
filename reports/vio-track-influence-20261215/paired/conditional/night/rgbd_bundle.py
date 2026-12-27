"""Generate archived GPU replay programs. Each program owns a temporary copy of a single route."""
import sys,zipfile,json
from pathlib import Path
batch,ds=sys.argv[1:3]
modes=sys.argv[3:] or ['balanced','shared','gate85','peergate']
with zipfile.ZipFile('n2.zip') as src,zipfile.ZipFile(batch+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in ('start.py','pose_pass.py','evaluation.py','tracking_log.py'):z.writestr(k,src.read(k))
 for k in ('grass.py','compressed.py'):z.write(k)
 z.writestr('jobs.json',json.dumps([[ds,m] for m in modes]))
 s=src.read('hook.py').decode()
 s=s.replace('    assert mode in PEER','''    if mode=='balanced':
        print('INSTALLED',mode,flush=True)
        return
    assert mode in PEER+('gate85','shared')''')
 s=s.replace('factor=peer_weights(other,q,ids,inv,mode)',"""if mode=='gate85':factor=(q>=.85).to(q.dtype)
            elif mode=='shared':factor=q
            else:factor=peer_weights(other,q,ids,inv,mode)""")
 if Path('extra_rgbd.py').exists():
  import extra_rgbd
  s=extra_rgbd.extend(s,modes)
 compile(s,'hook.py','exec')
 z.writestr('hook.py',s)
 s=src.read('runner.py').decode()
 a=s.index('    old=r/')
 b=s.index("    out=tmp/'vo'")
 s=s[:a]+'''    old=r/'talk-live-v2'/'garden'
    spec=next(x for x in load(oldrun/'config.json')['runs'] if x['ds']=='garden')
    spec=dict(spec,ds=ds,stereo=False)
    spec.pop('prefetch',None)
    c=load(old/'plan.json')['cases'][0]
    c['config']=str(asl/'gyro.json')
    cmd=load(old/'command.json')
    for flag,val in [('--asl',str(asl)),('--z-max','10'),('--depth-noise-model','linear'),('--gyro-bias-ba-config',c['config'])]:
        cmd[cmd.index(flag)+1]=val
    cmd.extend(['--depth-sigma-abs-m','.03','--depth-sigma-rel','.02','--depth-missing-policy','error'])
    env=dict(os.environ,PYTHONPATH=f"{base}/runtime:{r}/m3ed-tight-gyro-gpu-20261208/deps:{r}/leapvo")
    env.update(c['extra_env'])
    n=inputs
'''+s[b:]
 s=s.replace("for f in ('groups.txt','pooled.txt')","for f in (() if (mode=='balanced' or mode.startswith('single')) else ('groups.txt','pooled.txt'))").replace("for file in ('groups.txt','pooled.txt')","for file in (() if (mode=='balanced' or mode.startswith('single')) else ('groups.txt','pooled.txt'))")
 s=s.replace('variant=mode,config=spec,hook=',"variant=mode,config=spec,input=load(dst/(ds+'-input.json')),hook=")
 a=s.index("    with (r/'.gpu-estimator.lock')")
 b=s.index('    print(\'finished\'',a)
 s=s[:a]+'''    from grass import prepare
    with (r/'.gpu-estimator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert len(set(ds for ds,mode in jobs))==1
        with tempfile.TemporaryDirectory(dir=dst,prefix='registered-') as name:
            asl=Path(name)
            inputs=prepare(jobs[0][0],asl,dst)
            for ds,mode in jobs:
                target=dst/(ds+'-'+mode)
                if (dst/'stop').exists() or left()<200+inputs*.15:break
                assert shutil.disk_usage(dst).free>512*2**20 and shutil.disk_usage('/dev/shm').free>410*2**20
                target.mkdir()
                with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='twig-rgbd-') as tmp:
                    if not run(ds,mode,target,Path(tmp)):break
'''+s[b:]
 compile(s,'runner.py','exec')
 z.writestr('runner.py',s)
Path('launch_'+batch+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))
