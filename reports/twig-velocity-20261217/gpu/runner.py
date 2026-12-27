from pathlib import Path
import os,json,hashlib,time,sys,subprocess,shutil,tempfile,fcntl,traceback
import numpy as np
from tracking_log import ClearMLLog
from evaluation import rigid_errors,sensor_positions
dst=Path(__file__).parent.resolve()
r=Path.home()/'vb'
base=r/'joint-native-packet-20261212'
cross=r/'joint-revision-cross-20261212'
oldrun=r/'balanced-20261213/balanced'
def load(p):return json.loads(p.read_text())
def left():return int(float((dst.parent/'deadline').read_text())-time.time())
def save(p,record):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,allow_nan=False))
    tmp.replace(p)
def score(ds,p):
    with np.load(dst/(ds+'.npz')) as z:gt=z['gt'];lever=z['lever']
    t=p[:,0]
    idx=t.searchsorted(gt[:,0]);a=np.clip(idx-1,0,len(t)-1);b=np.clip(idx,0,len(t)-1)
    pairs={}
    for i,j in enumerate(np.where(abs(t[a]-gt[:,0])<=abs(t[b]-gt[:,0]),a,b)):
        dt=abs(t[j]-gt[i,0])
        if dt<.08 and (j not in pairs or (dt,i)<pairs[j]):pairs[j]=(dt,i)
    j=np.array(sorted(pairs),int);i=[pairs[k][1] for k in j]
    return len(i),rigid_errors(sensor_positions(p[j,:8],lever)[:,1:4],gt[i,1:4])['ape_rmse_m']
def run(ds,mode,target,tmp):
    old=r/('talk-live-v3' if ds=='m3ed' else 'talk-live-v2')/ds
    spec=next(x for x in load(oldrun/'config.json')['runs'] if x['ds']==ds)
    spec.update(profile_name='balanced-'+mode[6:],pace=False,capture=False)
    assert spec['stereo'] and spec['cli'] and spec['live'] and spec['p']==100
    c=load(old/'plan.json')['cases'][0]
    cmd=load(old/'command.json')
    env=dict(os.environ,PYTHONPATH=f"{base}/runtime:{r}/m3ed-tight-gyro-gpu-20261208/deps:{r}/leapvo")
    env.update(c['extra_env'])
    if ds=='m3ed':
        env['PYTHONPATH']=env['PYTHONPATH'].replace(str(cross/'late'),str(old/'late')).replace(str(base/'late'),str(old/'late'))
        env['VIO_JOINT_MEASUREMENT_CONFIG']=str(base/'measurement.json')
    if ds=='rosario':env['PYTHONPATH']=str(base/'runtime')+':'+str(cross/'late')+':'+env['PYTHONPATH']
    n=next(x['frames'] for x in load(cross/'plan.json')['cases'] if x['dataset']==ds)
    out=tmp/'vo'
    env.update(ONLINE_SPEC=json.dumps(spec),ONLINE_TMP=str(tmp),ONLINE_ROOT=str(dst),ONLINE_CFG=c['config'],OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',ABLATE=mode)
    cmd[1]=str(dst/'start.py')
    cmd.remove('--save-front-cache')
    for k,v in [('--max-frames',n),('--out',out),('--ba-iters',2),('--patches',100)]:
        if k in cmd:cmd[cmd.index(k)+1]=str(v)
        else:cmd.extend([k,str(v)])
    name=target.name
    log=target/'log'
    job=dict(id=name,kind='TWIG Balanced '+mode,argv=cmd,timeout_s=min(left()-50,180+n*.65),outputs=[str(target/'live.txt'),str(target/'result.json')])
    identity=dict(job=job,variant=mode,config=spec,hook=hashlib.sha256((dst/'hook.py').read_bytes()).hexdigest())
    save(target/'protocol.json',identity)
    identity["solver"]=hashlib.sha256((dst/'tools/native_joint/streaming.py').read_bytes()).hexdigest()
    save(target/'protocol.json',identity)
    job['outputs']+=[str(target/f) for f in (() if mode.startswith('single') else ('groups.txt','pooled.txt'))]
    job['outputs'].append(str(target/'anchor.txt'))
    identity['plumbing']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dst.rglob('*.py')}
    save(target/'protocol.json',identity)
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    logger=ClearMLLog('vio-bench/twig-velocity-20261217')
    record=dict(name=name,ds=ds,variant=mode,n=n,status='running',started=time.time())
    start=time.monotonic()
    try:
        logger.start(job,fingerprint)
        record['task']=logger.task.id
        save(target/'state.json',record)
        print(name,'running',record['task'],flush=True)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
        with log.open('w') as stream:
            subprocess.run(cmd,cwd=base,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=min(job['timeout_s'],left()-30))
        shutil.copyfile(tmp/'anchor.txt',target/'anchor.txt')
        assert (target/'anchor.txt').stat().st_size>100
        a=load(out/'run_stats.json')
        profile=load(tmp/'profile.json')
        assert a['tracker']=='cotracker3' and a['select']=='superpoint' and a['t_net_s']>0 and a['frames']==n
        assert 'INSTALLED '+mode in log.read_text()
        p=np.loadtxt(out/'online.txt',ndmin=2)
        assert len(p)==n-(34 if ds=='m3ed' else 0) and np.all(np.diff(p[:,0])>0)
        shutil.copyfile(out/'online.txt',target/'live.txt')
        shutil.copyfile(out/'arrival.npy',target/'arrival.npy')
        for file in (() if mode.startswith('single') else ('groups.txt','pooled.txt')):shutil.copyfile(tmp/file,target/file)
        count,ape=score(ds,p)
        assert np.isfinite(p).all()
        arrival=np.load(target/'arrival.npy')
        hz=(len(arrival)-1)/(arrival[-1,0]-arrival[0,0])
        record.update(hz_raw=float(hz) if hz>0 else None)
        record.update(poses=len(p),matches=count,APE=ape,fps=n/profile['stream_wall'],peak=profile['peak'],reserve=profile['reserve'],p95_ms=profile['p95'],status='done')
        save(target/'result.json',dict(record=record,profile=profile,summary=a.get('joint_measurement_model')))
        logger.task.set_parameters({**{'run/id':name,'run/variant':mode,'run/kind':job['kind'],'run/argv':json.dumps(cmd),'run/fingerprint':fingerprint,'run/timeout_s':job['timeout_s']},
                                    **{'measurements/'+k:v for k,v in record.items() if isinstance(v,(float,int))}})
        for key in ['poses','matches','APE','fps','peak','reserve','p95_ms']:
            logger.task.get_logger().report_scalar('metrics',key,record[key],iteration=0)
    except Exception as e:
        record.update(status='failed',error=repr(e)[:310])
        traceback.print_exc()
    finally:
        record['wall_s']=time.monotonic()-start
        save(target/'state.json',record)
        if logger.task:
            try:logger.finish(job,record,log)
            except Exception:traceback.print_exc()
    print(record,flush=True)
    return record['status']=='done'
if __name__=='__main__':
    jobs=load(dst/'jobs.json')
    with (r/'.gpu-estimator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while jobs:
            ds,mode=jobs.pop(0)
            target=dst/(ds+'-'+mode)
            if (dst/'stop').exists() or left()<200:break
            if ds in ('winter','summer') and not (dst.parent/'geometry-right'/(ds+'.ready')).exists():
                jobs.append((ds,mode))
                if all(c in ('winter','summer') and not (dst.parent/'geometry-right'/(c+'.ready')).exists() for c,m in jobs):time.sleep(30)
                continue
            assert shutil.disk_usage(dst).free>512*2**20 and shutil.disk_usage('/dev/shm').free>410*2**20
            if (target/'state.json').exists() and load(target/'state.json')['status']=='done':continue
            target.mkdir()
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='twig-weight-') as tmp:
                if not run(ds,mode,target,Path(tmp)) and mode not in ('ct3','l2'):break
    print('finished',flush=True)
