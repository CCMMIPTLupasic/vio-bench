from pathlib import Path
import subprocess,sys,os,time,shutil,fcntl,json,zipfile,io,traceback,tempfile,datetime
r=Path.home()/'vb'
root=r/'balanced-20261213'
cross=r/'joint-revision-cross-20261212'
base=r/'joint-native-packet-20261212'
py='/home/andreyostanin/mamba/envs/leap/bin/python'
def load(p):return json.loads(p.read_text())
def left():return int(datetime.datetime(2026,12,13,13,5,tzinfo=datetime.timezone.utc).timestamp()-time.time())
if sys.argv[-1]!='process':
 with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read()))as z:
  config=json.loads(z.read('config.json'))
  assert config['id'].isalnum() and left()>50
  dst=root/config['id'];dst.mkdir(parents=True)
  assert all(f.endswith(('.py','.json')) and '..' not in f and not f.startswith('/') for f in z.namelist());z.extractall(dst)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',LD_LIBRARY_PATH=str(r/'track-geometry-20261211-090236/driver-libs'),PYTHONPATH=str(base/'runtime')+':'+str(r/'m3ed-tight-gyro-gpu-20261208/deps')+':'+str(r/'leapvo'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 proc=subprocess.Popen(['timeout','-k','5',str(left()),'python3','launch.py','process'],env=env,cwd=dst,stdin=subprocess.DEVNULL,stdout=(dst/'log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
 print(proc.pid,dst,left())
 raise SystemExit
dst=Path.cwd()
def arg(cmd,k,v):
 if k in cmd:cmd[cmd.index(k)+1]=str(v)
 else:cmd.extend([k,str(v)])
def run(spec,tmp,target):
 ds=spec['ds']
 old=r/('talk-live-v3' if ds=='m3ed' else 'talk-live-v2')/ds
 c=load(old/'plan.json')['cases'][0]
 cmd=load(old/'command.json')
 env=dict(os.environ);env.update(c['extra_env'])
 if ds=='m3ed':
  env['PYTHONPATH']=env['PYTHONPATH'].replace(str(cross/'late'),str(old/'late')).replace(str(base/'late'),str(old/'late'))
  env['VIO_JOINT_MEASUREMENT_CONFIG']=str(base/'measurement.json')
 if ds=='rosario':env['PYTHONPATH']=str(base/'runtime')+':'+str(cross/'late')+':'+env['PYTHONPATH']
 n=spec['n'] or next(x['frames'] for x in load(cross/'plan.json')['cases'] if x['dataset']==ds)
 out=tmp/'vo'
 env.update(ONLINE_SPEC=json.dumps(spec),ONLINE_TMP=str(tmp),ONLINE_ROOT=str(dst))
 cmd[1]=str(dst/'start.py')
 if spec.get('live'):
  env.update(ONLINE_CFG=c['config'],OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  cmd.remove('--save-front-cache')
 for k,v in [('--max-frames',n),('--out',out),('--ba-iters',spec['ba']),('--patches',spec['p'])]:arg(cmd,k,v)
 print(target.name,'started',n,round(time.time()),flush=True)
 with open(r/'.gpu-estimator.lock','a')as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
  start=time.monotonic()
  with (tmp/'log').open('w')as stream:subprocess.run(cmd,cwd=base,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=min(left()-10,90+n*.7))
  elapsed=time.monotonic()-start
 a=load(out/'run_stats.json')
 profile=load(tmp/'profile.json')
 assert a['tracker']=='cotracker3' and a['select']=='superpoint' and a['t_net_s']>0 and a['frames']==n
 cache=out/'track_cache'
 count=len(list(cache.glob('frame_*.npz')))
 assert count>0 or spec.get('live')
 data=dict(spec=spec,ds=ds,frames=n,graph_wall=elapsed,calls=count,**profile,**{k:a.get(k) for k in ['t_net_s','wall_s','t_ba_s','max_mem_gb','tracker','select','gpu','ba_iters']})
 def write():
  (target/'result.json').write_text(json.dumps(data))
  for f in ['profile.json','timing.npz','events.json','live.txt','stats.txt','trace.npz']:
   if (tmp/f).exists():shutil.copyfile(tmp/f,target/f)
 write()
 print('GPU',target.name,round(elapsed,2),round(a['t_net_s']/n*1000,2),round(a['t_ba_s']/n*1000,2),profile)
 if spec.get('live'):
  shutil.copyfile(out/'online.txt',target/'live.txt')
  shutil.copyfile(out/'arrival.npy',target/'arrival.npy')
  if (out/'preview.txt').exists():shutil.copyfile(out/'preview.txt',target/'preview.txt')
  data.update(elapsed=elapsed,fps=n/elapsed,poses=data['emitted'])
  assert data['emitted']==(n-34 if ds=='m3ed' else n)
  write()
  print('DONE',target.name,data['poses'],round(data['fps'],3))
  return
 c['frames']=n
 arg(c['argv'],'--cache-in',cache)
 arg(c['argv'],'--patches',spec['p'])
 plan=tmp/'plan.json';plan.write_text(json.dumps(dict(cases=[c])))
 for k in ['runtime','late']:(tmp/k).symlink_to(cross/k,target_is_directory=True)
 cpu=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH='')
 call=[py,'-m','tools.native_joint.run_course','--plan',str(plan),'--dataset',ds,'--native',str(out/c['trajectory']),'--project-into',str(tmp/'first'),'--out',str(tmp/'second'),'--joint-packet','--packet-anchor-m','5','--packet-workers','4','--packet-cross-track-px','1.2','--tilt-speed-mps','2','--tilt-span-s','5']
 with (tmp/'post.log').open('w')as stream:subprocess.run(call,cwd=dst,env=cpu,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=65+n*.08)
 data['elapsed']=time.monotonic()-start;data['fps']=n/data['elapsed']
 data['poses']=len((tmp/'second/traj_tum.txt').read_text().splitlines())
 shutil.copyfile(tmp/'second/traj_tum.txt',target/'traj.txt')
 write();print('DONE',target.name,data['poses'],round(data['fps'],3))
config=load(dst/'config.json')
if config.get('after'):
 d=root/config['after']
 while 'finished' not in (d/'log').read_text():time.sleep(3)
for i,spec in enumerate(config['runs']):
 if left()<55 or (dst/'stop').exists():break
 target=dst/('%02d'%i+spec['ds']);target.mkdir()
 assert shutil.disk_usage(dst).free>245*2**20 and shutil.disk_usage('/dev/shm').free>410*2**20
 with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='vb-online-')as tmp:
  try:run(spec,Path(tmp),target)
  except Exception as e:
   traceback.print_tb(e.__traceback__);print(type(e).__name__,target.name,flush=True)
   for log in ['log','post.log']:
    p=Path(tmp)/log
    if p.is_file():print(p.read_text()[-1150:])
   if isinstance(e,(AssertionError,BlockingIOError)) or (i==0 and not (target/'result.json').exists()):break
print('finished')
