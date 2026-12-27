from pathlib import Path
import sys,os,runpy,json,time,torch,numpy as np
tmp=Path(os.environ['ONLINE_TMP'])
s=json.loads(os.environ['ONLINE_SPEC'])
torch.cuda.set_per_process_memory_fraction(4096*2**20/torch.cuda.get_device_properties(0).total_memory,device=0)
sys.argv=sys.argv[1:]
entry=Path(sys.argv[0])
f=entry.parent/('shared.py' if entry.name=='entry.py' else 'late-entry.py')
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(1,str(entry.parent))
counters=dict(fresh=0,images=0,passes=0)
clock=[]
def configure(slam):
 from cotracker.models.core.model_utils import bilinear_sampler
 core=slam.network.model
 print(type(core),slam.cfg.slam.backward_tracking)
 counters['backward']=bool(slam.cfg.slam.backward_tracking)
 from tools.native_joint.online_tracker import install
 global encoder
 encoder=install(slam,iterations=s['it'],backward=not s.get('single'),triton=s.get('triton',False),fused=s.get('sdpa',False))
 print(slam.cfg.slam.OPTIMIZATION_WINDOW,slam.cfg.slam.num_init)
 if s.get('profile'):
  import cProfile
  global pr
  pr=cProfile.Profile()
 if s.get('triton'):
  from tools.native_joint.corr_sampler import sample
  from tools.native_joint.online_tracker import spatial
  with torch.inference_mode():
   g=torch.Generator(device='cuda').manual_seed(7)
   x=torch.randn(12,48,64,128,device='cuda',dtype=torch.float16,generator=g)
   pts=torch.randn(12,133,2,device='cuda',generator=g)*32+22
   a=sample(x,pts,3)
   b=spatial(3)(x.permute(0,3,1,2).unsqueeze(0).float(),pts)
   counters['sampler_max']=float((a.float()-b).abs().max())
   torch.testing.assert_close(a.float(),b,rtol=.001,atol=.001)
 if s.get('window'):
  slam.S_slam=slam.S=slam.cfg.slam.S_slam=s['window']

def tick():
 if s.get('profile'):
  if len(clock)==50:pr.enable()
  if len(clock)==90:
   import pstats
   pr.disable()
   with (tmp/'stats.txt').open('w')as stream:
    stats=pstats.Stats(pr,stream=stream).strip_dirs()
    stats.sort_stats('cumulative').print_stats(90)
    stats.sort_stats('tottime').print_stats(65)
 torch.cuda.synchronize()
 clock.append(time.perf_counter())
 if len(clock)%100==0:print('at',len(clock),round(clock[-1]-clock[0],3))
sys.modules["observer"]=sys.modules["__main__"]
u=f.read_text()
live=s.get('live')
if live:
 if s.get('capture',False):
  from tools.native_joint.streaming import CourseStream
  saved=CourseStream.advance
  trace={'native':[],'projected':[],'edges':[],'pairs':[],'updates':[]}
  def grab(self,native,projected,image):
   idx=len(trace['native'])
   count=self.model.count
   n=self.count
   value=saved(self,native,projected,image)
   trace["course"].append(value[0].copy())
   trace['native'].append(native.copy())
   trace['projected'].append(projected.copy())
   if self.model.count>count:
    trace['edges'].append((idx,len(self.model.rates)))
    trace['pairs']=np.column_stack([self.model.rates,np.asarray(self.model.errors).reshape(-1,3)])
   if n!=self.count:trace['updates'].append([idx,*self.bias])
   trace['K']=self.K if hasattr(self,'K') else self.model.K
   trace['T']=self.T
   return value
  CourseStream.advance=grab
  from tools.native_joint.anchor_stream import Anchor
  trace.update(head=[], settled=[], at=[], course=[])
  apply_anchor=Anchor.apply
  update_anchor=Anchor.update
  def apply(self,rows):
   if len(rows):
    trace['head'].extend(rows.copy())
    trace['at'].extend([self.time]*len(rows))
   return apply_anchor(self,rows)
  def update(self,original,corrected):
   trace['settled'].append(corrected.copy())
   return update_anchor(self,original,corrected)
  Anchor.apply=apply
  Anchor.update=update
 from tools.native_joint.prepare_online import instrument
 u=instrument(u,late='late' in f.name)
 opts=dict(config=os.environ['ONLINE_CFG'],iterations=s['it'],backward=not s.get('single'),triton=s.get('triton',False),fused=s.get('sdpa',False),lag=s.get('lag',0),pace=s.get('pace',False),window=s.get('window',12),first_estimate=s.get('first',False),anchor_lag=s.get('anchor',0))
 if 'late' in f.name:opts.update(start_time=4.08-1e-9)
 os.environ['VIO_ONLINE']=json.dumps(opts)
else:
 u=u.replace('rgbd_preflight = rgbd.validate_all(rgbd_rows)', 'rgbd_preflight = dict(validation="per-frame hashes during load", frames=len(rgbd_rows))')
 u=u.replace('component.forward = timed(component.forward, key)','pass')
 u=u.replace('    n_fp8 = 0','    import observer as experiment\n    experiment.configure(slam)\n    n_fp8 = 0')
 u=u.replace('    for k in range(processing_count):','    for k in range(processing_count):\n        experiment.tick()')
 assert 'experiment.configure' in u
if s.get('cli'):
 import hook
 hook.install(os.environ['ABLATE'])
 from tools.native_joint.run_online import main
 old=sys.argv[:];flags=old[1:]
 def take(k):
  idx=flags.index(k)
  v=flags[idx+1];del flags[idx:idx+2]
  return v
 out=take('--out')
 for key in ['--ba-iters','--patches','--select','--tracker','--image-channels','--gyro-bias-ba-config','--joint-measurement-config']:
  if key in flags:take(key)
 sys.argv=['run_online','--entry',str(entry),'--gyro-config',opts['config'],'--measurement-config',str(Path.home()/'vb/joint-native-packet-20261212/measurement.json'),'--out',out,'--iterations',str(s['it']),'--window',str(opts['window']),'--patches',str(s['p']),'--ba-iters',str(s['ba'])]
 for arg,on in [('--pace',opts['pace']),('--first-estimate',opts['first_estimate']),('--backward',opts['backward']),('--torch-sampler',not opts['triton'])]:
  if on:sys.argv.append(arg)
 if s.get('stereo'):
  root=Path(flags[flags.index('--asl')+1])
  if s['ds'] in ('summer','winter'):
   right=Path((Path(__file__).parent.parent/'geometry-right'/(s['ds']+'.ready')).read_text())
  else:right=Path(json.loads((root/'depth-manifest.json').read_text())['source']['asl'])/'mav0/cam1/data'
  sys.argv+=['--right',str(right)]
 if s.get('profile_name'):
  prof=s['profile_name']
  from tools.native_joint.run_online import parameters
  assert parameters(prof,{})==dict(iterations=s['it'],window=opts['window'],patches=s['p'],ba_iters=s['ba'],backward=opts['backward'],anchor_lag=opts['anchor_lag'])
  sys.argv=sys.argv[:sys.argv.index('--iterations')]+['--profile',prof]
  if opts['pace']:sys.argv.append('--pace')
  if s.get('stereo'):sys.argv+=['--right',str(right)]
 else:sys.argv+=['--anchor-lag',str(opts['anchor_lag'])]
 if s.get('prefetch'):sys.argv+=['--stereo-prefetch',str(s['prefetch'])]
 sys.argv+=['--']+flags
 main()
 sys.argv=old
else:
 patch=tmp/f.name;patch.write_text(u)
 v=entry.read_text().replace('here/"shared.py"',repr(str(patch))).replace("H/'late-entry.py'",repr(str(patch)))
 exec(compile(v,str(entry),'exec'),dict(__name__='__main__',__file__=str(entry)))
if live:
 out=Path(sys.argv[sys.argv.index('--out')+1])
 if s.get('capture'):np.savez_compressed(tmp/'trace.npz',**trace)
 times=np.load(out/'arrival.npy')
 clock=times[:,2]
 d=(times[:,3]-times[:,2])[40:]
 counters=json.loads((out/'online.json').read_text())
 counters.pop('gpu',None)
 counters.update(stream_wall=float(times[-1,3]-times[0,2]))
else:
 tick()
 counters.update(fresh=encoder.encoded,images=encoder.requested)
 d=np.diff(clock)[30:-1].reshape(-1)
profile=dict(ms=round(float(d.mean()*1000),3),p95=round(float(np.percentile(d,95)*1000),3),peak=round(torch.cuda.max_memory_allocated()/2**20),reserve=round(torch.cuda.max_memory_reserved()/2**20),**counters)
(tmp/'profile.json').write_text(json.dumps(profile))
np.savez(tmp/'timing.npz',clock=clock)
