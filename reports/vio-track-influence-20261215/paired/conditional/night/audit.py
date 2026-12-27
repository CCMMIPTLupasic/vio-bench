"""Recompute all scores using an independent rigid alignment. Audit clocks and identical primary outputs."""
from calibration import CAL,EXTRA
from offset import OFFSET
from restart import RESTART
from labels import d,write
import numpy as np
from scipy.spatial.transform import Rotation
import csv,sys,json,zipfile,io,hashlib
sys.path.insert(0,str(d.parent))
from analyze import measure,synchronized
from effects import blocks
from endpoint import endpoint
from tools.track_influence.conditional import combine
RGBD={'grass1','grass2','rough'}
EXT=RGBD|{'sand','ponds'}

def sha(x):return hashlib.sha256(x).hexdigest()

def err(p,gt,lever):
 i,j,length=synchronized(p[:,0],gt)
 x=p[:,1:4]+Rotation.from_quat(p[:,4:8]).apply(lever)
 return p[i,0],abs(np.linalg.norm(x[j]-x[i],axis=1)-length)

def read(archive,external=False):
 old=[(d.parent.parent/'measurements.zip',['full']),(d.parent/'final.zip',['shared']),(d.parent/'threshold/runs.zip',['gate85'])]
 stamps={};base={};results=[];profiles={};out={};tasks=set();losses={};fail=[]
 for file,keep in old+[(archive,None)]:
  with zipfile.ZipFile(file) as z:
   assert z.testzip() is None
   for key in sorted(z.namelist(),key=lambda k:(int(k.split('/')[0][1:]) if k.startswith('n') and '/' in k and k.split('/')[0][1:].isdigit() else 0,'-dual' in k,k)):
    if not key.endswith('/state.json'):continue
    a=json.loads(z.read(key))
    ds,m=a['ds'],a['variant']
    if ds in EXT and not external:continue
    if keep and m not in keep:continue
    if a['status']=='failed':
     if not keep:fail.append([key,a.get('error','')])
     continue
    assert a['status']=='done'
    if m=='full':m='balanced'
    loc=key.rsplit('/',1)[0]+'/'
    batch=loc.split('/')[0]
    def data(fname):return io.BytesIO(z.read(loc+fname))
    def traj(name):return np.loadtxt(data(name+'.txt'))
    original=ds
    p=traj('live')
    if batch in EXTRA:ds=EXTRA[batch]
    if batch in OFFSET:ds=OFFSET[batch]
    cuts={**RESTART,**CAL,'n34':0,'n35':0}
    if batch in cuts:
     drop=cuts[batch]
     assert original=='m3ed' and len(p)==993 and a['n']==1027-drop
     ds=f'warm{drop:02d}'+('Cal' if batch in CAL or batch=='n35' else '')
     np.testing.assert_array_equal(p[:,0],stamps['m3ed'][:,0])
    arr=np.load(data('arrival.npy'))
    assert p.shape==(a['poses'],10) and arr.shape==(a['n'],4)
    assert np.isfinite(p).all() and np.all(np.diff(p[:,0])>0)
    np.testing.assert_array_equal(stamps.setdefault(ds,p[:,[0,8]]),p[:,[0,8]])
    assert np.all(p[:,8]>=np.arange(len(arr)-len(p),len(arr))) and np.all(p[:,8]<len(arr))
    np.testing.assert_allclose(p[:,0],arr[-len(p):,0],rtol=0,atol=2.e-6)
    profile=json.load(data('result.json'))
    cfg=json.load(data('protocol.json')) if not keep else None
    if ds not in RGBD:assert profile['profile']['stereo_calls']>=len(arr)
    else:assert 'stereo_calls' not in profile['profile']
    with zipfile.ZipFile(d/('n1.zip' if keep else batch+'.zip')) as code:
     if cfg:
      for item,k in [('hook','hook.py'),('solver','pose_pass.py')]:
       assert cfg[item]==sha(code.read(k))
      if batch in OFFSET:assert cfg['config']['offset_sha256']==sha(code.read('schedule.json'))
      assert [original,a['variant']] in json.loads(code.read('jobs.json'))
     src=z.read(batch+'/'+original+'.npz') if original in EXT else code.read(original+'.npz')
     with np.load(io.BytesIO(src)) as gtfile:
      gt,lever=gtfile['gt'],gtfile['lever']
      if original in EXT:
       np.testing.assert_allclose(gtfile['times_ns']*1.e-9,arr[:,0],atol=2.e-6,rtol=0)
       if ds in RGBD:assert len(gtfile['valid'])==len(arr)
    v=measure(p,gt,lever)
    assert abs(v['ape_m']-a['APE'])<1e-7 and a['matches']==v['matches']
    f=a['n']/(arr[-1,3]-arr[0,2])
    np.testing.assert_allclose(f,a['fps'])
    assert a['task'] not in tasks
    tasks.add(a['task'])
    hz=(len(arr)-1)/(arr[-1,0]-arr[0,0])
    row=dict(ds=ds,variant=m,batch=batch,n=len(arr),poses=len(p),paired=v['matches'],ape_m=v['ape_m'],length_mm=1000*v['mean_2s'],length_p95_mm=1000*v['p95_2s'],hz=hz,fps=f,peak_mib=a['peak'],p95_ms=a['p95_ms'],p95_lag_frames=np.percentile(p[:,8]-np.arange(len(arr)-len(p),len(arr)),95),end_ape_m='',b_ape_m='',fresh='',mean_q='',weight='',below_half='',task=a['task'],wall_s=a['wall_s'])
    row.update(first_m='',first_gap_max_m='',first_gap_deg='',first_delta_ape_mm='',transport_other_a_m='')
    if loc+'groups.txt' in z.namelist():
     u,w=traj('groups'),traj('pooled')
     for stream in (u,w):np.testing.assert_array_equal(p[:,[0,8]],stream[:,[0,8]])
     e=endpoint(u[:,:8],w[:,:8])
     if m.startswith('dual'):
      ln='balanced' if m=='dualUnit' else ('singleNormalized' if m=='dualFixed' else ('singleGuard' if m in ('dualGuard','dualSoft') else None))
      row['first_m']=measure(u,gt,lever)['ape_m']
      if (ds,ln,'p') in out:
       solo=out[ds,ln,'p']
       np.testing.assert_array_equal(u[:,[0,8]],solo[:,[0,8]])
       row['first_gap_max_m']=np.linalg.norm(u[:,1:4]-solo[:,1:4],axis=1).max()
       row['first_gap_deg']=np.degrees((Rotation.from_quat(u[:,4:8])*Rotation.from_quat(solo[:,4:8]).inv()).magnitude()).max()
       row['first_delta_ape_mm']=1000*(row['first_m']-measure(solo,gt,lever)['ape_m'])
       row['transport_other_a_m']=measure(endpoint(solo[:,:8],w[:,:8]),gt,lever)['ape_m']
      np.testing.assert_allclose(p[:,:8],e,rtol=0,atol=2.e-8)
     else:
      np.testing.assert_allclose(u,base.setdefault(ds,u),rtol=0,atol=2.e-8)
      np.testing.assert_allclose(p[:,:8],combine(u[:,:8],w[:,:8],'body'),rtol=0,atol=2.e-8)
     out[ds,m,'a']=u
     row['end_ape_m']=measure(e,gt,lever)['ape_m']
     row['b_ape_m']=measure(w,gt,lever)['ape_m']
     st=profile['summary']['shared']
     assert st['secondary']['emitted']==len(p)
     if not keep:
      n,q,factor,low,*_=st['counts']
      assert n>0
      row.update(fresh=n,mean_q=q/n,weight=factor/n,below_half=low/n)
     out[ds,m,'b']=w
    elif m=='capture':
     np.testing.assert_allclose(p[:,:9],base.setdefault(ds,p[:,:9]),rtol=0,atol=2e-8)
    intervention=(profile.get('summary') or {}).get('guard')
    row['activated']='' if not intervention else intervention['active']/intervention['updates']
    row['avg_alpha']='' if not intervention else intervention['alpha_sum']/intervention['updates']
    if not keep and 'density' in profile['summary']:
     n,q,factor,low,*_=profile['summary']['density']
     row.update(fresh=n,mean_q=q/n,weight=factor/n,below_half=low/n)
    if (ds,m) in losses:
     np.testing.assert_allclose(p[:,:9],out[ds,m,'p'][:,:9],rtol=0,atol=2e-8)
    out[ds,m,'p']=p
    out[ds,'ref','gt']=gt
    out[ds,'ref','lever']=lever
    losses[ds,m]=err(p,gt,lever)
    results.append(row)
 pairs=[]
 for ds in stamps:
  for (k,m),(t,loss) in losses.items():
   if k!=ds:continue
   for ctrl in ['balanced','shared','gate85','peergate','rayq']:
    if (ds,ctrl) not in losses or ctrl==m:continue
    time,ref=losses[ds,ctrl]
    np.testing.assert_array_equal(time,t)
    pairs.append(dict(ds=ds,variant=m,reference=ctrl,**blocks(t,ref-loss)))
 return results,pairs,out,fail

def run(name,all=False):
 rows,comparisons,out,fail=read(d/name,all)
 write('results.csv',rows)
 write('comparisons.csv',comparisons)
 (d/'failures.json').write_text(json.dumps(fail,indent=2))
 for r in rows:
  if not r['batch'].startswith('n'):continue
  print(r['ds'],r['variant'],*[round(r[k],4) if r[k]!='' else '' for k in ('ape_m','length_mm','fps','weight','end_ape_m')])
 print('audited',len(rows),'unscored',len(fail))
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'runs.zip','--all' in sys.argv)
