"""Recompute the reported metrics from the raw GPU output."""
from pathlib import Path
import numpy as np
from tools.native_joint.online_metrics import audit
import json,zipfile,io,csv,sys
def execute(snapshot,records,dest,prefix=''):
    z=zipfile.ZipFile(snapshot)
    assert z.testzip() is None
    rows=[];clocks={};comparisons=[]
    for f in z.namelist():
        if not f.endswith('/result.json'):continue
        parent=f.rsplit('/',1)[0]+'/'
        j=json.loads(z.read(f))
        raw=j['record'];n=raw['ds']
        a=j['profile'];params=a['parameters'];tuning=params['stream_tuning']
        if raw['variant'].endswith('-capture'):continue
        k=raw['variant'][6:].removesuffix('-pace')
        assert params['points']==100 and params['window']==10 and params['iterations']==4 and params['ba_iterations']==2 and a['anchor_lag']==14
        assert tuning['velocity_window']==(k!='turn-check') and tuning['tilt_observer']==(k in ('observer','continuity')) and tuning.get('scale_continuity',False)==(k=='continuity')
        assert (n in ['grass1','grass2','rough'])==(a.get('stereo_calls',0)==0)
        if 'stereo_calls' in a:assert a['stereo_calls']>=raw['n']
        def data(name):return io.BytesIO(z.read(parent+name))
        arrival=np.load(data('arrival.npy'));p=np.loadtxt(data('live.txt'))
        if n not in clocks:clocks[n]=p[:,0]
        np.testing.assert_array_equal(clocks[n],p[:,0])
        gtfile=Path(records)/(n+'.npz')
        with np.load(gtfile if gtfile.exists() else io.BytesIO(z.read(f'extra/{n}/{n}.npz'))) as g:
            x=audit(arrival,p,paced=a['paced'],preview=np.loadtxt(data('preview.txt')) if a['paced'] else None,gt=g['gt'],lever=g['lever'])
        assert len(p)==raw['poses'] and x['matched']==raw['matches'] and raw['n']==len(arrival)
        np.testing.assert_allclose(x['ape_rmse_m'],raw['APE'],atol=1.e-7,rtol=0.)
        rows.append(dict(ds=n,profile=k,mode='paced' if a['paced'] else 'max',frames=raw['n'],poses=len(p),paired=x['matched'],ape=raw['APE'],input_hz=x['input_hz'],fps=x.get('stream_fps',''),peak_mib=a['peak_allocated_mib'],reserved_mib=a['peak_reserved_mib'],seconds=x['stream_seconds'],task=raw['task']))
        if a['paced']:
            u=x['preview']
            comparisons.append(dict(ds=n,p50=x['delay_ms']['p50'],p95=x['delay_ms']['p95'],worst=x['delay_ms']['max'],fifo=a['peak_fifo'],queue=x['queue_ms']['p95'],first_s=x['first_result_s'],provisional=u['emitted'],missing=u['gaps_after_first'],p95_prediction=u['delay_ms']['p95'],horizon_ms=u['horizon_ms']['p95'],ape_prediction=u['ape_rmse_m'],ape_confirmed=u['confirmed']['ape_rmse_m'],ape_hold=u['hold']['ape_rmse_m'],jump95=u['corrections']['prediction']['position_m']['p95']))
    for name,q in [('gpu.csv',rows),('latency.csv',comparisons)]:
        if not q:continue
        with (Path(dest)/(prefix+name)).open('w') as fout:
            w=csv.DictWriter(fout,q[0]);w.writeheader();w.writerows(sorted(q,key=lambda u:(u['ds'],u.get('mode',''),u.get('profile',''))))
    for n in clocks:
        print(n,*[(x['profile'],round(x['ape'],4),round(x['fps'],2),round(x['peak_mib'])) for x in rows if x['ds']==n and x['mode']=='max'])
def compare(baseline,other):
    with zipfile.ZipFile(baseline) as z,zipfile.ZipFile(other) as w:
        for name in w.namelist():
            if name.endswith('live.txt'):
                prev=name.replace('singlecontinuity','singleobserver')
                a=np.loadtxt(io.BytesIO(z.read(prev)));b=np.loadtxt(io.BytesIO(w.read(name)))
                np.testing.assert_array_equal(a[:,0],b[:,0])
            elif name.endswith('.npz'):
                with np.load(io.BytesIO(z.read(name))) as a,np.load(io.BytesIO(w.read(name))) as b:
                    for key in a.files:np.testing.assert_array_equal(a[key],b[key])
            elif name.endswith('-input.json') and 'cam_hashes' in json.loads(z.read(name)):
                a=json.loads(z.read(name));b=json.loads(w.read(name))
                for key in ('imu_sha256','gt_sha256','cam_hashes'):assert a[key]==b[key],name
if __name__=='__main__':
    execute(*sys.argv[1:])
    if len(sys.argv)>4:compare(Path(sys.argv[3])/'runs.zip',sys.argv[1])
