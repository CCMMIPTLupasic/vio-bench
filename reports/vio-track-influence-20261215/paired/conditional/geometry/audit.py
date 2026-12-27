"""Audit geometry-aware track suppression with identical clocks and sources."""
import sys,io,json,zipfile,hashlib,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
d=Path(__file__).absolute().parent
sys.path.insert(0,str(d.parent))
from analyze import measure,write_csv,synchronized,CASES
from effects import blocks
from endpoint import endpoint
from tools.track_influence.conditional import combine
from info import soften

def losses(p,gt,lever):
    i,j,y=synchronized(p[:,0],gt)
    x=p[:,1:4]+Rotation.from_quat(p[:,4:8]).apply(lever)
    return p[i,0],abs(np.linalg.norm(x[j]-x[i],axis=1)-y)

def summarize(trace,mode):
    t,ratio,mass,a=np.array(trace,dtype=float).T
    assert len(a) and np.all((0<=a)&(a<=1)) and (np.diff(t)>=0).all()
    ok=np.isfinite(ratio)
    weak=np.where(ok,ratio,0)
    if mode in ('geometry','mass','sparse'):
        expected=[soften(e) for e in (mass if mode=='mass' else ratio)]
        np.testing.assert_allclose(a,expected,rtol=0,atol=1.e-10)
    bound=(1-a)*weak+a
    if mode!='mass':assert np.min(bound)>=.90-1.e-6
    skipped=~np.isfinite(mass) if mode=='sparse' else np.zeros(len(a),bool)
    return dict(steps=len(a),checked=float(np.mean(~skipped)),protected=float(np.mean((a>0)&(~skipped))),mean_alpha=float(np.mean(a)),
        full_soft=float(np.mean(a==1)),degenerate=int(sum((~ok)&(~skipped))),
        low_mass=float(np.mean(mass<.9)),weak_direction=float(np.mean(ratio<.9)),
        missed_weak=float(np.mean((mass>=.9)&(ratio<.9))),lower_bound_min=float(bound.min()),
        p05_ratio=float(np.nanpercentile(ratio,5)) if ok.any() else '',p50_ratio=float(np.nanmedian(ratio)) if ok.any() else '')

def run(archive,complete=True):
    rows=[];path={};clock={};repeats={};errors={};diag=[];failed=[]
    with (d.parent/'summary.csv').open() as f:
        baseline={v['ds']:v for v in csv.DictReader(f) if v['variant']=='full'}
    for file,keep in [(d.parent/'final.zip',['shared']),(d.parent/'threshold/runs.zip',['gate85']),(archive,None)]:
        with zipfile.ZipFile(file) as z:
            assert z.testzip() is None
            for key in z.namelist():
                if not key.endswith('/state.json'):continue
                meta=json.loads(z.read(key))
                ds,m=meta['ds'],meta['variant']
                if keep and m not in keep:continue
                if meta['status']=='failed':failed.append(key);continue
                assert meta['status']=='done'
                h=key.rsplit('/',1)[0]+'/'
                def read(k):return np.loadtxt(io.BytesIO(z.read(h+k+'.txt')))
                p,a,b=map(read,['live','groups','pooled'])
                for s in (a,b):np.testing.assert_array_equal(p[:,[0,8]],s[:,[0,8]])
                np.testing.assert_allclose(a,clock.setdefault(ds,a),rtol=0,atol=2.e-8)
                np.testing.assert_allclose(p[:,:8],combine(a[:,:8],b[:,:8],'body'),rtol=0,atol=2.e-8)
                e=endpoint(a[:,:8],b[:,:8])
                profile=json.loads(z.read(h+'result.json'))
                assert profile['profile']['stereo_calls']>=meta['n']
                assert len(p)==meta['poses']
                cfg=json.loads(z.read(h+'protocol.json'))
                with zipfile.ZipFile(d.parent/(h.split('/')[0]+'.zip')) as code:
                    for part,name in [('solver','pose_pass.py'),('hook','hook.py')]:
                        assert cfg[part]==hashlib.sha256(code.read(name)).hexdigest()
                    with np.load(io.BytesIO(code.read(ds+'.npz'))) as data:
                        gt,lever=data['gt'],data['lever']
                v=measure(p,gt,lever)
                assert abs(v['ape_m']-meta['APE'])<1e-7
                st=profile['summary']['shared']
                assert st['secondary']['emitted']==len(p)
                out=dict(ds=ds,variant=m,poses=len(p),paired=v['matches'],ape_m=v['ape_m'],end_ape_m=measure(e,gt,lever)['ape_m'],
                    length_mm=1000*v['mean_2s'],length_p95_mm=1000*v['p95_2s'],b_ape_m=measure(b,gt,lever)['ape_m'],fps=meta['fps'],hz=float(baseline[ds]['hz']),peak_mib=meta['peak'],task=meta['task'])
                if not keep:
                    assert len(st['trace'])==st['steps']
                    diag.append(dict(ds=ds,variant=m,**summarize(st['trace'],m)))
                    print(ds,m,*[round(out[k],5) for k in ('ape_m','length_mm','fps')],*[round(diag[-1][k],4) if diag[-1][k]!='' else '' for k in ('protected','mean_alpha','missed_weak','p05_ratio')])
                assert (ds,m) not in path
                path[ds,m]=out
                errors[ds,m]=losses(p,gt,lever)
                rows.append(out)
    pair=[];summary=[]
    for ds in CASES:
        if complete:assert all((ds,k) in path for k in ('shared','gate85','geometry','mass','sparse'))
        for m in ['geometry','mass','sparse']:
            if (ds,m) not in path:continue
            for k in ['shared','gate85','mass','geometry']:
                if (ds,k) not in path or k==m:continue
                t,x=errors[ds,k];t1,y=errors[ds,m]
                np.testing.assert_array_equal(t,t1)
                pair.append(dict(ds=ds,control=k,variant=m,ape_gain_mm=1000*(path[ds,k]['ape_m']-path[ds,m]['ape_m']),**blocks(t,x-y)))
        if all((ds,k) in path for k in ('shared','gate85','geometry','mass','sparse')):
            r=dict(ds=ds,balanced_m=float(baseline[ds]['ape_m']))
            for k in ('shared','gate85','mass','geometry','sparse'):
                for dst,source in (('ape_m','ape_m'),('length_mm','length_mm'),('end_m','end_ape_m'),('fps','fps')):
                    r[k+'_'+dst]=path[ds,k][source]
            summary.append(r)
    print('failed',failed)
    write_csv(d/'results.csv',rows)
    write_csv(d/'diagnostics.csv',diag)
    write_csv(d/'comparisons.csv',pair)
    write_csv(d/'summary.csv',summary)
if __name__=='__main__':run(d/sys.argv[1],len(sys.argv)==2)
