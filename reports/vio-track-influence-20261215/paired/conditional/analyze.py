"""Recompute every pose score, test the matching conditions and log the solver costs."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import csv,hashlib,io,json,sys,zipfile
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/'vio-track-influence'))
from tools.track_influence.trajectories import errors,matches
from tools.track_influence.study import write_csv
from tools.track_influence.paired import CASES

def sha(x):return hashlib.sha256(x).hexdigest()

def synchronized(t,gt,seconds=2.):
    # For every possible start find the nearest camera timestamp to t+seconds.
    idx=np.searchsorted(t,t+seconds)
    b=idx.clip(0,len(t)-1)
    a=(idx-1).clip(0,len(t)-1)
    b=np.where(abs(t[a]-t-seconds)<=abs(t[b]-t-seconds),a,b)
    g=gt[:,0]
    j=np.searchsorted(g,t).clip(1,len(g)-1)
    ok=(t>=g[0])&(t<=g[-1])&(g[j]-g[j-1]<=.6)
    i=np.where(ok&ok[b]&(abs(t[b]-t-seconds)<.3)&(idx<len(t)))[0]
    b=b[i]
    assert len(i)>0
    ref=np.stack([np.interp(t,g,v) for v in gt[:,1:4].T],axis=1)
    return i,b,np.linalg.norm(ref[b]-ref[i],axis=1)

def measure(p,gt,lever):
    t=p[:,0]
    a,b,length=synchronized(t,gt)
    z=p[:,1:4]+Rotation.from_quat(p[:,4:8]).apply(lever)
    err=np.abs(np.linalg.norm(z[b]-z[a],axis=1)-length)
    return dict(**errors(p,gt,lever),interp_steps=len(err),mean_2s=float(err.mean()),median_2s=float(np.median(err)),p95_2s=float(np.percentile(err,95)))

def read_poses(z,folder):
    p=np.loadtxt(io.BytesIO(z.read(folder+'live.txt')))
    assert p.shape[1]==10 and np.isfinite(p).all() and (np.diff(p[:,0])>0).all()
    return p

def evaluate(path):
    out={};jobs=[];failed=[];refs={};times={};datasets=[];traces={}
    for file in [here.parent/'measurements.zip',path]:
        with zipfile.ZipFile(file) as z:
            assert z.testzip() is None
            for key in sorted(z.namelist()):
                if not key.endswith('/state.json'):continue
                meta=json.loads(z.read(key))
                ds,mode=meta['ds'],meta['variant']
                if path!=file and mode not in ('groups','full'):continue
                if meta['status']!='done':failed.append(meta['name']);continue
                folder=key[:-len('state.json')]
                info=json.loads(z.read(folder+'result.json'))
                profile=info['profile']
                assert profile['stereo_calls']>=meta['n']
                p=read_poses(z,folder)
                assert len(p)==meta['poses']
                np.testing.assert_array_equal(times.setdefault(ds,p[:,0]),p[:,0])
                t=np.load(io.BytesIO(z.read(folder+'arrival.npy')))
                assert t.shape==(meta['n'],4)
                np.testing.assert_allclose(p[:,0],t[-len(p):,0],rtol=0,atol=2e-6)
                assert np.all(p[:,8]>=np.arange(len(t)-len(p),len(t))) and np.all(p[:,8]<len(t))
                spans=p[:,9]-t[len(t)-len(p):,2]
                if ds not in refs:
                    with np.load(here.parents[2]/'vio-window-study-20261212'/(ds+'.npz')) as ref:
                        refs[ds]=ref['gt'],ref['lever']
                gt,lever=refs[ds]
                vals=measure(p,gt,lever)
                assert abs(vals['ape_m']-meta['APE'])<1e-7
                record=dict(ds=ds,variant=mode,poses=len(p),inputs=len(t),fps=meta['fps'],p95_compute_ms=meta['p95_ms'],peak_mib=meta['peak'],reserve_mib=meta['reserve'],task=meta['task'])
                if path==file:
                    protocol=json.loads(z.read(folder+'protocol.json'))
                    with zipfile.ZipFile(here/(key.split('/')[0]+'.zip')) as code:
                        assert protocol['solver']==sha(code.read('pose_pass.py'))
                        assert protocol['hook']==sha(code.read('hook.py'))
                    if mode.startswith('shared'):
                        summary=info['summary']['shared']
                        assert summary['steps']>0 and summary['secondary']['emitted']==len(p)
                        record['dual_ba']=summary['steps']
                    else:
                        summary=info['summary']['conditional']
                        assert summary['outputs']==len(p) and summary['steps']>0
                        record.update(summary)
                    datasets.append(ds)
                jobs.append(record)
                def score(name,value):
                    assert (ds,name) not in out
                    vec=value[:,1:4]-p[:,1:4]
                    mag=np.linalg.norm(np.diff(vec,axis=0),axis=1)
                    out[ds,name]=dict(ds=ds,variant=name,**measure(value,gt,lever),p95_increment=float(np.percentile(mag,95)),max_increment=float(mag.max()))
                    traces[ds,name]=value[:,:8]
                if mode.startswith('shared'):
                    from tools.track_influence.conditional import combine
                    a,b=[np.loadtxt(io.BytesIO(z.read(folder+part+'.txt'))) for part in ('groups','pooled')]
                    for v in (a,b):
                        np.testing.assert_array_equal(p[:,[0,8]],v[:,[0,8]])
                    np.testing.assert_allclose(combine(a[:,:8],b[:,:8],"body"),p[:,:8],atol=2e-8,rtol=0)
                    score(mode+'-a',a)
                    score(mode+'-b',b)
                if mode not in ('diagnostic','placebo'):
                    score(mode,p)
                    continue
                score('base' if mode=='diagnostic' else 'placebo-base',p)
                with np.load(io.BytesIO(z.read(folder+'conditional.npz'))) as f:
                    from rolling import stream_offsets
                    trigger=p[:,8].astype(int)
                    frames=np.arange(trigger[-1]-len(p)+1,trigger[-1]+1)
                    for name in sorted(f.files):
                        if '-delay' not in name:
                            stack=np.stack([f[name+suffix] for suffix in ('','-delay2','-delay4','-delay6')])
                            x=p.copy()
                            x[:,1:4]+=stream_offsets(stack,trigger,frames,tail=False)
                            score('local-'+name,x)

                        assert np.isfinite(f[name]).all() and f[name].shape==(len(p),3)
                        x=p.copy()
                        x[:,1:4]+=f[name]
                        score(name,x)
    rows=list(out.values())
    write_csv(here/'metrics.csv',rows)
    (here/'audit.json').write_text(json.dumps(dict(records=rows,jobs=jobs,failed=failed),indent=2,allow_nan=False))
    np.savez_compressed(here/'poses.npz',**{ds+'_'+key:v for (ds,key),v in traces.items() if ds in datasets})
    for ds in sorted(set(datasets)):
        print(ds)
        for key in ('full','base','local-unit-schur','local-pooled-schur','bounded','shared','local-own'):
            if (ds,key) not in out:continue
            def values(s):
                m=out[ds,key+s];return np.round([m['ape_m'],m['mean_2s'],m['max_increment']],5).tolist()
            print(key,values(''),[values('-delay'+str(n))[0] for n in (2,4,6)] if (ds,key+'-delay2') in out else '')
    return out,jobs

if __name__=='__main__':evaluate(here/sys.argv[1])
