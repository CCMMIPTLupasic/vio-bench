"""Re-score the threshold checks with common timestamps, trajectory metrics and controls."""
from pathlib import Path
import numpy as np
import json,io,sys,zipfile,hashlib
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent))
from analyze import measure,write_csv,synchronized
from endpoint import endpoint
from effects import blocks
from tools.track_influence.conditional import combine
from scipy.spatial.transform import Rotation

def errors(p,gt,lever):
    i,j,y=synchronized(p[:,0],gt)
    x=p[:,1:4]+Rotation.from_quat(p[:,4:8]).apply(lever)
    return p[i,0],abs(np.linalg.norm(x[j]-x[i],axis=1)-y)

def run(archive,complete=True):
    rows=[]
    common={}
    ref={}
    scores={}
    for file in [d.parent/'final.zip',archive]:
        with zipfile.ZipFile(file) as z:
            assert z.testzip() is None
            for key in z.namelist():
                if not key.endswith('/state.json'):continue
                meta=json.loads(z.read(key))
                ds,m=meta['ds'],meta['variant']
                if ds not in ('m3ed','rosario','winter','summer','garden','park'):continue
                if file!=archive and m not in ('shared','sharedpixel','sharedperm0','sharedperm1'):continue
                head=key.rsplit('/',1)[0]+'/'
                if meta['status']=='failed':
                    assert key=='e2/winter-power8/state.json'
                    continue
                assert meta['status']=='done',meta
                def read(k):return np.loadtxt(io.BytesIO(z.read(head+k+'.txt')))
                p,a,b=map(read,['live','groups','pooled'])
                for s in (a,b):
                    np.testing.assert_array_equal(p[:,[0,8]],s[:,[0,8]])
                np.testing.assert_allclose(a,common.setdefault(ds,a),rtol=0,atol=2.e-8)
                np.testing.assert_allclose(p[:,:8],combine(a[:,:8],b[:,:8],'body'),rtol=0,atol=2.e-8)
                e=endpoint(a[:,:8],b[:,:8])
                profile=json.loads(z.read(head+'result.json'))
                assert profile['profile']['stereo_calls']>=meta['n']
                assert len(p)==meta['poses']
                cfg=json.loads(z.read(head+'protocol.json'))
                with zipfile.ZipFile(d.parent/(head.split('/')[0]+'.zip')) as code:
                    for part,name in [('solver','pose_pass.py'),('hook','hook.py')]:
                        assert cfg[part]==hashlib.sha256(code.read(name)).hexdigest()
                    with np.load(io.BytesIO(code.read(ds+'.npz'))) as data:
                        gt,lever=data['gt'],data['lever']
                v=measure(p,gt,lever)
                assert abs(v['ape_m']-meta['APE'])<1e-7
                st=profile['summary']['shared']
                assert st['secondary']['emitted']==len(p)
                out=dict(ds=ds,variant=m,poses=len(p),paired=v['matches'],ape_m=v['ape_m'],end_ape_m=measure(e,gt,lever)['ape_m'],
                    length_mm=1000*v['mean_2s'],length_p95_mm=1000*v['p95_2s'],b_ape_m=measure(b,gt,lever)['ape_m'],fps=meta['fps'],peak_mib=meta['peak'],
                    mean_q='',mean_multiplier='',below_half='',retained_mass='',task=meta['task'])
                if file==archive:
                    n,q,f,low,w,rem=st['counts']
                    assert n>0 and w>0 and 0<=rem<=w
                    out.update(mean_q=q/n,mean_multiplier=f/n,below_half=low/n,retained_mass=rem/w)
                t,loss=errors(p,gt,lever)
                scores[ds,m]=t,loss
                if m=='shared':ref[ds]=loss
                rows.append(out)
    for x in rows:
        t,loss=scores[x['ds'],x['variant']]
        x.update(blocks(t,ref[x['ds']]-loss))
        print(x['ds'],x['variant'],*[round(x[k],4) if x[k]!='' else '' for k in ('ape_m','end_ape_m','length_mm','mean_q','retained_mass','gain_mm','low_mm','high_mm')])
    if complete:
        expected=[]
        for code in ('e1','e2','e3','e5'):
            with zipfile.ZipFile(d.parent/(code+'.zip')) as z:
                expected.extend(json.loads(z.read('jobs.json')))
        assert len(rows)==len(expected)+9 and all(tuple(job) in scores for job in expected)
        contrasts=[]
        for candidate in ('power8','gate90','gate85'):
            for key in ['shared','permu8','permB8','gateA90','gateB90','gateA85','gateB85','gate85','power4','power16','power8','gate90','gate95','gate99','sharedpixel']:
                if key==candidate:continue
                t,x=scores['m3ed',key]
                t2,y=scores['m3ed',candidate]
                np.testing.assert_array_equal(t,t2)
                contrasts.append(dict(ds='m3ed',src=key,candidate=candidate,**blocks(t,x-y)))
        write_csv(d/'contrasts.csv',contrasts)
        rec={(r['ds'],r['variant']):r for r in rows}
        table=[]
        import csv
        for r in csv.DictReader((d.parent/'summary.csv').open()):
            if r['variant']!='full': continue
            ds=r['ds']
            a,b=rec[ds,'shared'],rec[ds,'power8']
            c=rec[ds,'gate90']
            g=rec[ds,'gate85']
            table.append(dict(ds=ds,gate85=g['ape_m'],gate85_step_mm=g['length_mm'],gate85_fps=g['fps'],endpoint_gate85=g['end_ape_m'],gate90=c['ape_m'],gate90_step_mm=c['length_mm'],gate90_fps=c['fps'],endpoint_gate90=c['end_ape_m'],balanced=float(r['ape_m']),q=a['ape_m'],q8=b['ape_m'],gain_mm=1000*(a['ape_m']-b['ape_m']),
                            balanced_step_mm=float(r['mean_2s_mm']),q_step_mm=a['length_mm'],q8_step_mm=b['length_mm'],step_gain_mm=a['length_mm']-b['length_mm'],
                            endpoint_q=a['end_ape_m'],endpoint_q8=b['end_ape_m'],hz=float(r['hz']),fps=b['fps']))
        write_csv(d/'transfer.csv',table)
    write_csv(d/'results.csv',rows)
if __name__=='__main__':run(d/sys.argv[1],len(sys.argv)==2)
