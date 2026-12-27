"""Cross-check paired pose clocks, APE, baseline configuration and the source of each gyro update."""
import sys,hashlib,io,json,csv,zipfile
import numpy as np
from pathlib import Path
from analyze_run import metrics,align,pairs
from scipy.spatial.transform import Rotation
def read(z,f):
    return np.loadtxt(io.BytesIO(z.read(f)))
def get(z,d,p):
    a=metrics(z,p+'state.json')
    q=read(z,p+'live.txt')
    g=np.load(io.BytesIO(z.read(p.split('/')[0]+'/'+d+'.npz')))
    gt=g['gt']
    j,i=pairs(q[:,0],gt)
    pos=q[j,1:4]+Rotation.from_quat(q[j,4:8]).apply(g['lever'])
    error=np.linalg.norm(align(pos,gt[i,1:4])-gt[i,1:4],axis=1)
    ix=(q[j,0]-q[j[0],0]).searchsorted(q[j,0]-q[j[0],0]+2)
    s=np.flatnonzero(ix<len(i))
    u=ix[s]
    ok=(q[j[u],0]-q[j[s],0])<2.30
    s,u=s[ok],u[ok]
    diff=abs(np.linalg.norm(pos[u]-pos[s],axis=1)-np.linalg.norm(gt[i[u],1:4]-gt[i[s],1:4],axis=1))
    P=align(pos,gt[i,1:4])
    v=P[u]-P[s]
    w=gt[i[u],1:4]-gt[i[s],1:4]
    valid=np.linalg.norm(w,axis=1)>.50
    angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(v,w),axis=1),np.sum(v*w,axis=1)))
    angle[np.linalg.norm(v,axis=1)<1.e-7]=180.
    a.update(angle_n=int(valid.sum()),direction_median=float(np.median(angle[valid])),direction_p90=float(np.percentile(angle[valid],90)),vector_mae=float(np.linalg.norm(v-w,axis=1).mean()))
    a.update(matches=len(j),max_position_m=float(error.max()),length_2s_mae=float(np.mean(diff)))
    return a,q,gt,g['lever'],np.c_[q[j,0]-q[j[0],0],error]
def audit(path):
    rows=[];traces={}
    with zipfile.ZipFile('base.zip') as base,zipfile.ZipFile(path) as z:
        assert base.testzip() is None and z.testzip() is None
        for file in sorted(z.namelist()):
            if not file.endswith('/state.json'):continue
            log=json.loads(z.read(file))
            if log['status']!='done':continue
            d=log['ds'];p=file[:-len('state.json')];key=p.split('/')[0]
            proto=json.loads(z.read(p+'protocol.json'))
            baseline='r3/'+d+'-full/'
            cfg=json.loads(base.read(baseline+'protocol.json'))
            assert proto['config']==cfg['config'],d
            with zipfile.ZipFile(key+'.zip') as code:
                assert z.read(key+'/jobs.json')==code.read('jobs.json')
                for k,v in proto['plumbing'].items():
                    assert hashlib.sha256(code.read(k)).hexdigest()==v
            a,q,gt,lever,trace=get(z,d,p)
            b,u,ref,arm,tref=get(base,d,baseline)
            np.testing.assert_array_equal(gt,ref)
            np.testing.assert_array_equal(lever,arm)
            np.testing.assert_array_equal(q[:,[0,8]],u[:,[0,8]])
            g=read(z,p+'gyro.txt')
            assert np.all(np.isfinite(g)) and g.shape[1]==12
            assert np.all(np.diff(g[:,0])>=0)
            k=g[:,0].astype(int)-(log['n']-log['poses'])
            used=(k>=0)&(k<len(q))
            np.testing.assert_allclose(q[k[used],0],g[used,1],rtol=0.,atol=.000001)
            active=(g[:,5]>0)|(g[:,6]>0)
            a.update(base=b['APE'],baseline_task=b['task'],base_fps=b['fps'],base_length_2s_mae=b['length_2s_mae'],base_direction=b['direction_median'],base_direction_p90=b['direction_p90'],base_vector_mae=b['vector_mae'],base_max=b['max_position_m'],gain_mm=(b['APE']-a['APE'])*1000,poses=len(q),pairs=len(g),split=int(active.sum()),changed=int((g[:,11]>.001).sum()),mean_change=g[:,11].mean(),alpha_active=g[active,10].mean() if active.any() else 0.,visual_splits=int(g[:,5].sum()),gyro_splits=int(g[:,6].sum()),rot_disagreement_px=np.median(g[:,3]))
            rows.append(a)
            traces[d+'_base']=tref
            traces[d+'_'+a['variant']]=trace
            print(d,a['variant'],*[round(a[k],5) for k in ['base','APE','gain_mm','base_length_2s_mae','length_2s_mae','changed','fps']])
    if not rows:return
    assert len({(a['ds'],a['variant']) for a in rows})==len(rows)
    with open('comparison.csv','w') as stream:
        w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)
    np.savez_compressed('errors.npz',**traces)
if __name__=='__main__':audit(sys.argv[1])
