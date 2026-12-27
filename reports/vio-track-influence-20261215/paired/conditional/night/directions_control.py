"""Post-hoc sensitivity to random relabeling and coherent global image shifts."""
from direction import d,write,groups,fresh,margin,rotations,ray_error,estimate
from scipy.spatial.distance import cdist
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from labels import ci
import csv

def run(name):
    z=np.load(d/'labelled.npz')
    _,coef=margin(z['rows'].astype(float),z['signed'],z['rows'][:,1]<=500)
    base=list(csv.DictReader(open(d/'axis_pairs.csv')))
    base={(int(q['s']),int(q['t'])):q for q in base if q['ds']==name and q['rotation']=='gyro'}
    if name=='m3ed':
        imu=np.load(d/'m3ed-imu.npz')
        gt=np.load(d/'ref.npz')['gt']
        clock=fresh()[2]
    else:
        z=np.load(d/(name+'-labelled.npz'))
        imu=np.load(d/(name+'.npz'));gt=imu['gt']
        clock=np.load(d/(name+'-fresh.npz'))['clock']
    a=z['rows'].astype(float)
    K,T=imu['K'],imu['T']
    G,gaps=rotations(clock,K,T,imu['stamps'],imu['rates'])
    pos=np.column_stack([np.interp(clock,gt[:,0],gt[:,j]) for j in [1,2,3]])
    Q=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(clock.clip(gt[0,0],gt[-1,0]))
    center=pos+Q.apply(T[:3,3])
    cam=Q.as_matrix()@T[:3,:3]
    x=np.c_[np.ones(len(a)),np.log(a[:,1]-a[:,0]),np.log1p(100*(1-a[:,7])),np.log1p(np.linalg.norm(a[:,5:7]-a[:,3:5],axis=1))]
    sd=np.exp(np.einsum('ij,j->i',x,coef))
    rng=[np.random.default_rng(i) for i in range(16,24)]
    rows=[]
    for ids in groups(a):
        s,k=a[ids[0],:2].astype(int)
        if (s,k) not in base:continue
        row=base[s,k]
        vector=cam[k].T@(center[s]-center[k])
        unit=vector/np.linalg.norm(vector)
        src=a[ids,3:5];dst=a[ids,5:7];R=G[k].T@G[s]
        spatial=.78*np.exp(-.5*(cdist(src,src)/40.)**2)
        np.fill_diagonal(spatial,0.)
        axis=ray_error(src,dst,a[ids,7],K,R)[2]
        def error(matrix):
            v=estimate(src,dst,K,R,axis,sd[ids],matrix,'correlated')
            return np.degrees(np.arccos(min(1.,abs(unit@v))))
        vals={}
        for i,g in enumerate(rng):
            j=g.permutation(len(ids))
            vals['permutation'+str(i)]=error(spatial[np.ix_(j,j)])
        np.testing.assert_allclose(vals['permutation0'],float(row['shuffle']),atol=1.e-7)
        vals['mean_permutation']=np.mean(list(vals.values()))
        vals['global']=error(np.full_like(spatial,spatial.sum()/(len(ids)*(len(ids)-1))))
        vals['global_plus_local']=error(.5*spatial+.5*spatial.sum()/(len(ids)*(len(ids)-1)))
        for key in ('standard','diagonal','correlated','clock'):vals[key]=float(row[key])
        rows.append(vals)
    assert len(rows)==len(base)
    output=[]
    vector=lambda k:np.array([q[k] for q in rows])
    for key in rows[0]:
        if key=='clock':continue
        values=vector(key)
        gain=vector('correlated')-values
        lo,hi=ci(vector('clock'),gain)
        output.append(dict(ds=name,method=key,n=len(rows),mean=values.mean(),median=np.median(values),gain_vs_kernel=gain.mean(),lo=lo,hi=hi))
    return output
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        output=[r for v in pool.map(run,['m3ed','sand','ponds']) for r in v]
    write('direction_control.csv',output)
    for r in output:
        if not r['method'].startswith('permutation'):print(r['ds'],r['method'],*[round(r[k],4) for k in ('mean','lo','hi')])
