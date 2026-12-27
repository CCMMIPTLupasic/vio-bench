from shared import *
from ref import truth
def solve_record(n,variants):
    a,m,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2];B=float(a['fxB'])
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    P=a['points'];o=a['obs'];ids=o[:,0].astype(int)
    s=P[ids,0].astype(int);t=o[:,1].astype(int)
    edge=np.full((len(a['time']),len(a['time'])),-1,int)
    edge[a['s'][m],a['t'][m]]=ix
    e=edge[s,t];main=a['ix'][m]
    assert np.array_equal(e[main],ix)
    rot=gyro[j].inv()*gyro[i]
    x=rot[ix].apply(rays(a['src'][m]))
    age=curve();w=age[a['age'][m]]
    init,_,_=solve(i,j,len(clock),ix,x,rays(a['target'][m]),gyro,a['rho'][m],f,w)
    sample=dict(np.load('samples/'+n+'.npz'))
    d=sample['d'];D=P[ids,3]*B
    disp_count=np.bincount(ids,weights=(d>0)&(e>=0),minlength=len(P))
    short=(P[ids,4]==0)&(D>0)&(e>=0)
    late=(P[ids,4]>0)&(D==0)&(e>=0)&(disp_count[ids]>0)
    cross,normal,valid=prior(a)
    shifts=np.zeros_like(o[:,2:4]);shifts[a['ix']]=cross[:,None]*normal
    original=next(r for r in csv.DictReader(open(ROOT/'stereo_ape.csv')) if r['route']==n and r['series']==Path.cwd().name)
    rows=[]
    for mode in variants:
        extra=np.zeros_like(late)
        if mode in ('dense','combined'):extra|=short
        if mode in ('late','combined'):extra|=late
        use=np.r_[main,np.flatnonzero(extra)]
        idx=e[use];pt=ids[use];dt=d[use].copy()
        X=rot[idx].apply(rays(P[pt,1:3]))
        Y=rays(o[use,2:4]-shifts[use])
        weights=age[t[use]-s[use]]
        if mode=='resample':dt[:len(main)]=sample['corrected'][m]
        v=D[use].copy()
        missing=v==0
        if missing.any():
            # Initialize late source disparity from the first valid measurement and base pose.
            sel=np.flatnonzero(missing&(dt>0))
            sel=sel[np.argsort(t[use[sel]])]
            _,ii=np.unique(pt[sel],return_index=True);sel=sel[ii]
            vec=gyro[j[idx[sel]]].inv().apply((init[j]-init[i])[idx[sel]])
            first=np.zeros(len(P));first[pt[sel]]=dt[sel]*X[sel,2]/np.maximum(.1,1+dt[sel]*vec[:,2]/B)
            v[missing]=np.maximum(.01,first[pt[missing]])
        strength=(~missing).astype(float)
        direction=None
        if mode in ('direction','free','direction_sample'):
            from direction import Direction
            use2=np.where((P[ids,4]==0)&(e>=0))[0]
            if mode!='free':use2=use2[D[use2]>0]
            if mode=='direction_sample':dt[:len(main)]=sample['corrected'][m]
            x2=rot[e[use2]].apply(rays(P[ids[use2],1:3]))
            direction=Direction(gyro[j].inv().as_matrix(),e[use2],x2,rays(o[use2,2:4]),f,np.bincount(ix,weights=w))
        est=np.empty(len(pt))
        q,info=joint(i,j,idx,X,Y,gyro,v/B,f,B,weights,init,pt,estimated=est,repeat=dt,prior_weight=strength,direction=direction)
        delta=align(q,gt)-gt
        centered=gt-gt.mean(0);pos=delta+centered
        k=np.sum(centered*pos)/np.sum(pos**2)
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        if mode=='repeat':np.testing.assert_allclose(rms(delta),float(original['repeat']),atol=1.e-6)
        assert len(clock)==int(original['frames'])
        rows.append(dict(series=Path.cwd().name,route=n,method=mode,frames=len(clock),obs=len(pt),extra=len(pt)-len(main),ape=rms(delta),rpe=rms(delta[near[0]]-delta[near[1]]),scale=k,sim3=rms(k*pos-centered),**info))
        print(n,mode,round(rms(delta),5),info['it'],flush=True)
    return rows
def run(tag,variants):
    rows=[]
    for line in Path('clips.txt').read_text().split():
        rows+=solve_record(line.split(':')[0],variants);save(tag,rows)
if __name__=='__main__':run('graph_results',['repeat','resample','late','dense','combined'])
