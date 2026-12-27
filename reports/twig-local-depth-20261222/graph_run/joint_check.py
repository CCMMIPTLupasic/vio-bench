"""Measure depth inside the graph, merging against the LiDAR only after fitting."""
from shared import *
def results(n):
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    w=curve()[a['age'][mask]]
    signal,N,ok=[v[mask]for v in prior(a)]
    lag=1/(1+(signal/2)**2)
    sel=a['ix'][mask]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=rays(a['target'][mask])
    rho=a['rho'][mask]
    init,_,_=solve(i,j,len(clock),ix,x,y,gyro,rho,f,w)
    ids=a['id'][mask]
    result=dict(klt=a['points'][:,3]*float(a['fxB']))
    rows=[]
    for key in ('shared','shift','half','handoff'):
        if key in ('half','handoff'):
            idx,ind,weight=share(a,mask,ix,w,.5 if key=='half'else 1-lag)
        else:idx,ind,weight=sel,ix,w
        obs=a['obs'][idx];p=a['points'][obs[:,0].astype(int)]
        tx=(gyro[j].inv()*gyro[i])[ind].apply(rays(p[:,1:3]))
        ty=rays(obs[:,2:4]-signal[:,None]*N if key=='shift' else obs[:,2:4])
        q,info=joint(i,j,ind,tx,ty,gyro,p[:,3],f,float(a['fxB']),weight,init,obs[:,0].astype(int))
        depth=np.full(len(a['points']),np.nan)
        depth[info.pop('source_ids')]=info.pop('estimated')
        result[key]=depth
        rows.append(dict(route=n,kind=key,frames=len(clock),ape=rms(align(q,gt)-gt),**info))
        print(n,key,rows[-1]['ape'],info['it'],info['step'],flush=True)
    return rows,result
if __name__=='__main__':
    rows=[];out=[]
    for n in names:
        r,v=results(n);rows+=r;out.append(v)
        save('graph_nav',rows)
    np.savez_compressed('joint_points',**{k:np.concatenate([v[k]for v in out])for k in out[0]})
