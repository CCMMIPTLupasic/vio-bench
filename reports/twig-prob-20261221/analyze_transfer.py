from trace_turn import *
from reference import align,rms
def yaw(x,axis):
    q=x.as_quat()
    return np.unwrap(2*np.arctan2(np.einsum('ij,j->i',q[:,:3],axis),q[:,3]))
def stage(n):
    v,ref=dataset(n)
    a=dict(np.load('cache/'+n+'.npz'));b=dict(np.load('paths/'+n+'.npz'))
    out=[];ev=[];plots={}
    t=ref['pre'][:,0]
    for label,sl in [('all',slice(None))]+([('car',slice(790,800))]if n=='city'else []):
        r=dict(route=n,interval=label)
        for k in ('v','common','smooth','extra','added','angle'):
            dx=np.rad2deg(a['weight_'+k]-a['base_'+k])[sl]
            if k in ('smooth','extra'):dx*=a['base_dt'][sl]
            r[k+'_abs']=np.nansum(abs(dx));r[k+'_sum']=np.nansum(dx);r[k+'_max']=np.nanmax(abs(dx))
        for key in ('motion','precision'):
            r[key]=np.mean(a['base_'+key][sl])
        ev.append(r)
    for k in ['us','q','path']:
        x,y=[(a if k=='us' else b)[m+'_'+k] for m in ['base','weight']]
        delta=np.linalg.norm(y[:,1:4]-x[:,1:4],axis=1)
        ev[0][k+'_max_m']=np.max(delta);ev[0][k+'_end_m']=delta[-1]
    if n in ROUTES[:4]:
        for tag in modes:
            for k in ('tilt','us','q','path'):
                z=(a if k in ('tilt','us') else b)[tag+'_'+k]
                G,p,u,ok=reference(n,z[:,0]);ix=np.flatnonzero(ok)
                G=G[ok];z=z[ok];p=p[ok]
                rr=R.from_quat(z[:,4:]);Q=G[0]*rr[0].inv()*rr
                e=yaw(Q*G.inv(),u)
                row=dict(route=n,model=tag,stage=k,terminal=np.rad2deg(e[-1]),yaw_rmse=np.rad2deg(np.mean(e**2)**.5))
                for w in [1.2,5,20]:
                    m=np.searchsorted(z[:,0],z[:,0]+w-1e-5)
                    i=np.flatnonzero(m<len(z));j=m[i]
                    y=yaw(G[i]*rr[i].inv()*rr[j]*G[j].inv(),u)
                    row['rel'+str(w)]=np.rad2deg(np.mean(y**2)**.5)
                out.append(row)
                plots[tag+'_'+k]=np.rad2deg(e);plots[k+'_t']=z[:,0]
        np.savez_compressed('paths/'+n+'-yaw.npz',**plots)
    return ev,out
def counters(n):
    # Evaluate position samples on a common time grid, without lever arm (M3ED).
    b=np.load('paths/'+n+'.npz');out=[]
    for tag in ('base','weight','prior','ideal','perfect','solo','nogate'):
        z=b[tag+'_path']
        G,p,u,ok=reference(n,z[:,0]);G=G[ok];z=z[ok];p=p[ok]
        rr=R.from_quat(z[:,4:]);align0=G[0]*rr[0].inv()
        for hop in [1,10,40]:
            ids=np.arange(0,len(z),hop)
            dx=align0.apply(np.diff(z[ids,1:4],axis=0)); dp=np.diff(p[ids],axis=0)
            X=G[ids]*(align0*rr[ids]).inv()
            mid=X[:-1]*R.from_rotvec(.5*(X[:-1].inv()*X[1:]).as_rotvec())
            yawr=R.from_rotvec(yaw(mid,u)[:,None]*u)
            scale=np.linalg.norm(dp,axis=1)/np.maximum(1e-9,np.linalg.norm(dx,axis=1))
            length=np.linalg.norm(dx,axis=1)
            row=dict(route=n,model=tag,hop=hop,dt=np.median(np.diff(z[ids,0])),count=len(dx))
            def ape(d):
                x=np.r_[np.zeros((1,3)),d.cumsum(0)]
                return rms(align(x,p[ids])-p[ids])
            for name,d in [('base',dx),('yaw',yawr.apply(dx)),('att',mid.apply(dx)),('length',dx*scale[:,None]),('dir',dp/np.maximum(scale[:,None],1e-9)),('yaw_length',yawr.apply(dx)*scale[:,None])]:
                row[name]=ape(d)
            out.append(row)
    return out
if __name__=='__main__':
    a,b=zip(*map(stage,ROUTES));s=sum(a,[])
    for r in s:r.update({k:r.get(k,np.nan) for k in s[0]})
    save('stages.csv',s);save('yaw.csv',sum(b,[]));save('counter.csv',sum(map(counters,ROUTES[:4]),[]))
    for n in ROUTES[:4]:
        print(n)
        for m in modes:
            row=next(r for r in sum(b,[]) if r['route']==n and r['stage']=='path' and r['model']==m)
            print(m,np.round([row[k]for k in ('terminal','yaw_rmse','rel1.2','rel20')],3))
        for r in read('counter'):
            if r['route']==n and r['model']=='base':print(r['hop'],np.round([float(r[k])for k in ['base','yaw','att','length','dir','yaw_length']],3))
