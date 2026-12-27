"""Small-angle linearization of extrinsic rotation, gain and timestamp offset."""
from signals import *
from joint_window import skew
import json
def bulk(n):
    z=dict(np.load('signals/'+n+'.npz'));dt=z['dt']
    a=data(n);t=a['t'];s=a.get('gstamps',a['stamps'])[:len(a['rates'])]
    w=a['rates'];iw=(s.searchsorted(t,'right')-1).clip(0,len(s)-1)
    G=R.from_rotvec(np.nan_to_num(z['raw']))
    W=np.rad2deg(G.as_rotvec())/dt[:,None]
    # An extrinsic perturbation e changes increment G to Exp(e) G Exp(-e).
    # In left axes this is (I - G) e. Delay derivative uses interval endpoints.
    J=(np.eye(3)-G.as_matrix())/dt[:,None,None]
    D=np.rad2deg(G.apply(w[iw[1:]])-w[iw[:-1]])/dt[:,None]
    H=np.concatenate([J,D[:,:,None],np.eye(3)[None]*W[:,None,:]],axis=2)
    V=R.from_rotvec(np.nan_to_num(z['vis']))
    targets={'klt':np.rad2deg((G*V.inv()).as_rotvec())/dt[:,None]}
    targets['klt'][~np.isfinite(z['vis']).all(1)]=np.nan
    if n in MOTION:
        gt=a['gt']
        q=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
        targets['ref']=np.rad2deg((G*q[1:].inv()*q[:-1]).as_rotvec())/dt[:,None]
        targets['ref'][(t[:-1]<gt[0,0])|(t[1:]>gt[-1,0])]=np.nan
    return H,targets,z

def regression(records,names,source,cols,robust=True):
    rows=[];ys=[];ix=[];norm=[]
    for i,n in enumerate(names):
        H,T,z=records[n];y=T[source];m=np.isfinite(y).all(1)&z['ok']
        X=H[m][:,:,cols];B=np.zeros((len(X),3,3*len(names)))
        B[:,:,3*i:3*i+3]=np.eye(3)
        rows.append(np.concatenate([X,B],axis=2));ys.append(y[m])
        ix.extend([i]*len(X))
    H=np.vstack(rows);y=np.vstack(ys);ix=np.array(ix);w=np.ones(len(H))
    for k in range(12 if robust else 1):
        A=np.einsum('ijk,ijl,i->kl',H,H,w,optimize=True)
        b=np.einsum('ijk,ij,i->k',H,y,w,optimize=True)
        p=np.linalg.solve(A,b)
        r=np.linalg.norm(y-np.einsum('ijk,k->ij',H,p),axis=1)
        scales=np.array([max(1.e-6,np.median(r[ix==i])) for i in range(len(names))])
        w=1/(1+(r/scales[ix]/2)**2)
    out=np.zeros(7);out[cols]=p[:len(cols)]
    return out,p[len(cols):].reshape(-1,3)
def stats():
    records={n:bulk(n)for n in MOTION}
    variants={'initial':[],'time':[3],'axes':[0,1,2],'axes_time':[0,1,2,3],'gain':[4,5,6],'full':list(range(7))}
    rows=[];results=[];parameters={}
    for source in ['ref','klt']:
        for name,cols in variants.items():
            p,B=regression(records,list(CAL),source,cols)
            parameters[source+'_'+name]=p.tolist()
            for n in MOTION:
                H,T,z=records[n]
                if n in CAL:
                    b,_=regression(records,[k for k in CAL if k!=n],source,cols)
                else:b=p
                est=np.einsum('ijk,k->ij',H,b)
                for target in ('klt','ref'):
                    m=np.isfinite(T[target]).all(1)&z['ok']
                    axis=z['up'];e=T[target]-est
                    yaw=dot(e,axis);ya=dot(T[target],axis)
                    for span in (1,8,80,160):
                        if target=='klt'and span!=1:continue
                        ends=np.arange(span,len(m)+1)
                        def running(v):
                            c=np.r_[0,np.cumsum(np.where(m,v,0.))]
                            return c[ends]-c[ends-span]
                        ok=running(m)==span
                        if not ok.any():continue
                        dt=z['dt']
                        x=running(ya*dt)[ok];y=running(yaw*dt)[ok]
                        a=np.sqrt(np.mean(x*x));d=np.sqrt(np.mean(y*y))
                        rows.append(dict(route=n,fit=source,target=target,model=name,n=ok.sum(),span=span,raw=a,rmse=d,pct=100*(d/a-1),med_raw=np.median(abs(x)),med=np.median(abs(y)),mean=np.mean(y),bias=np.mean(yaw[m])))
        for n in [*MOTION,'calibration']:
            p,B=regression(records,[n] if n!='calibration' else list(CAL),source,list(range(7)))
            results.append(dict(route=n,source=source,**dict(zip(['rx','ry','rz','offset_s','kx','ky','kz'],p)),**dict(zip(['bx','by','bz'],B.mean(0)))))
    save('calibration.csv',results);save('validation.csv',rows)
    Path('rotation.json').write_text(json.dumps(parameters,indent=2))
    print([x for x in results if x['route']=='calibration'])
    for n in FOUR+SPOT:
        print(n,[(r['fit'],r['target'],r['span'],round(r['pct'],2))for r in rows if r['route']==n and r['model']=='full'and r['span']in (1,80)])
if __name__=='__main__':stats()
