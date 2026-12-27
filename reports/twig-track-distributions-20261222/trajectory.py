from pathlib import Path
from graph import *
import sys
clips=[s.split(':')[0] for s in Path('clips.txt').read_text().split()]
def score(t,p,est):
    q=align(est,p);d=q-p
    k=np.einsum('ij,ij->',p-p.mean(0),q-q.mean(0))/np.sum((q-q.mean(0))**2)
    u,v=np.where(abs(t[:,None]-t[None,:]-2.04)<.001)
    e=d[u]-d[v]
    return dict(ape=rms(d),sim3=rms((q-q.mean(0))*k-(p-p.mean(0))),length=norm(np.diff(q,axis=0)).sum(),rpe=rms(e) if len(e)else np.nan,p95=np.percentile(norm(d),95)),q
def test(a,options,pose='gyro'):
    rows=[];paths={}
    seen={}
    for name,(mask,xy) in options.items():
        valid=mask&(a['rho']>0)
        key=(valid.tobytes(),xy[valid].tobytes())
        if key in seen:
            old=seen[key]
            rows.append(dict(rows[old],method=name))
            prev=rows[old]['method'];paths[name]=paths[prev]
            continue
        seen[key]=len(rows)
        keep,ix,i,j,t,rays,gyro,rgb,p,f=setup({**a,'rho':np.where(valid,a['rho'],0.)})
        w=2/a['meta']['uncertainty_px'][keep]**2
        R=gyro if pose=='gyro' else rgb
        x=(R[j].inv()*R[i])[ix].apply(rays(a['src'][keep]))
        q,it,step=solve(i,j,len(t),ix,x,rays(xy[keep]),R,a['rho'][keep],f,w)
        summary,aligned=score(t,p,q)
        rows.append(dict(method=name,rotation=pose,frames=len(t),total=len(a['time']),N=keep.sum(),pairs=len(i),
                        t0=t[0],t1=t[-1],ref=norm(np.diff(p,axis=0)).sum(),iter=it,step=step,**summary))
        paths[name]=np.c_[t,p,aligned]
    return rows,paths
def run(n):
    a=dict(np.load('inputs/'+n+'.npz'))
    v=a['rho']>0;ok=a['fb']<.5;ct=a['coords'][:,0];lk=a['lk']
    options=dict(ct=(v,ct),switch=(v,np.where(ok[:,None],lk,ct)),mid=(v,np.where(ok[:,None],.5*(lk+ct),ct)))
    rows,_=test(a,options)
    return [dict(route=n,**q)for q in rows]
if __name__=='__main__':save('trajectory',sum([run(n)for n in clips],[]))
