from common import *
def run(key,which,oracle=False):
    a,dep,mask=subset(key,which)
    idx,ii,jj,_,rays,_,rot0,centres,_,_,f=geometry(a)
    gt,_,unit,par,z,zs=projections(a,idx,ii,jj,rays,rot0,centres,f,dep)
    if oracle:mask&=(z>.1)&(gt>=0).all(1)&(gt<[640,400]).all(1)
    keep,ix,i,j,t,rays,gyro,rgb,p,f=setup({**a,'rho':np.where(mask,a['rho'],0.)})
    weight=2/a['meta']['uncertainty_px'][keep]**2
    poses=predictions(a);depth=dict(stereo=a['rho'],lidar=dep/FB)
    if oracle:poses['ideal']=gt
    rows=[]
    for rotname,rot in ([('gt',rgb)] if oracle else [('gyro',gyro)]):
        x=(rot[j].inv()*rot[i])[ix].apply(rays(a['src'][keep]))
        for source,rho in depth.items():
            for name,xy in poses.items():
                q,it,step=solve(i,j,len(t),ix,x,rays(xy[keep]),rot,rho[keep],f,weight)
                aligned=align(q,p)
                stats=summary(t,p,aligned)
                row=dict(key=key,quality=which,rotation=rotname,depth=source,tracker=name,N=keep.sum(),frames=len(t),t0=t[0],t1=t[-1],ref=norm(np.diff(p,axis=0)).sum(),iterations=it,maxstep=step,**stats)
                rows.append(row)
                print(key,which,rotname,source,name,len(t),round(stats['ape'],4),round(stats['length'],3),it,flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for key in ['pathA','pathB']:
        rows+=run(key,'patch')
        rows+=run(key,'patch',True)
        rows+=run(key,'center')
        rows+=run(key,'stable')
    save('factorial',rows)
