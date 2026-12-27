from direction import *
from scipy.spatial.transform import Rotation as R
def parts(n):
    a=load(n);tr=[a['live'],np.load('paths/'+n+'-release-extended20.npz')['p']]
    j,i=e.pairs(tr[0][:,0],a['gt']);g=a['gt'][i];t=tr[0][j,0];t=t-t[0]
    end=t.searchsorted(t+10.);s=np.flatnonzero(end<len(t));s=s[t[end[s]]-t[s]<10.30]
    s=s[e.norm(g[end[s],1:4]-g[s,1:4])>.5];f=end[s]
    G=R.from_quat(g[:,4:])
    dg=g[f,1:4]-g[s,1:4]
    lengths=e.norm(dg);unit=dg/lengths[:,None]
    # Local vertical in the reference frame from mean specific force in the IMU poses.
    forces=a['acc'];ts=a['stamps']
    keep=(ts>=g[0,0])&(ts<=g[-1,0])
    up=G[np.clip(np.searchsorted(g[:,0],ts[keep]),0,len(g)-1)].apply(forces[keep]).mean(0)
    up/=np.linalg.norm(up)
    right=np.cross(unit,up)
    right/=np.maximum(1.e-10,e.norm(right))[:,None]
    normal=np.cross(right,unit)
    ans=[];baseRot=None
    for z,p in enumerate(tr):
        r=R.from_quat(p[j,4:8]);x=p[j,1:4]+r.apply(a['lever'])
        u=x-x.mean(0);v=g[:,1:4]-g[:,1:4].mean(0)
        rot,_=R.align_vectors(v,u)
        if baseRot is None:baseRot=rot
        ori=R.from_matrix(np.mean((G*r.inv()).as_matrix(),axis=0))
        for mode,align in [('self',rot),('same',baseRot),('att',ori)]:
            dx=align.apply(x[f]-x[s]);m=e.norm(dx);ex=dx-dg
            left=(ex*right).sum(1);height=(ex*normal).sum(1)
            err=(ex*unit).sum(1)
            result=dict(route=n,tag='new' if z else 'base',mode=mode,angle_change_deg=np.rad2deg((align*baseRot.inv()).magnitude()),side=e.rms(left[:,None]),vertical=e.rms(height[:,None]),along=e.rms(err[:,None]),side_norm=e.rms((left*lengths/m)[:,None]),vertical_norm=e.rms((height*lengths/m)[:,None]))
            if n in ('sand','ponds','city','m3ed'):print(n,z,mode,*[round(x,3) for x in list(result.values())[3:]])
            ans.append(result)
    return ans
if __name__=='__main__':save('heading.csv',sum(map(parts,routes),[]))
