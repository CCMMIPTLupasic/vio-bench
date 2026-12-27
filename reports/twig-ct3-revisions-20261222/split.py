"""Exploratory policy, selected after inspecting both fragments. No GT at inference."""
from graph import *
from direction import estimate
from controls import summary

def project(first,other,x,f,rays):
    h=(rays(first)[:,:2]-x[:,:2]/x[:,2:])*f
    direction=h/np.maximum(norm(h)[:,None],1.e-10)
    step=other-first
    return other-direction*(step*direction).sum(1)[:,None]

def main():
    rows=[];images=[];model=fit(read('ct3'))
    for key in ['pathA','pathB']:
        a=read(key)
        keep,ix,i,j,t,rays,gyro,rgb,p,f=setup(a)
        x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][keep]))
        w=2/a['meta']['uncertainty_px'][keep]**2
        ps={name:xy[keep]for name,xy,_ in choices(a,model) if name in ['latest','first','gls','mean']}
        ps['split']=project(ps['first'],ps['gls'],x,f,rays)
        ref=np.load('inputs/'+key+'-lk.npy')[keep]
        motion=rgb[j].inv().apply(p[i]-p[j])
        h=(rgb[j].inv()*rgb[i])[ix].apply(rays(a['src'][keep]))
        unit=motion[ix,:2]*h[:,2:]-motion[ix,2:]*h[:,:2]
        unit/=np.maximum(norm(unit)[:,None],1.e-10)
        pair=(norm(motion)>.1)&(np.bincount(ix)>=20)
        target=motion/np.maximum(1.e-10,norm(motion)[:,None])
        mask=np.isfinite(ref[:,0])&(norm(motion)[ix]>.1)
        for name,xy in ps.items():
            delta=xy-ref
            along=(delta*unit).sum(1)[mask]
            across=(delta*unit[:,::-1]*[1,-1]).sum(1)[mask]
            images.append(dict(key=key,method=name,N=int(mask.sum()),mean=norm(delta[mask]).mean(),med=np.median(norm(delta[mask])),mean_along=along.mean(),median_along=np.median(along),mae_along=abs(along).mean(),mae_across=abs(across).mean()))
            pos,it,step=solve(i,j,len(t),ix,x,rays(xy),gyro,a['rho'][keep],f,w)
            axis=estimate(x,rays(xy),f,w,ix,len(i))
            err=np.degrees(np.arccos(np.clip(abs((axis*target).sum(axis=1)),0,1)))[pair]
            rows.append(dict(key=key,method=name,pairs=len(err),axis=err.mean(),**summary(t,p,align(pos,p))))
    save('image',images);save('split',rows)
if __name__=='__main__':main()
