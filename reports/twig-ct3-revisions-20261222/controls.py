"""GT-decomposition for diagnosis only. Never used by the predictions in graph.py."""
from graph import *
from stats import ci
def summary(t,p,q):
    p=p-p.mean(0);q=q-q.mean(0)
    k=(p*q).sum()/(q*q).sum()
    u,v=np.where(abs(t[:,None]-t[None,:]-2.04)<.001)
    d=p[u]-p[v];e=q[u]-q[v]-d
    unit=d/norm(d)[:,None]
    along=(unit*e).sum(1)[:,None]*unit
    return dict(ape=rms(q-p),k=k,sim3=rms(k*q-p),length=norm(np.diff(q,axis=0)).sum(),along=rms(along),across=rms(e-along))
def main():
    rows=[];shifts=[];model=fit(read('ct3'))
    for key in ['pathA','pathB']:
        a=read(key)
        keep,ix,i,j,t,rays,gyro,rgb,p,f=setup(a)
        x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][keep]))
        ray=(rgb[j].inv()*rgb[i])[ix].apply(rays(a['src'][keep]))
        motion=rgb[j].inv().apply(p[i]-p[j])[ix]
        h=motion[:,:2]*ray[:,2:]-motion[:,2:]*ray[:,:2]
        unit=h/np.maximum(norm(h)[:,None],1.e-10)
        allxy={name:xy[keep]for name,xy,_ in choices(a,model)}
        d=allxy['latest']-allxy['first']
        shift=(unit*d).sum(axis=1)
        for group,mask in [('all',a['count']>=2),('short',(a['age']<=3)&(a['count']>=2)),('long',(a['age']>=8)&(a['count']>=2))]:
            sel=mask[keep]&(norm(motion)>.1)
            u=shift[sel]
            lo,hi=ci(u,t[j][ix][sel])
            shifts.append(dict(key=key,group=group,N=len(u),mean=u.mean(),lo=lo,hi=hi,med=np.median(u),negative=np.mean(u<0),p10=np.percentile(u,10),p90=np.percentile(u,90)))
        for name,value in [('along_only',unit*shift[:,None]),('across_only',d-unit*shift[:,None])]:
            allxy[name]=allxy['first']+value
        rho=a['rho'][keep]
        w=2/a['meta']['uncertainty_px'][keep]**2
        for test,r,scale,methods in [
              ('primary',rho,1.,['first','latest','mean','gls','along_only','across_only']),
              ('no_offset',rho-1.5/63.455814478881045,1.,['first','latest','gls']),
              ('cauchy2',rho,2.,['first','latest','gls'])]:
            for name in methods:
                q,it,step=solve(i,j,len(t),ix,x,rays(allxy[name]),gyro,r,f,w,scale)
                row=dict(key=key,test=test,method=name,iterations=it,maxstep=step,**summary(t,p,align(q,p)))
                print(key,test,name,*[round(row[k],4)for k in ('ape','sim3','length','along','across')],flush=True)
                rows.append(row)
    save('controls',rows);save('shifts',shifts)
if __name__=='__main__':main()
