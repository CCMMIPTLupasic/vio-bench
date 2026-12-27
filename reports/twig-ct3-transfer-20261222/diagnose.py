"""GT-only analysis. Epipolar distance uses no stereo depth for the residual."""
from evaluate import *
def diagnose(n):
    a=dict(np.load('inputs/'+n+'.npz'))
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    x=(rgb[j].inv()*rgb[i])[ix].apply(rays(a['src']))
    motion=rgb[j].inv().apply(p[i]-p[j])[ix]
    ray0=x[:,:2]/x[:,2:]
    h=motion[:,:2]*x[:,2:]-motion[:,2:]*x[:,:2]
    u=h/np.maximum(norm(h)[:,None],1.e-10)
    r=x+motion*a['rho'][:,None]
    actual=(r[:,:2]/np.maximum(r[:,2:],1e-8)-ray0)*f
    par=norm(actual)
    variants=graph_variants(a);valid=(a['rho']>0)&(norm(motion)>.02)&(r[:,2]>.1)&(par>1)
    passed=a['fb']<.5
    rows=[]
    for base in ('first','latest','klt'):
        xy=variants[base][1]
        flow=(rays(xy)[:,:2]-ray0)*f
        along=np.sum(flow*u,axis=1)-par
        side=np.sum(flow*u[:,::-1]*[1,-1],axis=1)
        for group,mask in [('pass',passed),('reject',~passed)]:
            use=valid&mask&np.isfinite(xy[:,0])
            if not use.any():continue
            k=abs(side[use]);d=along[use]
            rows.append(dict(route=n,tracker=base,group=group,N=len(d),distinct=len(np.unique(a['meta']['point_id'][use])),med_par=np.median(par[use]),med_age=np.median((t[j]-t[i])[ix][use]),med_flow=np.median(norm(flow[use])),med_epipolar=np.median(k),mae_epipolar=k.mean(),p95_epipolar=np.percentile(k,95),mae_along=abs(d).mean(),med_along=np.median(d),med_relative=np.median(d/par[use]),fraction_over_2px=np.mean(k>2)))
    return rows
if __name__=='__main__':
    rows=sum([diagnose(n) for n in sys.argv[1:] or clips],[])
    for r in rows:
        if r['tracker']=='first':print(r['route'],r['group'],r['N'],*[round(r[k],2)for k in ('med_par','med_age','med_epipolar','mae_epipolar','med_along','med_relative')])
    save('diagnose',rows)
