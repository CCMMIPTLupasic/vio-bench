"""Controlled variations of the accelerometer innovation on the same post-graph streams."""
from contrast import *
def controls(a):
    y=next(y for k,y in candidates(a) if k=='middle-mild')
    o=clipped(observations(a,y))
    c=Options(unc=2.)
    yield 'observer',complete(a,y)
    # A specific force mean is not itself an acceleration. The common gravity
    # state is shared by all time instants. Keep its sensor attitude Jacobian
    # in the zero-innovation control and only change the observed RHS.
    H,A,b=factors(a,o,c)
    dv=np.diff(o['v'],axis=0);t=o['t'];dt=np.diff(t)
    observed=o['u']/dt[:,None]
    for k in ['const_force','anti_force','one_back','no_force','non_rotating','force_half','force_pitchless']:
        if k=='no_force':
            h,_=history(a,o,replace(c,accel=np.inf),nlag=4)
            yield k,aggregate(y,h,4)
            continue
        if k=='non_rotating':
            h,_=history(a,dict(o,u=o['u']*0.),c,nlag=4)
            yield k,aggregate(y,h,4)
            continue
        hist=np.zeros((len(t),5,7));start=0;ends=t.searchsorted(t-c.span)
        for j in range(len(t)):
            if not o['valid'][j]:start=j+1;continue
            i=max(start,ends[j])
            if j-i<2:continue
            J=slice(i,j)
            f=observed[J]
            mean=np.average(f,axis=0,weights=dt[J])
            if k=='one_back':target=np.vstack([f[0],f[:-1]])
            elif k=='force_pitchless':
                z=mean/max(np.linalg.norm(mean),1e-10)
                target=mean+((f-mean)@z)[:,None]*z
            else:target=mean+{'const_force':0.,'anti_force':-1.,'force_half':.5}[k]*(f-mean)
            # Perturb only the force term on the right, with full orientation and bias coupling.
            rhs=b[J].copy()
            e=(target-f)/c.accel**2
            theta=vecmul(tr(.5*skew(o['u'][J])),e)
            rhs[:,:3]+=theta;rhs[:,7:10]+=theta
            rhs[:,4:7]-=e;rhs[:,11:14]+=e
            rhs[:,14:17]+=dt[J,None]*e
            rhs[:,17:20]+=dt[J,None]*vecmul(tr(o['M'][J]),e)
            path,_=solve_window(H[i:j+1],A[J],rhs,c,history=True)
            count=min(5,len(path));hist[j,:count]=path[::-1][:count]
        yield k,aggregate(y,hist,4)
def run(n):
    a=source(root.parent,n)
    rows=[evaluate(a,y,k) for k,y in controls(a)]
    write('force-'+n+'.csv',rows)
    print(n,*[(x['model'],round(float(x['ape']),5)) for x in rows],flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in sys.argv[1:] or routes:run(n)
