"""Use identical frames and edges. Keep positions from CT3. Change only point selection."""
from common import *
def matched(ix,order,keep):
    idx=np.lexsort((order,ix))
    cnt=np.bincount(ix,minlength=ix.max()+1)
    quotas=np.bincount(ix[keep],minlength=len(cnt))
    mask=np.zeros(len(ix),bool)
    mask[idx]=np.arange(len(idx))-(np.cumsum(cnt)-cnt)[ix[idx]]<quotas[ix[idx]]
    np.testing.assert_array_equal(np.bincount(ix[mask],minlength=len(cnt)),quotas)
    return mask
def run(key,seeds=10):
    rows=[]
    a=read(key);data=np.load('inputs/'+key+'-independent.npz')
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    klt=np.isfinite(data['xy'][:,0])
    valid=a['rho']>0
    count=np.bincount(ix[valid&klt],minlength=len(i))
    ok=count>=3
    keep=valid&ok[ix]
    ix=(np.cumsum(ok)-1)[ix[keep]]; i=i[ok];j=j[ok]
    fb=klt[keep]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][keep]))
    weight=2/a['meta']['uncertainty_px'][keep]**2
    rho=a['rho'][keep]
    options=[('full_edges',0,np.ones(len(x),bool)),('fb',0,fb)]
    # Match the number of retained points per frame pair and within each 1px disparity bin.
    bins=np.unique(np.c_[ix,np.floor(rho*FB)],axis=0,return_inverse=True)[1].ravel()
    for seed in range(seeds):
        rnd=np.random.default_rng(seed).random(len(ix))
        options.append(('random',seed,matched(ix,rnd,fb)))
        options.append(('by_depth',seed,matched(bins,rnd,fb)))
    for base,y in predictions(a).items():
        y=rays(y[keep])
        for method,seed,m in options:
            q,it,step=solve(i,j,len(t),ix[m],x[m],y[m],gyro,rho[m],f,weight[m])
            result=summary(t,p,align(q,p))
            rows.append(dict(key=key,tracker=base,method=method,seed=seed,N=m.sum(),frames=len(t),edges=len(i),iterations=it,maxstep=step,**result))
            print(key,base,method,seed,round(result['ape'],4),it,flush=True)
    return rows
if __name__=='__main__':save('selection',run('pathA')+run('pathB'))
