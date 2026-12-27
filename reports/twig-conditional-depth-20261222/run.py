from shared import *
from conditional import features,predict,truth,json
def whitening(u,alpha):
    return np.eye(2)+(alpha-1)[:,None,None]*u[:,:,None]*u[:,None,:]
def one(n,shift=False):
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=a['target'][mask];rho=a['rho'][mask]
    signed,normal,valid=[v[mask]for v in prior(a)]
    w=curve()[a['age'][mask]]
    init,_,_=solve(i,j,len(clock),ix,x,rays(y),gyro,rho,f,w)
    z=rays(y-signed[:,None]*normal)
    ok,u,c,v=[val[mask] for val in features(a)]
    models=json.loads((ROOT/'first/models.json').read_text())[n]
    assert all(n not in model['train'] for model in models)
    g,h=[predict(v[ok],m) for m in models]
    base=next(r for r in csv.DictReader(open('shared.csv')) if r['route']==n and r['method']=='shared_shift')
    assert int(base['frames'])==len(clock)
    rows=[]
    variants=[('base',np.ones(len(g))),('relative',np.minimum(1,g/h)),('geo',1/np.hypot(1,g)),('full',1/np.hypot(1,h))]
    if shift:
        from scipy.special import expit
        b,d=json.loads((ROOT/'first/signed.json').read_text())[n]
        variants=[('partial',expit(b[0])),('conditional',expit(d[0]+d[1]*np.log1p(abs(c[ok]))))]
        gap=dot(y[ok]-a['depth'][mask][ok,:2],u[ok])
    for key,scale in variants:
        alpha=np.full(len(w),0. if shift else 1.);alpha[ok]=scale
        if shift:
            corrected=y-signed[:,None]*normal
            corrected[ok]-=(scale*gap)[:,None]*u[ok]
            z=rays(corrected)
            W=None
        else:W=whitening(u,alpha)
        est=np.empty(len(w))
        q,info=joint(i,j,ix,x,z,gyro,rho,f,float(a['fxB']),w,init,a['id'][mask],whiten=W,estimated=est)
        delta=align(q,gt)-gt
        centered=gt-gt.mean(0)
        est_c=delta+centered
        k=np.sum(centered*est_c)/np.sum(est_c**2)
        sim3=rms(k*est_c-centered)
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        rpe=rms(delta[near[0]]-delta[near[1]])
        if key=='base':np.testing.assert_allclose(rms(delta),float(base['ape']),atol=1.e-6)
        derr=np.nan
        if Path('inputs/'+n+'_lidar.npz').exists():
            ref,r=truth(n,a,'slerp')
            use=np.flatnonzero(ok&np.isfinite(ref[mask]))
            _,start=np.unique(a['id'][mask][use],return_index=True)
            indices=use[start]
            derr=np.mean(abs(est[indices]-float(a['fxB'])*r[mask][indices]))
        rows.append(dict(route=n,method=key,frames=len(clock),ape=rms(delta),sim3=sim3,rescale=k,rpe=rpe,disparity_mae=derr,used=ok.mean(),mean_alpha=alpha.mean(),**info))
        print(n,key,round(rows[-1]['ape'],6),info['it'],flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for n in names:
        rows+=one(n);save('out',rows)
