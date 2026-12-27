from shared import *
from temporal import signals
from ref import truth
def one(n,control=False,stereo=False):
    Path("estimates").mkdir(exist_ok=True)
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=a['target'][mask];rho=a['rho'][mask]
    w=curve()[a['age'][mask]]
    init,_,_=solve(i,j,len(clock),ix,x,rays(y),gyro,rho,f,w)
    (ok,_,_,_),models,raw,base_corr,valid=signals(a)
    old=next(r for r in csv.DictReader(open('shared.csv')) if r['route']==n and r['method']=='shared_shift') if Path('shared.csv').exists() else None
    rows=[]
    variants=[('base',raw*0),('split',models['split'][1]),('drift',models['drift'][1]),('raw',raw)]
    if control:
        ratio=next(float(r['ratio']) for r in csv.DictReader(open(ROOT/'first/ratios.csv')) if r['route']==n)
        drift=models['drift'][1]
        magnitude=norm(models['split'][1])
        same_norm=drift*(magnitude/np.maximum(norm(drift),1.e-12))[:,None]
        variants=[('scaled',drift*ratio),('sign_control',same_norm)]
    if stereo:
        data=np.load('repeat/'+n+'.npz')
        np.testing.assert_array_equal(data['ix'],a['ix'])
        variants=[('repeat',raw*0),('each',raw*0),('repeat_split',models['split'][1])]
    if stereo=='duplicate':variants=[('duplicate',raw*0)]
    if not old and not stereo:variants=variants[:1]
    for key,extra in variants:
        z=rays(y-(base_corr+extra)[mask])
        est=np.empty(len(w))
        q,info=joint(i,j,ix,x,z,gyro,rho,f,float(a['fxB']),w,init,a['id'][mask],estimated=est,repeat=data['d'][mask] if stereo else None,normalize=key!='each',duplicate=key=='duplicate')
        delta=align(q,gt)-gt
        centered=gt-gt.mean(0)
        est_c=delta+centered
        k=np.sum(centered*est_c)/np.sum(est_c**2)
        sim3=rms(k*est_c-centered)
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        rpe=rms(delta[near[0]]-delta[near[1]])
        if key=='base' and old:np.testing.assert_allclose(rms(delta),float(old['ape']),atol=1.e-6)
        derr=np.nan
        if Path('inputs/'+n+'_lidar.npz').exists():
            ref,r=truth(n,a,'slerp')
            use=np.flatnonzero(ok[mask]&np.isfinite(ref[mask]))
            _,start=np.unique(a['id'][mask][use],return_index=True)
            indices=use[start]
            derr=np.mean(abs(est[indices]-float(a['fxB'])*r[mask][indices]))
        rows.append(dict(route=n,method=key,frames=len(clock),ape=rms(delta),sim3=sim3,rescale=k,rpe=rpe,disparity_mae=derr,used=valid[mask].mean(),mean_shift=norm(extra[mask]).mean(),**info))
        np.savez_compressed('estimates/'+n+'-'+key,d=est,ids=a['id'][mask])
        print(n,key,round(rows[-1]['ape'],6),info['it'],flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for n in names:
        rows+=one(n);save('out',rows)
