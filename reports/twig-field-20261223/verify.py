from temporal import *
from compare import read
from distribution import load_cases
def check_operator():
    rng=np.random.default_rng(108)
    i=np.zeros(4,int);j=np.arange(1,5);ix=np.array([0,1,2,3,0,1,3]);ids=np.array([2]*4+[4]*3)
    g=Rotation.from_rotvec(rng.normal(size=(5,3))*.1)
    x=rng.normal(size=(7,3));y=rng.normal(size=(7,3));y[:,2]=1
    f=np.array([520.,510.]);B=62.;d=np.array([9.,11.])
    p=rng.normal(size=(5,3));p[0]=0
    M=g[j[ix]].inv().as_matrix();E=(M[:,:2]-M[:,2:]*y[:,:2,None])*f[None,:,None]
    normal=rng.normal(size=(7,2));normal/=norm(normal)[:,None]
    for axis in [None,normal]:
        H,z,first,tr,c,count=operators(i,j,ix,x,y,g,f,B,ids,.75,np.zeros(len(ix)),axis=axis)
        assert count==4
        got=z-(H@p[1:].ravel()).reshape(-1,2)*d[tr,None]
        r=(x[:,:2]-x[:,2:]*y[:,:2])*f-np.einsum('ijk,ik->ij',E,p[j[ix]])*d[tr,None]/B
        ref=r.copy()
        for k in [1,2,3,5]:
            P=np.eye(2) if axis is None else np.outer(axis[k],axis[k])
            dx=g[j[ix[k-1]]].apply(np.r_[r[k-1]/f,0])
            ref[k]=(np.eye(2)-P)@r[k]+P@(r[k]-.75*E[k]@dx)/np.sqrt(1-.75**2)
        np.testing.assert_allclose(got,ref,atol=1.e-9)
def verify():
    check_operator()
    rows=read('ablation')+read('temporal')+read('extra')+read('along_local')
    assert len(rows)==510 and all(float(x['step'])<1.e-5 and np.isfinite(float(x['ape'])) for x in rows)
    for s,n in cases():
        a=[x for x in rows if x['series']==s and x['route']==n]
        assert len(set((x['poses'],x['obs'])for x in a))==1 and len({x['mode']for x in a})==15
    for group in ['car','spot']:
        d=load_cases(group);m=np.isfinite(d['pred40'])&np.isfinite(d['pred60'])&np.isfinite(d['pred100'])
        print(group, 'matching',m.sum(),'over 2px',*[round(100*np.mean(abs(d[k][m])>2),3) for k in ['raw','pred40','pred60','pred100']])
        m&=np.isfinite(d['pred20'])
        print('all radii',m.sum(),*[np.percentile(abs(d[k][m]),95).round(3) for k in ['raw','pred20','pred40','pred60','pred100']])
    print('OK')
if __name__=='__main__':verify()
