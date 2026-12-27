from experiment import *
def changes(a):
    s=a['s'];t=a['t'];K=a['K'];T=a['T']
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    f=np.diag(K)[:2];pp=K[:2,2]
    rays=np.c_[(a['src']-pp)/f,np.ones(len(s))]
    x=(rot[t].inv()*rot[s]).apply(rays)
    b=x[:,:2]/np.maximum(.05,x[:,2:])*f+pp
    h=a['depth'][:,:2]-b
    u=h[:,::-1]*[1,-1]/np.maximum(norm(h)[:,None],1.e-10)
    q=dot(a['target']-b,u)
    valid=(norm(h)>=1)&(x[:,2]>.05)
    d,v,ok=prior(a)
    k=ok&valid&(a['age']<=9)
    return (q-d*dot(v,u))[k]
def fit():
    out=[]
    for n in names:
        z=changes(load(n))
        out.append(dict(route=n,N=len(z),mad=np.median(abs(z-np.median(z))),med=np.median(z)))
    save('calibration',out)
    scale=np.median([r['mad'] for r in out])/0.67448975
    print(out,scale)
    Path('scale.txt').write_text(str(scale))
if __name__=='__main__':fit()
