from run import *
from concurrent.futures import ProcessPoolExecutor

def kalman(z,h,px=False,q=.005,k=.30):
    """Scalar random walk, zero-mean prior only at initialization.
    Observation z = H x + noise with effective information w.
    P is nominal since motion windows overlap.
    """
    prior=.30**2 if px else .05**2
    P=prior;x=0.;ans=np.zeros(len(z));prev=h[0]
    for i,(y,w,dt,_) in enumerate(z):
        if not dt:
            x=0.;P=prior;prev=h[i];continue
        H=-h[i] if px else 1.
        P+=(q/.15)**2*dt if px else q*q*dt+(k*(h[i]-prev))**2
        prev=h[i]
        P/=1+w*H**2*P
        x+=P*H*w*(y-H*x)
        ans[i]=H*x
    return ans

def depth(d,slow=False):
    a,b=d['wide'],d['fast']
    def convert(ch):
        h=np.nan_to_num(ch[:,4 if slow else 3])
        v=-h*ch[:,5]
        return np.clip(v/np.maximum(.25,1-v),-.20,.20)
    x,y=map(convert,(a,b))
    return np.where(x*y>0,np.sign(x)*np.minimum(abs(x),abs(y)),0.)
def variants(z,h):
    return {'kf_constant':kalman(z,h,k=0),'kf_scale':kalman(z,h),'kf_beta':kalman(z,h,True),
        'kf_scale_fast':kalman(z,h,q=.02),'kf_beta_fast':kalman(z,h,True,q=.02),
        'reg_scale_fast':estimate(z,h,'scale',q=.02),'reg_beta_fast':estimate(z,h,'beta',q=.02)}
def more(n):
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);out=[]
    z,h=d['z'],d['h']
    v=variants(z,h)
    for name,b in v.items():out.append(score(n,d,a,name,b,d['s']))
    b=estimate(z,h,'base')
    for name,y,s in [('depth_old',b,depth(d,True)),('depth_current',b,depth(d)),
                     ('depth_beta_kf',v['kf_beta'],depth(d)),('depth_scale_kf',v['kf_scale'],depth(d)),
                     ('depth_nogate',None,depth(d))]:
        out.append(score(n,d,a,name,y,s))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(more,cams)),[])
    save('filters.csv',out)
