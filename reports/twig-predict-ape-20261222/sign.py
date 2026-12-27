"""Preserve magnitudes, or shuffle signed scalar residuals within each frame pair."""
from shared import *
def controls(n):
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=a['target'][mask];rho=a['rho'][mask]
    signed,normal,ok=[v[mask]for v in prior(a)]
    w=curve()[a['age'][mask]]
    init,_,_=solve(i,j,len(clock),ix,x,rays(y),gyro,rho,f,w)
    rng=np.random.default_rng(42)
    shuffled=signed.copy()
    for edge in np.unique(ix):
        q=(ix==edge)&ok
        shuffled[q]=rng.permutation(signed[q])
    rows=[]
    for key,v in [('reversed',-signed),('shuffled',shuffled)]:
        q,info=joint(i,j,ix,x,rays(y-v[:,None]*normal),gyro,rho,f,float(a['fxB']),w,init,a['id'][mask])
        rows.append(dict(route=n,method=key,frames=len(clock),ape=rms(align(q,gt)-gt),**info))
        print(n,key,rows[-1]['ape'],info['it'],flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for n in names:
        rows+=controls(n);save('sign',rows)
