from model import *
import time
from shared import joint as original
def run_one(n):
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=a['target'][mask];rho=a['rho'][mask]
    signed,normal,ok=[v[mask]for v in prior(a)]
    age=a['age'][mask];ids=a['id'][mask]
    w=curve()[age]
    init,_,_=solve(i,j,len(clock),ix,x,rays(y),gyro,rho,f,w)
    scale=float((ROOT/'first'/'scale.txt').read_text())
    rows=[];out=dict(ids=np.unique(ids),index=np.flatnonzero(mask))
    for method,include in [('walk',False),('walk_shift',True)]:
        start=time.monotonic()
        q,disp,bias,info=joint(i,j,ix,x,rays(y-signed[:,None]*normal if include else y),gyro,rho,f,float(a['fxB']),w,init,ids,age,scale)
        delta=align(q,gt)-gt
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        rpe=rms(delta[near[0]]-delta[near[1]])
        rows.append(dict(route=n,method=method,frames=len(clock),ape=rms(delta),rpe=rpe,**info))
        out[method+'_disp']=disp;out[method+'_bias']=bias
        print(n,method,len(q),rows[-1]['ape'],info['it'],info['step'],round(time.monotonic()-start,2),flush=True)
    np.savez_compressed('motion_'+n,**out)
    return rows
if __name__=='__main__':
    rows=[]
    for n in sys.argv[1:] or names:
        rows+=run_one(n);save('motion',rows)
