"""Disentangle the KLT metric body step, rotation transport, course integration and accelerometer."""
from factorial import *
import math
def mix(tr,rot):
    v=R.from_quat(tr[:-1,4:]).inv().apply(np.diff(tr[:,1:4],axis=0))
    z=rot.copy()
    z[1:,1:4]=z[0,1:4]+np.cumsum(R.from_quat(z[:-1,4:]).apply(v),axis=0)
    return z

def one(n):
    a=data(n);b=altered(a,n);a.update(lever=np.zeros(3),live=a['pre'])
    d0=np.load('rebuild/'+n+'-base.npz')['init']
    d1=np.load('sensitivity/'+n+'-online.npz')['init']
    np.testing.assert_allclose(mix(d0,d0),d0,atol=1.e-10)
    path=Path(f'effects/{n}-split.csv')
    if path.exists():return read(path)
    rows=[]
    for c in [0,1,2,3,4,5,6,7]:
        if c%4 in [0,3]:
            h=None
            files=np.load('effects/'+n+'.npz')
        else:
            init=mix(d1 if c&1 else d0,d1 if c&2 else d0)
            h=recompute(n,b if c&4 else a,init,lambda i:camera(n,i))
        for k in (0,8):
            code=c+k
            p=files['v'+str(code//2)]if h is None else replay_angle(b if k else a,h)
            m=score(a,p);nc,ape=independent(a,p)
            assert m['paired']==nc and abs(m['ape']-ape)<1e-6
            rows.append(dict(route=n,code=code,step=code&1,rot=(code>>1)&1,gyro=(code>>2)&1,force=(code>>3)&1,**m))
    save(path,rows);return rows
def attribute(n,rows):
    y={int(r['code']):float(r['ape'])for r in rows}
    totals=np.zeros(4)
    for order in permutations(range(4)):
        mask=0
        for bit in order:
            new=mask+2**bit;totals[bit]+=(y[new]-y[mask])/math.factorial(4);mask=new
    np.testing.assert_allclose(totals.sum(),y[15]-y[0])
    out=dict(route=n,base=y[0],final=y[15],delta=y[15]-y[0],step=totals[0],rot=totals[1],gyro=totals[2],acc=totals[3])
    print(n,np.round(list(out.values())[1:],5),flush=True);return out
if __name__=='__main__':
    rows=[];out=[]
    for n in SPOT+FOUR:
        block=one(n);rows+=block;out.append(attribute(n,block))
    save('effects4.csv',rows);save('shapley.csv',out)
