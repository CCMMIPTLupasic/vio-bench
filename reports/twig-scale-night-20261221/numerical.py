"""Cross-check Accelerate matmul warnings using an independent reduction."""
from extended import *
from altered_imu import residuals
import novel,confirm,warnings,inspect
from functools import lru_cache
def check_mask(xy,normal,offset):
    with warnings.catch_warnings(record=True) as caught:fast=xy@normal
    with np.errstate(all='raise'):slow=np.einsum('ij,j->i',xy,normal)
    assert np.isfinite(fast).all()
    assert np.array_equal(fast>offset,slow>offset)
    counts[0]+=len(fast);counts[1]+=len(caught)
    if len(fast):counts[2]=max(counts[2],np.max(abs(fast-slow)))
    return fast>offset
def masks():
    code=inspect.getsource(novel.scenario).split('    a[\'obs\']=obs')[0]
    code=code.replace('xy@normal>offset','check_mask(xy,normal,offset)').replace('a=e.read(n)','a=read_cached(n)')
    env=vars(novel).copy();env.update(check_mask=check_mask,read_cached=lru_cache(None)(e.read));exec(code,env)
    for n in confirm.cases:
        counts[:]=[0,0,0.]
        for typ in ('half','moving','radial','mixed'):
            for rep in range(32):env['scenario'](n,typ,rep,1)
        result.append(dict(route=n,kind='selection',checked=counts[0],warnings=counts[1],error=counts[2]))
        print(n,counts,flush=True)
def gyro():
    code=inspect.getsource(e.fit_bias).replace('X@z',"np.einsum('ij,j->i',X,z)").replace('X.T @ (w[:, None]*X)',"np.einsum('ij,ik,i->jk',X,X,w)").replace('X.T @ (w*yi)',"np.einsum('ij,i,i->j',X,w,yi)")
    ns={'np':np};exec(code,ns)
    body=inspect.getsource(confirm.distort).split('    K=a')[0]+'    return b\n'
    env=vars(confirm).copy();exec(body,env)
    for n in confirm.cases:
        err=0.;num=warn=0
        for typ in ('uniform','mixed','gyro','sync'):
            for rep in range(1 if typ=='uniform' else 32):
                for sign in (-1,1):
                    a=env['distort'](n,typ,rep,sign)
                    for end,k in a['edges'][24::10]:
                        if k<10:continue
                        b=a['pairs'][:k]
                        with warnings.catch_warnings(record=True) as caught:x=e.fit_bias(b[:,0],b[:,1:])
                        with np.errstate(all='raise'):y=ns['fit_bias'](b[:,0],b[:,1:])
                        assert np.isfinite(x).all() and np.max(abs(x-y))<1.e-10
                        err=max(err,np.max(abs(x-y)));num+=1;warn+=len(caught)
        print(n,num,warn,err,flush=True)
        result.append(dict(route=n,kind='bias',checked=num,warnings=warn,error=err))
if __name__=='__main__':
    counts=[0,0,0.];result=[]
    masks();gyro();save('numeric-check.csv',result)
