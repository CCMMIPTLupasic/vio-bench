from more import additional
from validate_ct import *
from neighbors import dense,existing

def build(n):
    a=load(n) if n in routes else additional(n)
    data={};matches=[]
    if n in ('ponds','sand','m3ed'):
        z=np.load('measurements/'+n+'-stencil.npz')
        stencil=dict(zip(z['keys'],np.split(z['data'],z['cuts'][1:-1])))
    else:stencil={}
    for k,r in a['obs'].items():
        if k+2>=len(a['native']) or a['native'][k+2,0]>a['at'][-1]:continue
        ex=existing(r)
        if stencil:
            v=dense(stencil[k])
            fb=np.linalg.norm(stencil[k][:,:2],axis=1)
            data[k]=np.column_stack([ex,v,fb])
            matches.append(np.column_stack([k+r[:,0],r[:,2:]])[r[:,1]==r[:,0]+1])
        else:data[k]=ex[:,None]
    if stencil:
        a=np.load('inputs/'+n+'-pixels.npz')['a']
        np.testing.assert_allclose(np.vstack(matches),a[:,:6],atol=.01,rtol=0.)
    values=np.vstack(list(data.values()))
    print(n,values.shape,np.round(np.isfinite(values).mean(0),3),flush=True)
    np.savez_compressed('measurements/'+n+'.npz',keys=list(data),data=values.astype(np.float32),cuts=np.cumsum([0]+[len(v)for v in data.values()]))
def features(n):
    z=np.load('measurements/'+n+'.npz')
    return dict(zip(z['keys'],np.split(z['data'],z['cuts'][1:-1])))
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(build,[*routes,'ponds','sand']))
