from stencil import *
def additional(n):
    z=np.load('inputs/'+n+'-obs.npz')
    t=z['t']
    m=len(np.load('inputs/'+n+'-pixels.npz')['t'])
    return dict(native=t[:m,None],at=t[:m],obs={2*i:r for i,r in enumerate(np.split(z['rows'],z['cut'][:-1]))})
def extra(n):
    generate(n,additional(n))
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(extra,('ponds','sand')))
