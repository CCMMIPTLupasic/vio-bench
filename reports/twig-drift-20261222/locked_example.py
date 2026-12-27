from locked import correction
from blend import *
if __name__=='__main__':
    w=Replay('sand',[421]);x=read('signals/sand.csv')
    w.evaluate('base');w.evaluate('test',spin(w.b,x,correction(x,json.load(open('prior.json')))))
    a=w.errors(w.paths['base'][421]);b=w.errors(w.paths['test'][421])
    g=np.load('trace/sand.npz')['far'][0]
    np.testing.assert_array_equal(a[:,:4],g[:,:4]);np.testing.assert_array_equal(b[:,:4],a[:,:4])
    np.savez_compressed('example/filtered.npz',gt=a[:,:4],base=a[:,4:],new=b[:,4:],old=g[:,4:])
    print(a[:,:4].ptp(0) if hasattr(a,'ptp') else np.ptp(a[:,:4],axis=0))
