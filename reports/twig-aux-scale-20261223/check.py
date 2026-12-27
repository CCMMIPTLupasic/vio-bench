from replay import *
from tools.native_joint import track_information as ti
a=load()
ti.enable=True
vals=[]
for k in range(50,906,20):
    p=a['native'][k:k+3]
    rows=a['obs'][k]
    def run(g,T):
        return ti.angular(p,rows[:0],rows,a['K'],T,g,np.zeros(3),near=False)
    for lever in (True,False):
        T=a['T'].copy()
        if not lever:T[:3,3]=0
        err,H=run(1.,T)
        if not lever:np.testing.assert_allclose(H[:,9],0,atol=1.e-7)
        plus=run(1+1.e-5,T)[0]
        minus=run(1-1.e-5,T)[0]
        assert len(err)==len(plus)==len(minus)
        vals.extend(abs(H[:,9]-(plus-minus)/2.e-5))
print(len(vals),np.max(vals))
assert np.max(vals)<1.e-5
