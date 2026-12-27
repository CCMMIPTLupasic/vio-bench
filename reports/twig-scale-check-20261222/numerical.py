from replay_scale import *
from free_motion import terms
import free_motion
def verify(n):
    a,p,st,w,acc,corr=inputs(n)
    v=a['rows'][:a['cut'][0]].astype(float)
    k=a['K'];T=a['T'];g=1.1
    r,J,edge,M,R=terms(p[:3],v,k,T,g,'free')
    for axis in range(6):
        def perturb(e):
            pose=p[:3].copy();pose[1+axis//3:,1+axis%3]+=e/g
            return joint_packet._vision(pose,v,k,T,g)[0]
        np.testing.assert_allclose((perturb(.0001)-perturb(-.0001))/.0002,M[:,:,axis],atol=2.e-6,rtol=1.e-6)
    count=151;size=a['cut'][count//2-1]
    sub=dict(K=k,T=T,fb=a['fb'],cut=a['cut'][:count//2],rows=a['rows'][:size])
    path,hist=trial((sub,p[:count],st,w,acc,corr[:count]),'gate10')
    expected=np.load(filename(n,'strict_signed',0,0)+'.npz')
    np.testing.assert_allclose(path,expected['path'][:count],atol=1.e-6,rtol=0.)
    print(n,'passed')
if __name__=='__main__':
    for n in ['m3ed','sand','penno','hall_night']:verify(n)
